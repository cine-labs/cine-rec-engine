"""Pure scoring functions for the recommendation engine.

Pure similarity functions —
  - tmdb.py: sentence_similarity (line 1275), detect_style (line 1293)
  - performance_optimizer.py: fast_keyword_similarity (line 115),
    fast_cast_similarity (line 126), optimize_candidate_selection (line 164)

All functions are synchronous with no I/O dependencies.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from loguru import logger

from .config import KEYWORDS_STYLE, MIN_VOTE_COUNT, VOTE_FLOOR_TV
from . import db
from . import tables
from .media_keys import MediaKey
from .vector_status import attach_codec, switch_off


def bigram_set(text: str) -> set:
    """Character bigrams of the lowercased string (cached by callers)."""
    low = text.lower()
    return {low[i : i + 2] for i in range(len(low) - 1)}


def sentence_similarity_legacy(a: str, b: str) -> float:
    """Character-bigram Jaccard similarity.

    Much faster than SequenceMatcher while still capturing substring
    overlap. Falls back to 0.0 for empty inputs.

    Retained as a fallback for when pgvector embeddings are unavailable.
    """
    if not a or not b:
        return 0.0
    bigrams_a = bigram_set(a)
    bigrams_b = bigram_set(b)
    inter = len(bigrams_a & bigrams_b)
    union = len(bigrams_a | bigrams_b)
    return inter / union if union else 0.0


# Backwards-compat alias — older code/import sites still work.
sentence_similarity = sentence_similarity_legacy


def detect_style(keywords: List[str]) -> List[str]:
    """Map keyword lists to style labels.

    Returns style labels whose keyword sets overlap with the input.
    """
    if not keywords:
        return []
    return [style for style, keys in KEYWORDS_STYLE.items() if set(keys) & set(keywords)]


def canonical_genres(genres: List[str]) -> set:
    """Canonicalize genre labels: strip whitespace, drop empties, dedup.

    Genres are stored in canonical English (the ingest pipeline syncs
    genre/list with language=en-US); labels are used as stored.
    """
    return {str(g).strip() for g in genres or [] if str(g).strip()}


# ── Mood/tone scoring (user feedback) ───────────────────────────────

LIGHT_GENRES = {"Comedy", "Family", "Music", "Romance", "Soap", "Kids", "Animation"}
DARK_GENRES = {"Horror", "Thriller", "Mystery", "Crime"}
LIGHT_ARC_TAGS = {"feel-good", "heartwarming", "uplifting", "hopeful", "cozy", "feel-good"}
DARK_ARC_TAGS = {"dark", "gritty", "bleak", "disturbing", "tense", "suspenseful"}

# Youth/audience scoring (teen telenovela
# was recommended alongside "Marvelous Mrs. Maisel" TV-MA adult drama)
YOUTH_GENRES = {"Kids", "Family", "Animation", "Soap"}
ADULT_LEANING_GENRES = {"Crime", "Horror", "Thriller"}


def audience_score(
    seed_genres: List[str],
    cand_genres: List[str],
    seed_adult: bool = False,
    cand_adult: bool = False,
    seed_canonical: Optional[set] = None,
    cand_canonical: Optional[set] = None,
) -> float:
    """Are these two titles for the same target audience?

    1.0 = same audience; 0.0 = youth seed vs adult candidate; 0.5 = neutral.
    ``*_canonical`` lets hot loops pass precomputed canonical genre sets.
    """
    seed_g = seed_canonical if seed_canonical is not None else canonical_genres(seed_genres or [])
    cand_g = cand_canonical if cand_canonical is not None else canonical_genres(cand_genres or [])
    seed_y = bool(seed_g & YOUTH_GENRES)
    cand_y = bool(cand_g & YOUTH_GENRES)
    cand_adult_signal = cand_adult or (
        not cand_y and bool(cand_g & {"Crime", "Horror", "Thriller"})
    )

    if seed_y and cand_adult_signal:
        return 0.0
    if seed_y == cand_y:
        return 1.0
    return 0.5


def tone_score(
    seed_genres: List[str],
    cand_genres: List[str],
    seed_arc: Optional[List[str]] = None,
    cand_arc: Optional[List[str]] = None,
    seed_canonical: Optional[set] = None,
    cand_canonical: Optional[set] = None,
) -> float:
    """Are these two titles in the same emotional register?

    1.0 = both light or both dark; 0.0 = opposite; 0.2 = strongly one-sided
    (seed clearly light + candidate has ZERO light signal); 0.5 = unknown.
    Derived from canonical genres + emotional_arc tags — plot keywords
    can overlap while the vibe is inverted.
    Genres in NEITHER the light nor dark set are treated as unknown,
    not neutral agreement.
    """
    seed_g = seed_canonical if seed_canonical is not None else canonical_genres(seed_genres or [])
    cand_g = cand_canonical if cand_canonical is not None else canonical_genres(cand_genres or [])

    seed_light_count = len(seed_g & LIGHT_GENRES)
    cand_light_count = len(cand_g & LIGHT_GENRES)
    seed_dark_count = len(seed_g & DARK_GENRES)
    cand_dark_count = len(cand_g & DARK_GENRES)

    seed_light = seed_light_count > 0
    seed_dark = seed_dark_count > 0
    cand_light = cand_light_count > 0
    cand_dark = cand_dark_count > 0

    # Emotional arc tags refine when genres alone are ambiguous
    if seed_arc:
        seed_light = seed_light or bool(set(t.lower() for t in seed_arc) & LIGHT_ARC_TAGS)
        seed_dark = seed_dark or bool(set(t.lower() for t in seed_arc) & DARK_ARC_TAGS)
    if cand_arc:
        cand_light = cand_light or bool(set(t.lower() for t in cand_arc) & LIGHT_ARC_TAGS)
        cand_dark = cand_dark or bool(set(t.lower() for t in cand_arc) & DARK_ARC_TAGS)

    # Both in the same register
    if (seed_light and cand_light) or (seed_dark and cand_dark):
        return 1.0
    # Opposite registers (explicit light vs dark)
    if (seed_light and cand_dark) or (seed_dark and cand_light):
        return 0.0
    # Strongly one-sided: seed is CLEARLY light (2+ genres) but candidate
    # has ZERO light signal → penalize. A Family+Comedy+Music title
    # vs "His Dark Materials" (Fantasy+Drama) = 0.2, not 0.5.
    if seed_light_count >= 2 and cand_light_count == 0:
        return 0.2
    if seed_dark_count >= 2 and cand_dark_count == 0:
        return 0.2
    # Unknown or neutral
    return 0.5


def emotional_arc_jaccard(seed_arc: Optional[List[str]], cand_arc: Optional[List[str]]) -> float:
    """Jaccard overlap of emotional_arc tag lists (feel-good, tense...)."""
    if not seed_arc or not cand_arc:
        return 0.0
    s, c = set(t.lower().strip() for t in seed_arc), set(t.lower().strip() for t in cand_arc)
    if not s or not c:
        return 0.0
    return len(s & c) / len(s | c)


# Meta-tag stoplist: TMDB keywords that describe PRODUCTION facts, not
# themes. "based on novel or book" (1,958 uses), "sequel", "woman
# director", "duringcreditsstinger"... carry zero taste signal but massive
# cross-genre pull — every sequel "resembling" every other sequel is noise
# that inflates keyword similarity between unrelated titles (quantified
# 2026-08-20; the same noise is the prime suspect in the enrichment
# production regression).
META_KEYWORD_STOPWORDS = frozenset(
    {
        "based on novel or book",
        "based on book",
        "based on novel",
        "based on play",
        "based on true story",
        "based on comic",
        "based on manga",
        "based on video game",
        "based on tv series",
        "woman director",
        "sequel",
        "prequel",
        "remake",
        "spin off",
        "duringcreditsstinger",
        "aftercreditsstinger",
        "short film",
        "biography",
        "silent film",
        "3d",
        "imax",
        "anime",  # medium, not theme — genre already carries it
        "adaptation",
        "reboot",
    }
)


def keyword_set(keywords: List[str]) -> set:
    """Filtered keyword set (meta-tags removed) — cached by callers."""
    return {k for k in keywords if k not in META_KEYWORD_STOPWORDS}


def fast_keyword_similarity(keywords1: List[str], keywords2: List[str]) -> float:
    """Jaccard similarity on keyword sets, meta-tags filtered out.

    intersection / union — a single shared generic tag no longer scores as a
    perfect match (the old overlap-coefficient divided by min(|A|,|B|), so a
    one-keyword candidate matching any seed keyword got 1.0).
    """
    if not keywords1 or not keywords2:
        return 0.0

    set1 = keyword_set(keywords1)
    set2 = keyword_set(keywords2)
    if not set1 or not set2:
        return 0.0
    union = len(set1 | set2)
    return len(set1 & set2) / union if union else 0.0


def fast_cast_similarity(cast1: List[str], cast2: List[str]) -> float:
    """Dice coefficient over the top 5 cast members.

    2*intersection / (|A|+|B|) — one shared actor out of a full top-5 pair
    now scores 0.2 instead of the old 1.0 (min-denominator inflation).
    """
    if not cast1 or not cast2:
        return 0.0

    set1, set2 = set(cast1[:5]), set(cast2[:5])  # Top 5 cast members
    total = len(set1) + len(set2)
    return (2.0 * len(set1 & set2)) / total if total else 0.0


def company_similarity(companies1: List[str], companies2: List[str]) -> float:
    """Jaccard similarity for production companies.

    A shared studio (Warner Bros appears in half the catalog) must not read
    as a strong signal — union-based similarity keeps it proportional.
    """
    if not companies1 or not companies2:
        return 0.0

    set1, set2 = set(companies1), set(companies2)
    union = len(set1 | set2)
    return len(set1 & set2) / union if union else 0.0


def optimize_candidate_selection(
    candidates: List[dict],
    base_genres: List[str],
    target_count: int = 15,
) -> List[dict]:
    """Pre-filter candidates before expensive scoring.

    Filters:
    - Must share at least one genre with the seed — checked against the FULL
      genre lists on both sides. The old [:3] slices dropped candidates that
      matched the seed's 4th+ genre (e.g. Mystery thrillers under an
      Action/Sci-Fi-first seed like Inception).
    - Rating >= 5.5

    Candidates carrying a `via` tag — `"knn"` (pgvector semantic neighbors,
    kept in semantic-distance order) or `"tmdb"` (behavioral recommendations
    synced from TMDB, kept in TMDB rank order) — are exempt from the genre
    gate AND the vote floor: their proximity signal (TMDB's own behavioral
    engine ranked them; the ANN index returned them) is their qualification,
    and the graph head often carries mid-vote titles the local floor would
    silently drop. They still pass the rating floor.
    Returns up to target_count * 2 candidates (~70% curated intake).
    """
    if not candidates:
        return []

    curated_pool: List[dict] = []
    genre_pool: List[dict] = []
    base_genre_set = set(base_genres)
    for cand in candidates:
        # Rating floor (applies to every recall path).
        if (cand.get("vote_average") or 0) < 5.5:
            continue

        if cand.get("via"):
            curated_pool.append(cand)  # keep the channel's own ordering
            continue

        # Vote-count floor for the genre channel. TV vote counts run an
        # order of magnitude below movies on TMDB, so series candidates
        # get their own floor — a flat 500 starves tv seeds.
        vote_floor = VOTE_FLOOR_TV if cand.get("media_type") == "tv" else MIN_VOTE_COUNT
        if (cand.get("vote_count") or 0) < vote_floor:
            continue

        cand_genres = cand.get("genres", [])

        # Genre overlap against the FULL seed genre list
        if base_genre_set and cand_genres and not (base_genre_set & set(cand_genres)):
            continue

        genre_pool.append(cand)

    def sort_score(movie: dict) -> float:
        # Blended, normalized ranking: rating leads, popularity mildly
        # matters, and raw vote counts enter on a log scale so thousands of
        # votes no longer dominate a 1-10 rating scale. (The old tuple key
        # sorted lexicographically — effectively by rating alone.)
        vote_avg = (movie.get("vote_average") or 0.0) / 10.0
        pop = min((movie.get("popularity") or 0.0) / 100.0, 1.0)
        vote_cnt = min(math.log10((movie.get("vote_count") or 1) + 1) / 5.0, 1.0)
        return (vote_avg * 0.5) + (pop * 0.2) + (vote_cnt * 0.3)

    genre_pool.sort(key=sort_score, reverse=True)

    # Curated (semantic/behavioral) candidates get the lion's share of the
    # intake; the genre channel backfills the rest.
    curated_limit = int(target_count * 0.7)
    combined = curated_pool[:curated_limit] + genre_pool
    return combined[: target_count * 2]  # Double target for safety


def _fact_emb_union(cols_sql: str) -> str:
    """id + embedding columns from the fact tables, both media.

    The output ALWAYS starts with `id` — pass only the embedding columns;
    prefixing 'id, ' yourself duplicates the output column and makes
    every outer reference to it ambiguous (AmbiguousColumnError).

    The embedding columns live on the tmdb_movies/tmdb_tv fact tables (by
    logical name — remappable via tables.py) — the tmdb_media
    compatibility view does not expose columns added after its CREATE,
    so reading them through the view silently fails on any schema
    upgraded in place.
    """
    return (
        f"(SELECT id, {cols_sql} FROM {tables.name('tmdb_movies')} "
        f"UNION ALL SELECT id, {cols_sql} FROM {tables.name('tmdb_tv')})"
    )


async def semantic_overview_similarity(
    pool,
    seed_id: int,
    candidate_ids: List[int],
    columns: Optional[List[str]] = None,
    weights: Optional[List[float]] = None,
    seed_vectors: Optional[Dict[str, list]] = None,
) -> Dict[int, float]:
    """Cosine similarity between the seed's overview embedding and each
    candidate's embedding, via pgvector.

    Uses `<=>` (cosine distance) on the precomputed embedding columns of
    the fact tables. Returns a dict mapping `candidate_id -> similarity`
    in the range [0.0, 1.0]. Entries for candidates without an embedding
    are omitted.

    Args:
        pool: asyncpg connection pool (the same one shared with
            PostgresTMDBService). The pgvector Python package must be
            registered on the connection's codec via
            `pgvector.asyncpg.register_vector` before this query runs;
            we register lazily here so callers don't need to.
        seed_id: TMDB id whose embedding acts as the reference vector.
        candidate_ids: TMDB ids to score against the seed.
        columns: per-request column override (/set_model). When given
            together with `weights`, they replace the global COSINE_BLEND
            entirely — a solo model passes [(column, 1.0)].
        weights: weights matching `columns`, normalized internally.
        seed_vectors: optional per-column override for the SEED's vectors
            (column -> plain float list). Fills columns the DB row lacks —
            e.g. a freshly enriched seed whose embeddings were computed
            on demand and cached in Redis. Columns present in the DB row
            keep their stored values; overrides win where given.

    Returns:
        Dict[int, float] — possibly empty if the seed or all candidates
        lack embeddings, or if the `embedding` column is missing.
    """
    if not candidate_ids:
        return {}

    import asyncpg

    try:
        from pgvector.asyncpg import register_vector
    except ImportError:
        return {}  # optional dependency — cosine channel off without it

    async with pool.acquire() as conn:
        # Register the vector codec on this connection so asyncpg can
        # deserialize `vector` columns. Idempotent and cheap.
        try:
            await register_vector(conn)
        except Exception:
            # Extension/column may not exist yet — graceful degradation.
            return {}

        from .config import COSINE_BLEND, EMBEDDING_COLUMN

        # Column selection order: explicit per-request override (a solo
        # /set_model choice) → the global REC_COSINE_BLEND (the tuned
        # ensemble rescore) → the single global embedding column. Weights
        # are normalized to 1 over the active (non-NULL seed) columns.
        if columns and weights:
            active_spec = list(zip(columns, weights))
        elif COSINE_BLEND:
            active_spec = list(COSINE_BLEND.items())
        else:
            active_spec = [(EMBEDDING_COLUMN, 1.0)]
        cols = [c for c, _ in active_spec]
        col_weights = [w for _, w in active_spec]

        seed_cols = ", ".join(cols)
        # Pull the seed embedding(s). NULL or missing -> no semantic signal
        # for that column — unless an on-demand override fills it below.
        try:
            seed_row = await db.fetchrow(conn,
                f"SELECT {seed_cols} FROM {_fact_emb_union(seed_cols)} m"
                f" WHERE id = $1 LIMIT 1",
                seed_id,
            )
        except asyncpg.UndefinedColumnError:
            if not seed_vectors:
                return {}
            seed_row = None
        except asyncpg.UndefinedObjectError:
            # `vector` type not available — extension not installed.
            return {}

        seed_vecs = {c: (seed_row[c] if seed_row else None) for c in cols}
        if seed_vectors:
            for c in cols:
                override = seed_vectors.get(c)
                if override is not None and len(override):
                    seed_vecs[c] = list(override)
        if all(v is None for v in seed_vecs.values()):
            return {}

        select_sims = ", ".join(
            f"GREATEST(0.0, 1 - ({c} <=> ${i + 1}::vector)) AS sim_{i}"
            for i, c in enumerate(cols)
            if seed_vecs[c] is not None
        )
        active_cols = [c for c in cols if seed_vecs[c] is not None]
        active_w = [w for c, w in zip(cols, col_weights) if seed_vecs[c] is not None]
        params = [seed_vecs[c] for c in active_cols]
        params.append(list(candidate_ids))

        try:
            rows = await db.fetch(conn,
                f"""
                SELECT m.id, {select_sims}
                FROM {_fact_emb_union(", ".join(active_cols))} m
                WHERE m.id = ANY(${len(active_cols) + 1}::bigint[])
                  AND {" OR ".join(f"m.{c} IS NOT NULL" for c in active_cols)}
                """,
                *params,
            )
        except (asyncpg.UndefinedColumnError, asyncpg.UndefinedObjectError):
            return {}

    out = {}
    for row in rows:
        sims = [float(row[f"sim_{i}"]) for i in range(len(active_cols))]
        if any(s is None for s in sims):
            continue
        w_sum = sum(active_w)
        out[row["id"]] = sum(w * s for w, s in zip(active_w, sims)) / max(w_sum, 1e-9)
    return out


def _fact_emb_titles(cols_sql: str, movie_ids: str, tv_ids: str) -> str:
    """id, media_type + embedding columns of the titles named by two id
    parameters, one per medium — each filters its own fact table, so its
    primary key serves it and an id shared by both media reads only the
    title asked for."""
    return (
        f"(SELECT id, 'movie'::text AS media_type, {cols_sql}"
        f" FROM {tables.name('tmdb_movies')} WHERE id = ANY({movie_ids}::bigint[])"
        f" UNION ALL SELECT id, 'tv'::text, {cols_sql}"
        f" FROM {tables.name('tmdb_tv')} WHERE id = ANY({tv_ids}::bigint[]))"
    )


#: The ids to read from the movie table, and those from the series table.
_IdsByMedium = Tuple[List[int], List[int]]


def _by_medium(keys: Iterable[MediaKey]) -> _IdsByMedium:
    movies: Dict[int, None] = {}
    series: Dict[int, None] = {}
    for mid, mt in keys:
        (series if mt == "tv" else movies)[mid] = None
    return list(movies), list(series)


async def semantic_similarity_by_key(
    pool,
    seeds: Sequence[MediaKey],
    candidates: Sequence[MediaKey],
    columns: Optional[List[str]] = None,
    weights: Optional[List[float]] = None,
    seed_vectors: Optional[Dict[int, Dict[str, list]]] = None,
    given_seeds: Optional[Set[MediaKey]] = None,
) -> Dict[MediaKey, Dict[MediaKey, float]]:
    """The overview cosine of every (seed, candidate) pair, titles given
    and answered by (tmdb_id, media_type): a movie and a series that share
    an id have an embedding each.

    One round trip per blend column, whatever the number of seeds, and
    one more per vector in `seed_vectors`. Same blend math and the same
    skip rule as `semantic_overview_similarity`: a candidate needs every
    column that is active for the seed (a NULL similarity drops the
    pair). Returns {seed: {candidate: sim}}; seeds with no usable vector
    are omitted.

    `seed_vectors` ({id: {column: vector}}) is keyed by bare id, as
    `find_similar` takes it, and stands for the seed with that id in
    either medium. A given vector is used instead of the stored one, and
    the seed needs no row in the catalog. One whose length is not the
    column's dimension is dropped with a warning, alone: the seed keeps
    its stored vectors. The seeds measured from a given vector are added
    to `given_seeds`.
    """
    return await _pair_similarities(
        pool, _by_medium(seeds), _by_medium(candidates), columns, weights, seed_vectors,
        given_seeds)


async def semantic_overview_similarity_batch(
    pool,
    seed_ids: List[int],
    candidate_ids: List[int],
    columns: Optional[List[str]] = None,
    weights: Optional[List[float]] = None,
    seed_vectors: Optional[Dict[int, Dict[str, list]]] = None,
) -> Dict[int, Dict[int, float]]:
    """`semantic_similarity_by_key` for a caller with bare ids, answering
    by bare id: {seed_id: {candidate_id: sim}}.

    An id can be a movie and a series, and the answer has room for one:
    the series wins, as a seed and as a candidate. Use the by-key form
    where the medium is known.
    """
    seeds, cands = list(seed_ids), list(candidate_ids)
    by_key = await _pair_similarities(
        pool, (seeds, seeds), (cands, cands), columns, weights, seed_vectors)
    out: Dict[int, Dict[int, float]] = {}
    # "movie" sorts before "tv", so the series is the last one written
    for (sid, _smt), sims in sorted(by_key.items()):
        out[sid] = {cid: sim for (cid, _cmt), sim in sorted(sims.items())}
    return out


async def _pair_similarities(
    pool,
    seeds: _IdsByMedium,
    candidates: _IdsByMedium,
    columns: Optional[List[str]],
    weights: Optional[List[float]],
    seed_vectors: Optional[Dict[int, Dict[str, list]]],
    given_seeds: Optional[Set[MediaKey]] = None,
) -> Dict[MediaKey, Dict[MediaKey, float]]:
    """The queries and the blend behind the two functions above."""
    if not any(candidates) or not any(seeds):
        return {}

    import asyncpg

    async with pool.acquire() as conn:
        if not await attach_codec(conn):
            return {}  # optional dependency — cosine channel off without it

        from .config import COSINE_BLEND, EMBEDDING_COLUMN

        if columns and weights:
            active_spec = list(zip(columns, weights))
        elif COSINE_BLEND:
            active_spec = list(COSINE_BLEND.items())
        else:
            active_spec = [(EMBEDDING_COLUMN, 1.0)]
        cols = [c for c, _ in active_spec]
        col_weights = dict(active_spec)

        # All seed vectors in one query.
        cols_sql = ", ".join(cols)
        try:
            seed_rows = await db.fetch(conn,
                f"SELECT id, media_type, {cols_sql}"
                f" FROM {_fact_emb_titles(cols_sql, '$1', '$2')} m",
                *seeds,
            )
        except (asyncpg.UndefinedColumnError, asyncpg.UndefinedObjectError) as e:
            switch_off("+".join(cols), e)
            return {}

        seed_vecs: Dict[MediaKey, Dict[str, object]] = {
            (row["id"], row["media_type"]): {c: row[c] for c in cols} for row in seed_rows}
        # The vectors the caller gave: they win over the stored ones, and
        # are all there is for a seed the catalog does not hold.
        given: Dict[MediaKey, Dict[str, list]] = {}
        if seed_vectors:
            try:
                seed_vectors = await _fitting_vectors(
                    conn, seed_vectors, {*seeds[0], *seeds[1]}, cols, candidates)
            except (asyncpg.UndefinedColumnError, asyncpg.UndefinedObjectError):
                return {}
            stored_ids = {sid for sid, _mt in seed_vecs}
            for ids, mt in zip(seeds, ("movie", "tv")):
                for sid in ids:
                    vectors = seed_vectors.get(sid)
                    key = (sid, mt)
                    if vectors and (key in seed_vecs or sid not in stored_ids):
                        given[key] = vectors
                        seed_vecs.setdefault(key, {}).update(vectors)
            if given_seeds is not None:
                given_seeds.update(given)

        usable = {
            key: vecs for key, vecs in seed_vecs.items()
            if any(vecs.get(c) is not None for c in cols)
        }
        if not usable:
            return {}

        # One cross-join query per column with at least one usable seed:
        # seeds × candidates cosine pairs computed server-side. A given
        # vector is not in the tables, so it takes a query of its own.
        sims_by_col: Dict[str, Dict[MediaKey, Dict[MediaKey, float]]] = {}
        for col in cols:
            by_seed = sims_by_col.setdefault(col, {})
            for seed, vectors in given.items():
                if col not in vectors:
                    continue
                try:
                    by_seed[seed] = await _similarities_to_vector(
                        conn, col, vectors[col], candidates)
                except (asyncpg.UndefinedColumnError, asyncpg.UndefinedObjectError) as e:
                    switch_off("+".join(cols), e)
                    return {}
            stored = [key for key, vecs in usable.items()
                      if vecs.get(col) is not None and col not in given.get(key, {})]
            if not stored:
                continue
            try:
                rows = await db.fetch(conn,
                    f"""
                    SELECT s.id AS seed_id, s.media_type AS seed_type,
                           c.id AS cand_id, c.media_type AS cand_type,
                           GREATEST(0.0, 1 - (c.{col} <=> s.{col})) AS sim
                    FROM {_fact_emb_titles(col, '$1', '$2')} s
                    CROSS JOIN {_fact_emb_titles(col, '$3', '$4')} c
                    WHERE s.{col} IS NOT NULL AND c.{col} IS NOT NULL
                    """,
                    *_by_medium(stored), *candidates,
                )
            except (asyncpg.UndefinedColumnError, asyncpg.UndefinedObjectError) as e:
                switch_off("+".join(cols), e)
                return {}
            for r in rows:
                by_seed.setdefault((r["seed_id"], r["seed_type"]), {})[
                    (r["cand_id"], r["cand_type"])] = float(r["sim"])

    out: Dict[MediaKey, Dict[MediaKey, float]] = {}
    for seed, vecs in usable.items():
        active_cols = [c for c in cols if vecs.get(c) is not None]
        w_sum = sum(col_weights[c] for c in active_cols)
        col_maps = [sims_by_col.get(c, {}).get(seed, {}) for c in active_cols]
        per_cand: Dict[MediaKey, float] = {}
        for cand in col_maps[0]:
            if any(cand not in m for m in col_maps):
                continue  # the candidate lacks one of the seed's columns
            per_cand[cand] = sum(
                col_weights[c] * m[cand] for c, m in zip(active_cols, col_maps)
            ) / max(w_sum, 1e-9)
        if per_cand:
            out[seed] = per_cand
    return out


async def _fitting_vectors(
    conn, seed_vectors: Dict[int, Dict[str, list]], seed_ids: Set[int],
    cols: List[str], candidates: _IdsByMedium,
) -> Dict[int, Dict[str, list]]:
    """The given vectors that can be compared with the candidates' own:
    of the request's seeds, in the blend's columns, of the column's
    dimension. Checked before the comparison, since a statement that
    fails would cost the other seeds theirs."""
    out: Dict[int, Dict[str, list]] = {}
    for col in cols:
        given = {sid: vectors[col] for sid, vectors in seed_vectors.items()
                 if sid in seed_ids and vectors and vectors.get(col) is not None
                 and len(vectors[col])}
        if not given:
            continue
        rows = await db.fetch(conn,
            f"SELECT vector_dims(c.{col}) AS dims"
            f" FROM {_fact_emb_titles(col, '$1', '$2')} c"
            f" WHERE c.{col} IS NOT NULL LIMIT 1",
            *candidates,
        )
        for sid, vector in given.items():
            if rows and len(vector) != rows[0]["dims"]:
                logger.warning(
                    f"seed_vectors: the vector given for seed {sid} in {col} has"
                    f" {len(vector)} dimensions, the catalog has {rows[0]['dims']}: ignored")
            else:
                out.setdefault(sid, {})[col] = vector
    return out


async def _similarities_to_vector(
    conn, col: str, vector: list, candidates: _IdsByMedium,
) -> Dict[MediaKey, float]:
    """The cosine of each candidate's `col` to one vector."""
    rows = await db.fetch(conn,
        f"""
        SELECT c.id AS cand_id, c.media_type AS cand_type,
               GREATEST(0.0, 1 - (c.{col} <=> $1::vector)) AS sim
        FROM {_fact_emb_titles(col, '$2', '$3')} c
        WHERE c.{col} IS NOT NULL
        """,
        list(vector), *candidates,
    )
    return {(r["cand_id"], r["cand_type"]): float(r["sim"]) for r in rows}


def _modality(genres, original_language) -> str:
    """'anime' | 'animation' | 'live' — the medium, not the genre.

    Animation genre + Japanese origin is anime (Attack on Titan); Animation
    without ja is western animation (Over the Garden Wall); everything
    else is live action. The distinction that matters: dark war
    anime and British crime dramas shared Drama/Action tags and ratings.
    """

    if "Animation" in canonical_genres(genres or []):
        return "anime" if (original_language or "").lower().startswith("ja") else "animation"
    return "live"
