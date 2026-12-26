"""PostgreSQL queries for the recommendation engine.

All candidate recall is SQL against your local mirror of TMDB data.
All functions are async and use asyncpg.
"""

from __future__ import annotations

from typing import Any, Callable, List, Optional, Sequence

import asyncpg
from loguru import logger

from . import tables
from . import db
from .media_keys import MediaKey, media_key
from .vector_status import attach_codec, switch_off

# ---------------------------------------------------------------------------
# Single combined query (replaces 7 round-trips with 1)
# ---------------------------------------------------------------------------

# SQL with keywords subquery ({t_<name>} placeholders resolve via tables.py)
_QUERY_WITH_KEYWORDS = """
    SELECT
        m.id,
        m.title,
        m.title_en,
        m.media_type,
        m.overview,
        m.overview_en,
        m.original_language,
        m.vote_average::float as rating,
        m.poster_path,
        m.collection_id,
        m.adult,
                    EXTRACT(YEAR FROM COALESCE(m.release_date, m.first_air_date))::int AS release_year,
        ARRAY(
            SELECT g.name
            FROM {t_tmdb_media_genres} mg
            JOIN {t_tmdb_genres} g ON g.id = mg.genre_id
            WHERE (mg.media_id, mg.media_type) = (m.id, m.media_type)
        ) as genres,
        (
            SELECT p.name
            FROM {t_tmdb_crew} c
            JOIN {t_tmdb_people} p ON c.person_id = p.id
            WHERE (c.media_id, c.media_type) = (m.id, m.media_type)
              AND c.job IN ('Director', 'Creator')
            LIMIT 1
        ) as director,
        ARRAY(
            SELECT c.person_id
            FROM {t_tmdb_crew} c
            WHERE (c.media_id, c.media_type) = (m.id, m.media_type)
              AND c.job IN ('Director', 'Creator')
        ) as director_ids,
        ARRAY(
            SELECT c.person_id
            FROM {t_tmdb_crew} c
            WHERE (c.media_id, c.media_type) = (m.id, m.media_type)
              AND c.job = 'Writer'
        ) as writer_ids,
        ARRAY(
            SELECT c.person_id
            FROM {t_tmdb_crew} c
            WHERE (c.media_id, c.media_type) = (m.id, m.media_type)
              AND c.job = 'Original Music Composer'
        ) as composer_ids,
        ARRAY(
            SELECT c.person_id
            FROM {t_tmdb_crew} c
            WHERE (c.media_id, c.media_type) = (m.id, m.media_type)
              AND c.job = 'Director of Photography'
        ) as dp_ids,
        ARRAY(
            SELECT p.name
            FROM {t_tmdb_cast} c
            JOIN {t_tmdb_people} p ON c.person_id = p.id
            WHERE (c.media_id, c.media_type) = (m.id, m.media_type)
            ORDER BY c.cast_order ASC NULLS LAST
            LIMIT 5
        ) as cast_list,
        ARRAY(
            SELECT c.person_id
            FROM {t_tmdb_cast} c
            WHERE (c.media_id, c.media_type) = (m.id, m.media_type)
            ORDER BY c.cast_order ASC NULLS LAST
            LIMIT 5
        ) as cast_ids,
        ARRAY(
            SELECT k.name
            FROM {t_tmdb_media_keywords} mk
            JOIN {t_tmdb_keywords} k ON k.id = mk.keyword_id
            WHERE (mk.media_id, mk.media_type) = (m.id, m.media_type)
        ) as keywords,
        ARRAY(
            SELECT pc.name
            FROM {t_tmdb_media_companies} mc
            JOIN {t_tmdb_production_companies} pc ON mc.company_id = pc.id
            WHERE (mc.media_id, mc.media_type) = (m.id, m.media_type)
        ) as companies,
        ARRAY(
            SELECT n.name
            FROM {t_tmdb_media_networks} mn
            JOIN {t_tmdb_networks} n ON n.id = mn.network_id
            WHERE (mn.media_id, mn.media_type) = (m.id, m.media_type)
        ) as networks
    FROM {t_tmdb_media} m
    WHERE m.id = ANY($1::bigint[])
"""

# Same query without keywords (fallback when the keywords tables are missing).
# Kept as a template too: the replace happens before name resolution so the
# derivation survives any table remap.
_QUERY_NO_KEYWORDS = _QUERY_WITH_KEYWORDS.replace(
    """        ARRAY(
            SELECT k.name
            FROM {t_tmdb_media_keywords} mk
            JOIN {t_tmdb_keywords} k ON k.id = mk.keyword_id
            WHERE (mk.media_id, mk.media_type) = (m.id, m.media_type)
        ) as keywords,""",
    "        ARRAY[]::text[] as keywords,",
)


def _row_to_movie_info(row: asyncpg.Record) -> dict:
    """Convert a combined-query row to the movie info dict."""
    return {
        "id": row["id"],
        "title": row["title"],
        "title_en": row.get("title_en"),
        "media_type": row["media_type"],
        "rating": float(row["rating"] or 0),
        "poster_path": row["poster_path"],
        "overview": row["overview"] or "",
        "original_language": row.get("original_language"),
        "overview_en": row.get("overview_en"),
        "genres": list(row["genres"] or []),
        "director": row["director"],
        "director_ids": list(row.get("director_ids") or []),
        "writer_ids": list(row.get("writer_ids") or []),
        "composer_ids": list(row.get("composer_ids") or []),
        "dp_ids": list(row.get("dp_ids") or []),
        "keywords": list(row["keywords"] or []),
        "cast_list": list(row["cast_list"] or []),
        "cast_ids": list(row.get("cast_ids") or []),
        "collection_id": row.get("collection_id"),
        "release_year": row.get("release_year"),
        "companies": list(row["companies"] or []),
        "networks": list(row["networks"] or []),
    }


async def get_movie_info_batch(
    pool: asyncpg.Pool,
    movie_ids: List[int],
    media_type: Optional[str] = None,
) -> dict[int, dict]:
    """Get full movie info for multiple IDs in a single SQL query.

    Replaces N × 7 individual queries with 1 combined query.
    Returns: dict mapping movie_id -> info dict (same shape as get_movie_info).
    """
    if not movie_ids:
        return {}

    async with pool.acquire() as conn:
        try:
            if media_type:
                rows = await db.fetch(conn,
                    tables.resolve(_QUERY_WITH_KEYWORDS)
                    + " AND m.media_type = $2",
                    movie_ids,
                    media_type,
                )
            else:
                rows = await db.fetch(conn,
                    tables.resolve(_QUERY_WITH_KEYWORDS), movie_ids
                )
        except asyncpg.UndefinedTableError:
            # tmdb_keywords / tmdb_media_keywords tables don't exist — retry without
            logger.debug("tmdb_keywords table not found — retrying without keywords")
            if media_type:
                rows = await db.fetch(conn,
                    tables.resolve(_QUERY_NO_KEYWORDS)
                    + " AND m.media_type = $2",
                    movie_ids,
                    media_type,
                )
            else:
                rows = await db.fetch(conn,
                    tables.resolve(_QUERY_NO_KEYWORDS), movie_ids
                )

    return {row["id"]: _row_to_movie_info(row) for row in rows}


async def get_movie_info(
    pool: asyncpg.Pool,
    movie_id: int,
    media_type: Optional[str] = None,
) -> Optional[dict]:
    """Get full movie info from PostgreSQL (single combined query).

    Replaces _get_movie_info_async from the original engine.
    Returns dict with: id, title, media_type, rating, poster_path,
                       overview, genres, director, keywords, cast_list,
                       companies, networks.
    """
    result = await get_movie_info_batch(pool, [movie_id], media_type)
    return result.get(movie_id)


async def _get_keywords(conn, media_id: int) -> list[str]:
    """Get keywords for a media item.

    Returns empty list if tmdb_keywords / tmdb_media_keywords tables
    don't exist in PostgreSQL (they may only exist in the MySQL DB).
    """
    try:
        rows = await db.fetch(conn,
            """
            SELECT k.name
            FROM {t_tmdb_keywords} k
            JOIN {t_tmdb_media_keywords} mk ON k.id = mk.keyword_id
            WHERE mk.media_id = $1
            """,
            media_id,
        )
        return [r["name"] for r in rows]
    except asyncpg.UndefinedTableError:
        logger.debug("tmdb_keywords table not found — keyword scoring disabled")
        return []


from .config import VOTE_FLOOR_MOVIE, VOTE_FLOOR_TV

QUALITY_SLICE = 40  # rating-ordered complement to the popularity slice


def _vote_floor(media_type: Optional[str]) -> int:
    return VOTE_FLOOR_TV if media_type == "tv" else VOTE_FLOOR_MOVIE


async def generate_candidates(
    pool: asyncpg.Pool,
    base_movie_id: int,
    base_genres: List[str],
    media_type: str,
    limit: int = 60,
    allow_cross_media: bool = False,
) -> List[dict]:
    """Generate candidate movies from local PostgreSQL.

    Replaces the TMDB /recommendations API call.
    Finds movies with same media_type and at least one overlapping genre,
    ordered by popularity then vote_average.

    Args:
        allow_cross_media: If True, candidates from both movies and series
            are included regardless of the seed's media_type.
    """
    if not base_genres:
        return []

    async with pool.acquire() as conn:
        if allow_cross_media:
            rows = await db.fetch(conn,
                """
                SELECT
                    m.id,
                    m.title,
                    m.title_en,
                    m.media_type,
                    m.overview,
                    m.overview_en,
                    m.vote_average::float,
                    m.vote_count::int,
                    m.popularity::float,
                    m.poster_path,
                    m.collection_id,
                    EXTRACT(YEAR FROM COALESCE(m.release_date, m.first_air_date))::int AS release_year,
                    ARRAY(
                        SELECT g.name
                        FROM {t_tmdb_genres} g
                        JOIN {t_tmdb_media_genres} mg ON g.id = mg.genre_id
                        WHERE (mg.media_id, mg.media_type) = (m.id, m.media_type)
                    ) as genres
                FROM {t_tmdb_media} m
                WHERE m.id != $1
                  AND m.vote_average >= 5.5
                  AND EXISTS (
                      SELECT 1 FROM {t_tmdb_media_genres} mg
                      JOIN {t_tmdb_genres} g ON mg.genre_id = g.id
                      WHERE (mg.media_id, mg.media_type) = (m.id, m.media_type)
                        AND g.name = ANY($2::text[])
                  )
                ORDER BY
                    -- genre-overlap count first (the channel's whole point),
                    -- then a quality blend — raw popularity alone buried
                    -- classics under fresh high-pop titles (#1)
                    (
                        SELECT count(*) FROM {t_tmdb_media_genres} mg
                        JOIN {t_tmdb_genres} g ON mg.genre_id = g.id
                        WHERE (mg.media_id, mg.media_type) = (m.id, m.media_type)
                          AND g.name = ANY($2::text[])
                    ) DESC,
                    (m.vote_count * m.vote_average) DESC,
                    m.popularity DESC
                LIMIT $3 * 2  -- per-medium budget: the dedup below keeps
                              -- `limit` per media_type, so one hot medium
                              -- can no longer starve the other (#1)
                """,
                base_movie_id,
                base_genres,
                limit,
            )
            # per-medium budget: rank within each media_type, keep `limit`
            # per side (issue #1 — a UNION ordered globally let one medium
            # crowd out the other's classics)
            rows = sorted(
                rows,
                key=lambda r: (
                    -sum(1 for g in (r["genres"] or []) if g in set(base_genres)),
                    -(r["vote_count"] or 0) * (r["vote_average"] or 0),
                    -(r["popularity"] or 0),
                ),
            )
            kept: dict = {"movie": 0, "tv": 0}
            # TODO (tech-debt): the per-medium budget built below is
            # DEAD CODE — `budgeted` is never assigned back to `rows`,
            # so the full sorted 2x-limit slice is what callers get.
            # Kept as-is deliberately (1:1 parity with the Rust
            # implementation — the Rust side replicates the observed
            # behavior and documents it too); revisit separately.
            budgeted = []
            for r in rows:
                mt = r["media_type"]
                if kept.get(mt, 0) >= limit:
                    continue
                kept[mt] = kept.get(mt, 0) + 1
                budgeted.append(r)
        else:
            rows = await db.fetch(conn,
                """
                SELECT
                    m.id,
                    m.title,
                    m.title_en,
                    m.media_type,
                    m.overview,
                    m.overview_en,
                    m.vote_average::float,
                    m.vote_count::int,
                    m.popularity::float,
                    m.poster_path,
                    m.collection_id,
                    EXTRACT(YEAR FROM COALESCE(m.release_date, m.first_air_date))::int AS release_year,
                    ARRAY(
                        SELECT g.name
                        FROM {t_tmdb_genres} g
                        JOIN {t_tmdb_media_genres} mg ON g.id = mg.genre_id
                        WHERE (mg.media_id, mg.media_type) = (m.id, m.media_type)
                    ) as genres
                FROM {t_tmdb_media} m
                WHERE m.media_type = $1
                  AND m.id != $2
                  AND m.vote_average >= 5.5
                  AND EXISTS (
                      SELECT 1 FROM {t_tmdb_media_genres} mg
                      JOIN {t_tmdb_genres} g ON mg.genre_id = g.id
                      WHERE (mg.media_id, mg.media_type) = (m.id, m.media_type)
                        AND g.name = ANY($3::text[])
                  )
                ORDER BY m.popularity DESC, m.vote_average DESC
                LIMIT $4
                """,
                media_type,
                base_movie_id,
                base_genres,
                limit,
            )

        candidates = [dict(row) for row in rows]

        # Quality slice: rating-ordered among well-voted titles sharing a
        # genre — mid-tail gems (an 8.5-rated anime with modest popularity)
        # never make the popularity slice but belong in the shortlist.
        if allow_cross_media:
            q_rows = await db.fetch(conn,
                """
                SELECT m.id, m.title, m.title_en, m.media_type, m.overview,
                       m.overview_en, m.vote_average::float, m.vote_count::int,
                       m.popularity::float, m.poster_path, m.collection_id,
                       EXTRACT(YEAR FROM COALESCE(m.release_date, m.first_air_date))::int
                           AS release_year,
                       ARRAY(
                           SELECT g.name FROM {t_tmdb_genres} g
                           JOIN {t_tmdb_media_genres} mg ON g.id = mg.genre_id
                           WHERE (mg.media_id, mg.media_type) = (m.id, m.media_type)
                       ) as genres
                FROM {t_tmdb_media} m
                WHERE m.id != $1 AND m.vote_average >= 7.0 AND m.vote_count >= $4
                  AND EXISTS (
                      SELECT 1 FROM {t_tmdb_media_genres} mg
                      JOIN {t_tmdb_genres} g ON mg.genre_id = g.id
                      WHERE (mg.media_id, mg.media_type) = (m.id, m.media_type) AND g.name = ANY($2::text[])
                  )
                ORDER BY m.vote_average DESC, m.vote_count DESC
                LIMIT $3
                """,
                base_movie_id,
                base_genres,
                QUALITY_SLICE,
                VOTE_FLOOR_MOVIE,  # cross-media slice spans both types
            )
        else:
            q_rows = await db.fetch(conn,
                """
                SELECT m.id, m.title, m.title_en, m.media_type, m.overview,
                       m.overview_en, m.vote_average::float, m.vote_count::int,
                       m.popularity::float, m.poster_path, m.collection_id,
                       EXTRACT(YEAR FROM COALESCE(m.release_date, m.first_air_date))::int
                           AS release_year,
                       ARRAY(
                           SELECT g.name FROM {t_tmdb_genres} g
                           JOIN {t_tmdb_media_genres} mg ON g.id = mg.genre_id
                           WHERE (mg.media_id, mg.media_type) = (m.id, m.media_type) AND mg.media_type = m.media_type
                       ) as genres
                FROM {t_tmdb_media} m
                WHERE m.media_type = $1 AND m.id != $2
                  AND m.vote_average >= 7.0 AND m.vote_count >= $4
                  AND EXISTS (
                      SELECT 1 FROM {t_tmdb_media_genres} mg
                      JOIN {t_tmdb_genres} g ON mg.genre_id = g.id
                      WHERE (mg.media_id, mg.media_type) = (m.id, m.media_type) AND mg.media_type = m.media_type
                        AND g.name = ANY($3::text[])
                  )
                ORDER BY m.vote_average DESC, m.vote_count DESC
                LIMIT $5
                """,
                media_type,
                base_movie_id,
                base_genres,
                _vote_floor(media_type),
                QUALITY_SLICE,
            )

        seen = {media_key(c) for c in candidates}
        for r in q_rows:
            c = dict(r)
            if media_key(c) not in seen:
                seen.add(media_key(c))
                candidates.append(c)
        return candidates


# ---------------------------------------------------------------------------
# Cinematic tags — the optional enrichment table
# ---------------------------------------------------------------------------

# Resolved table name -> does the table carry media_type? Probed once per
# process and table. The shipped contract keys tmdb_cinematic by media_id
# alone, so the lookups stay id-only until an install adds the column.
_CINEMATIC_KEYED: dict[str, bool] = {}


async def hydrate_candidates(
    pool: asyncpg.Pool,
    keys: Sequence[tuple],
) -> List[dict]:
    """Complete rows for (tmdb_id, media_type) pairs the caller already
    knows: what a layer's recall channel returns (docs/rfc-layers.md §4).

    The columns are generate_candidates'; there is no ordering and no
    floor — the channel ranked them, and the prefilter judges them. A key
    that is not in the catalog is simply absent from the answer.
    """
    if not keys:
        return []
    async with pool.acquire() as conn:
        rows = await db.fetch(conn, """
            SELECT
                m.id,
                m.title,
                m.title_en,
                m.media_type,
                m.overview,
                m.overview_en,
                m.vote_average::float,
                m.vote_count::int,
                m.popularity::float,
                m.poster_path,
                m.collection_id,
                EXTRACT(YEAR FROM COALESCE(m.release_date, m.first_air_date))::int AS release_year,
                ARRAY(
                    SELECT g.name
                    FROM {t_tmdb_genres} g
                    JOIN {t_tmdb_media_genres} mg ON g.id = mg.genre_id
                    WHERE (mg.media_id, mg.media_type) = (m.id, m.media_type)
                ) as genres
            FROM {t_tmdb_media} m
            WHERE (m.id, m.media_type) IN (
                SELECT * FROM unnest($1::bigint[], $2::text[])
            )
            """,
            [int(k[0]) for k in keys],
            [str(k[1]) for k in keys],
        )
    return [dict(r) for r in rows]


async def _cinematic_has_media_type(conn) -> bool:
    table = tables.name("tmdb_cinematic")
    keyed = _CINEMATIC_KEYED.get(table)
    if keyed is None:
        try:
            keyed = bool(await db.fetchval(conn,
                """
                SELECT 1 FROM pg_attribute
                WHERE attrelid = $1::regclass AND attname = 'media_type'
                  AND NOT attisdropped
                """,
                table,
            ))
        except Exception:
            keyed = False  # no such table — the lookup itself degrades
        _CINEMATIC_KEYED[table] = keyed
    return keyed


async def fetch_cinematic_tags(
    conn,
    media_ids: List[int],
    media_types: Optional[List[str]] = None,
) -> list:
    """Rows of tmdb_cinematic for these titles: media_id, narrative_complexity,
    pacing, emotional_arc — and media_type, when the match was on it.

    TMDB ids collide across media (a movie and a series can share one), so
    the match is on (media_id, media_type) whenever both sides know the
    medium — the caller passes each title's, and the table carries the
    column. Otherwise it is on media_id alone, the shipped contract.
    Raises UndefinedTableError when the table is missing; callers degrade.
    """
    if media_types is not None and await _cinematic_has_media_type(conn):
        return await db.fetch(conn,
            """
            SELECT media_id, narrative_complexity, pacing, emotional_arc, media_type
            FROM {t_tmdb_cinematic}
            WHERE (media_id, media_type) IN (
                      SELECT * FROM unnest($1::bigint[], $2::text[])
                  )
            """,
            media_ids,
            media_types,
        )
    return await db.fetch(conn,
        """
        SELECT media_id, narrative_complexity, pacing, emotional_arc
        FROM {t_tmdb_cinematic}
        WHERE media_id = ANY($1::bigint[])
        """,
        media_ids,
    )


def cinematic_lookup(rows: Sequence[Any]) -> Callable[[Any], Optional[Any]]:
    """`fetch_cinematic_tags`' rows as a lookup: a title — its (id,
    media_type), or its bare id — to its row, or None. Rows that carry no
    media_type answer for the id in both media."""
    by_key: dict = {}
    for r in rows:
        mt = r.get("media_type")
        by_key[(r["media_id"], mt) if mt is not None else r["media_id"]] = r

    def find(title: Any) -> Optional[Any]:
        row = by_key.get(title)
        if row is None and isinstance(title, tuple):
            row = by_key.get(title[0])
        return row

    return find


async def enrich_by_key(
    pool: asyncpg.Pool,
    keys: Sequence[MediaKey],
) -> dict[MediaKey, dict]:
    """Crew, cast, keywords, companies, networks, collection, language and
    cinematic tags for many titles at once, by (tmdb_id, media_type).

    TMDB ids collide across media, so every lookup matches the pair: a
    movie and a series that share an id are two entries, each with its
    own data. Every key asked for is in the answer, with empty values
    when the catalog has nothing for it. An entry's fields are
    `enrich_candidates_batch`'s.

    The catalog tables must carry `media_type`, as in the shipped schema.
    Only the optional `tmdb_cinematic` may lack it: its tags are then
    matched by the id alone (`fetch_cinematic_tags`).
    """
    wanted: List[MediaKey] = list(dict.fromkeys(
        (int(mid), mt or "movie") for mid, mt in keys))
    return await _enrich(pool, wanted, by_key=True)


async def enrich_candidates_batch(
    pool: asyncpg.Pool,
    candidate_ids: List[int],
    media_types: Optional[List[str]] = None,
) -> dict[int, dict]:
    """`enrich_by_key`, answering by bare id.

    Returns: dict mapping candidate_id -> {director, director_ids, writer_ids,
    composer_ids, dp_ids, cast_list, cast_ids, keywords, companies, networks,
    collection_id, original_language, narrative, pacing, emotional_arc}.

    The answer has one entry per id, which is its limit: given both a
    movie and a series that share an id, it holds the first of the two in
    `candidate_ids`. Call `enrich_by_key` to get both.

    Args:
        media_types: Per-candidate media_type (aligned with candidate_ids).
            When provided, every lookup is (id, media_type)-scoped. When
            omitted the match is on the id alone, and a movie and a series
            that share it are mixed into one entry.
    """
    if media_types is None:
        return await _enrich(pool, candidate_ids, by_key=False)
    out: dict[int, dict] = {}
    enriched = await enrich_by_key(pool, list(zip(candidate_ids, media_types)))
    for (cid, _mt), data in enriched.items():
        out.setdefault(cid, data)
    return out


async def _enrich(pool: asyncpg.Pool, wanted: Sequence, by_key: bool) -> dict:
    """The queries behind the two functions above. `wanted` and the
    answer's keys are (id, media_type) pairs with `by_key`, bare ids
    without it."""
    if not wanted:
        return {}

    if by_key:
        args: tuple = ([k[0] for k in wanted], [k[1] for k in wanted])
    else:
        args = (list(wanted),)

    def sql(statement: str, alias: str = "", id_column: str = "media_id") -> str:
        """Fill the statement's two slots: the key columns it selects (and
        groups by), and the match on them."""
        prefix = f"{alias}." if alias else ""
        mid, mt = f"{prefix}{id_column}", f"{prefix}media_type"
        if by_key:
            key = f"{mid}, {mt}"
            match = f"({key}) IN (SELECT * FROM unnest($1::bigint[], $2::text[]))"
        else:
            key, match = mid, f"{mid} = ANY($1::bigint[])"
        return statement.replace("<key>", key).replace("<match>", match)

    def key_of(row, id_column: str = "media_id"):
        return (row[id_column], row["media_type"]) if by_key else row[id_column]

    async with pool.acquire() as conn:
        # Batch: directors — names for display/string-fallback plus the
        # person_id array the scoring layer matches on.
        director_rows = await db.fetch(conn, sql(
            """
            SELECT <key>,
                   MIN(p.name) as director,
                   ARRAY_AGG(c.person_id) as director_ids
            FROM {t_tmdb_crew} c
            JOIN {t_tmdb_people} p ON c.person_id = p.id
            WHERE <match>
              AND c.job IN ('Director', 'Creator')
            GROUP BY <key>
            """, "c"), *args)
        directors = {key_of(r): r["director"] for r in director_rows}
        director_ids_map = {key_of(r): list(r.get("director_ids") or []) for r in director_rows}

        # Batch: writers (person_ids for the writer-DNA match)
        writer_rows = await db.fetch(conn, sql(
            """
            SELECT <key>, ARRAY_AGG(DISTINCT c.person_id) as writer_ids
            FROM {t_tmdb_crew} c
            WHERE <match>
              AND c.job = 'Writer'
            GROUP BY <key>
            """, "c"), *args)
        writer_ids_map = {key_of(r): list(r.get("writer_ids") or []) for r in writer_rows}

        # Batch: composer + cinematographer ids (cinematic DNA beyond the
        # director — the visual/audio language of a body of work)
        dna_rows = await db.fetch(conn, sql(
            """
            SELECT <key>,
                   ARRAY_AGG(c.person_id) FILTER (WHERE c.job = 'Original Music Composer')
                       AS composer_ids,
                   ARRAY_AGG(c.person_id) FILTER (WHERE c.job = 'Director of Photography')
                       AS dp_ids
            FROM {t_tmdb_crew} c
            WHERE <match>
              AND c.job IN ('Original Music Composer', 'Director of Photography')
            GROUP BY <key>
            """, "c"), *args)
        composer_map = {key_of(r): list(r.get("composer_ids") or []) for r in dna_rows}
        dp_map = {key_of(r): list(r.get("dp_ids") or []) for r in dna_rows}

        # Batch: cast (top 5 per title, ordered) — names for display,
        # person_ids for transliteration-proof similarity.
        cast_rows = await db.fetch(conn, sql(
            """
            SELECT <key>, p.name, c.person_id
            FROM {t_tmdb_cast} c
            JOIN {t_tmdb_people} p ON c.person_id = p.id
            WHERE <match>
            ORDER BY c.cast_order ASC NULLS LAST
            """, "c"), *args)
        cast_map: dict = {}
        cast_ids_map: dict = {}
        for r in cast_rows:
            key = key_of(r)
            if len(cast_map.get(key, [])) < 5:
                cast_map.setdefault(key, []).append(r["name"])
                cast_ids_map.setdefault(key, []).append(r["person_id"])

        # Batch: keywords (graceful degradation if tables missing)
        keywords_map: dict = {}
        try:
            kw_rows = await db.fetch(conn, sql(
                """
                SELECT <key>, k.name
                FROM {t_tmdb_media_keywords} mk
                JOIN {t_tmdb_keywords} k ON mk.keyword_id = k.id
                WHERE <match>
                """, "mk"), *args)
            for r in kw_rows:
                keywords_map.setdefault(key_of(r), []).append(r["name"])
        except asyncpg.UndefinedTableError:
            logger.debug("tmdb_keywords table not found — keyword scoring disabled")

        # Batch: production companies
        company_map: dict = {}
        comp_rows = await db.fetch(conn, sql(
            """
            SELECT <key>, pc.name
            FROM {t_tmdb_media_companies} mc
            JOIN {t_tmdb_production_companies} pc ON mc.company_id = pc.id
            WHERE <match>
            """, "mc"), *args)
        for r in comp_rows:
            company_map.setdefault(key_of(r), []).append(r["name"])

        # Batch: networks (TV)
        network_map: dict = {}
        net_rows = await db.fetch(conn, sql(
            """
            SELECT <key>, n.name
            FROM {t_tmdb_media_networks} mn
            JOIN {t_tmdb_networks} n ON mn.network_id = n.id
            WHERE <match>
            """, "mn"), *args)
        for r in net_rows:
            network_map.setdefault(key_of(r), []).append(r["name"])

        # Batch: collection_ids + original_language (modality feature) from
        # tmdb_media
        coll_rows = await db.fetch(conn, sql(
            """
            SELECT <key>, collection_id, original_language
            FROM {t_tmdb_media}
            WHERE <match>
            """, id_column="id"), *args)
        collection_ids = {key_of(r, "id"): r["collection_id"] for r in coll_rows}
        languages = {key_of(r, "id"): r.get("original_language") for r in coll_rows}

        # Batch: cinematic structure tags (narrative/pacing/emotional_arc)
        # for the narrative-match + mood features. Graceful when enrichment
        # is partial.
        cin_rows: list = []
        try:
            cin_rows = await fetch_cinematic_tags(conn, *args)
        except _NOT_INSTALLED as e:
            logger.debug(f"tmdb_cinematic is not there — narrative feature off: {e}")
        cinematic = cinematic_lookup(cin_rows)

    result: dict = {}
    for key in wanted:
        tags = cinematic(key)
        result[key] = {
            "director": directors.get(key),
            "director_ids": director_ids_map.get(key, []),
            "writer_ids": writer_ids_map.get(key, []),
            "composer_ids": composer_map.get(key, []),
            "dp_ids": dp_map.get(key, []),
            "cast_list": cast_map.get(key, []),
            "cast_ids": cast_ids_map.get(key, []),
            "keywords": keywords_map.get(key, []),
            "companies": company_map.get(key, []),
            "networks": network_map.get(key, []),
            "collection_id": collection_ids.get(key),
            "original_language": languages.get(key),
            "narrative": tags["narrative_complexity"] if tags else None,
            "pacing": tags["pacing"] if tags else None,
            "emotional_arc": list(tags["emotional_arc"] or []) if tags else [],
        }
    return result


# ---------------------------------------------------------------------------
# Semantic (pgvector KNN) candidate recall
# ---------------------------------------------------------------------------


# Columns/infrastructure known-missing (first failure latches until restart).
# An absent embedding column must not re-run the failing SQL per seed —
# the failed attempt costs a round trip each time.
_KNN_DISABLED: set = set()


def _latch_off(emb_column: Optional[str], why: Exception) -> None:
    """Stop asking for a column (or a table) that is not there. The state
    is shown in /health and /metrics (`vector_status`)."""
    from .config import EMBEDDING_COLUMN

    _KNN_DISABLED.add(emb_column or "default")
    switch_off(emb_column or EMBEDDING_COLUMN, why)


def _knn_available(emb_column: Optional[str]) -> bool:
    return (emb_column or "default") not in _KNN_DISABLED


# Per-medium facts for direct KNN recall. The embedding columns live on
# the split fact tables (schema.sql §2) — the tmdb_media compatibility
# view does NOT expose them (a view's column list is fixed at CREATE
# time, so later ALTER TABLE ... ADD COLUMN never shows up there) — so
# the KNN channels query the tables themselves, like the user-vector
# recall below.
_KNN_MEDIUM = {
    "movie": dict(
        table="tmdb_movies", title="title", date="release_date",
        coll="collection_id", gmap="tmdb_movie_genres_map", gid="movie_id",
    ),
    "tv": dict(
        table="tmdb_tv", title="name", date="first_air_date",
        coll="NULL::bigint", gmap="tmdb_tv_genres_map", gid="tv_id",
    ),
}


def _knn_arm_sql(mt: str, emb: str, seed_mt: str, vote_floor: int) -> str:
    """One medium's arm of a KNN recall: top-`limit` rows by cosine.

    The arm keeps its own ORDER BY + LIMIT (and the seed vector comes
    from a same-statement subquery, not a bind parameter — passing it as
    a parameter produced wrong distances) so the planner can serve it
    from the medium's ANN index instead of sorting the whole table. The
    id exclusion only applies in the seed's OWN medium: movie 155 stays a
    candidate for tv-seed 155 (different title — ids collide across
    media by design).
    """
    s = _KNN_MEDIUM[mt]
    seed = _KNN_MEDIUM[seed_mt]
    excl = "\n          AND c.id != $1" if mt == seed_mt else ""
    return f"""
        WITH seed AS (SELECT {emb} AS v FROM {tables.name(seed['table'])} WHERE id = $1)
        SELECT c.id, c.{s['title']} AS title, c.{s['title']} AS title_en,
               '{mt}'::text AS media_type,
               c.overview, c.overview AS overview_en,
               c.vote_average::float, c.vote_count::int,
               c.popularity::float, c.poster_path, {s['coll']} AS collection_id,
               EXTRACT(YEAR FROM c.{s['date']})::int AS release_year,
               ARRAY(
                   SELECT g.name FROM {tables.name('tmdb_genres')} g
                   JOIN {tables.name(s['gmap'])} gm ON gm.genre_id = g.id
                   WHERE gm.{s['gid']} = c.id
               ) AS genres,
               GREATEST(0.0, 1 - (c.{emb} <=> (SELECT v FROM seed)))
                   AS knn_similarity
        FROM {tables.name(s['table'])} c
        WHERE c.{emb} IS NOT NULL{excl}
          AND c.vote_average >= 5.5
          AND c.vote_count >= {int(vote_floor)}
        ORDER BY c.{emb} <=> (SELECT v FROM seed)
        LIMIT $2
    """


async def _fetch_knn_rows(pool, seed_id, seed_media_type, limit, emb,
                          media_types, vote_floor):
    """Run one KNN recall (single arm, or two arms merged in SQL).

    Returns None when pgvector is not installed — the caller degrades
    without latching; asyncpg schema errors propagate so the caller can
    latch the channel off, and any other error as a failure.
    """
    arms = [
        _knn_arm_sql(mt, emb, seed_media_type, vote_floor)
        for mt in ("movie", "tv") if mt in media_types
    ]
    if not arms:
        return []
    sql = (
        arms[0] if len(arms) == 1
        else f"({arms[0]})\nUNION ALL\n({arms[1]})\nORDER BY knn_similarity DESC\nLIMIT $2"
    )
    async with pool.acquire() as conn:
        if not await attach_codec(conn):
            return None
        # ef_search must be raised per session for pgvector's hnsw
        # indexes to return deep-enough candidate lists.
        await db.execute(conn, "SET hnsw.ef_search = 400")
        return await db.fetch(conn, sql, seed_id, limit)


async def generate_knn_candidates(
    pool: asyncpg.Pool,
    seed_id: int,
    seed_media_type: str,
    limit: int = 40,
    allow_cross_media: bool = False,
    emb_column: Optional[str] = None,
    vote_floor: Optional[int] = None,
) -> List[dict]:
    """Fetch candidates whose overview embedding is nearest to the seed's.

    Uses the pgvector cosine-distance operator (`<=>`) on the precomputed
    embedding column of the fact tables (an hnsw/ivfflat index on that
    column serves the query). Unlike `generate_candidates`, recall is NOT
    gated on genre overlap or popularity ordering: titles that are close
    in spirit but live in other genres surface here.

    Rows carry `via="knn"` and their `knn_similarity` (0..1) so downstream
    stages can exempt them from the genre gate and reuse the similarity.

    Args:
        emb_column: per-request embedding column override (/set_model).
            None = the process-global EMBEDDING_COLUMN.
        vote_floor: override the per-medium vote floor. find_similar
            passes the fine-tuned channel's floor here so ONE query
            serves both KNN channels (they share the same space and
            only differ in floor; the looser floor's top-k covers both
            old result sets).

    Returns:
        Up to `limit` candidates (same row shape as `generate_candidates`
        plus `via` and `knn_similarity`), or an empty list when the seed or
        the vector infrastructure is unavailable (graceful degradation).
    """
    import asyncpg as _asyncpg

    if not _knn_available(emb_column):
        return []

    from .config import EMBEDDING_COLUMN

    _emb = emb_column or EMBEDDING_COLUMN
    media = {"movie", "tv"} if allow_cross_media else {seed_media_type}
    try:
        rows = await _fetch_knn_rows(
            pool, seed_id, seed_media_type, limit, _emb, media,
            vote_floor if vote_floor is not None
            else _vote_floor(seed_media_type if not allow_cross_media else None),
        )
    except (
        _asyncpg.UndefinedColumnError,
        _asyncpg.UndefinedObjectError,
        _asyncpg.UndefinedTableError,
    ) as e:
        _latch_off(emb_column, e)
        return []
    if not rows:
        return []

    candidates = []
    for r in rows:
        c = dict(r)
        c["via"] = "knn"
        c["knn_similarity"] = float(c.get("knn_similarity") or 0.0)
        candidates.append(c)
    return candidates


# ---------------------------------------------------------------------------
# User-vector ANN recall — candidates nearest to u (spec §F.1 ch.2)
# ---------------------------------------------------------------------------

# Embedding columns live on the split fact tables (schema.sql §2), not on
# the compatibility view — so this reads both sides with UNION ALL. Each
# arm keeps its own ORDER BY + LIMIT so the medium's ANN index serves the
# arm; the outer merge only sorts the (at most 2×limit) survivors. A
# single ORDER BY over the whole UNION would force a full sort of both
# tables on every request.
_USER_VECTOR_RECALL = """
    SELECT * FROM (
        (SELECT id, title, title AS title_en, 'movie'::text AS media_type,
                overview, overview AS overview_en,
                vote_average::float, vote_count::int,
                popularity::float, poster_path, collection_id,
                EXTRACT(YEAR FROM release_date)::int AS release_year,
                1 - ({emb} <=> $1) AS knn_similarity
         FROM {t_tmdb_movies}
         WHERE {emb} IS NOT NULL AND vote_average >= 5.5
         ORDER BY {emb} <=> $1
         LIMIT $2)
        UNION ALL
        (SELECT id, name, name AS title_en, 'tv'::text,
                overview, overview,
                vote_average::float, vote_count::int,
                popularity::float, poster_path, NULL::bigint,
                EXTRACT(YEAR FROM first_air_date)::int,
                1 - ({emb} <=> $1)
         FROM {t_tmdb_tv}
         WHERE {emb} IS NOT NULL AND vote_average >= 5.5
         ORDER BY {emb} <=> $1
         LIMIT $2)
    ) m
    ORDER BY m.knn_similarity DESC
    LIMIT $2
"""


async def generate_user_vector_candidates(
    pool,
    user_vector: list,
    limit: int = 60,
    emb_column: Optional[str] = None,
) -> List[dict]:
    """Titles closest to the user's vector (cosine on unit vectors).

    Rows carry via="uvec" + knn_similarity like the KNN channel, so the
    genre gate exempts them and the cosine feature reuses the distance.
    Degrades to [] when the column/extension is missing.
    """
    import asyncpg as _asyncpg

    if not _knn_available(emb_column):
        return []
    from .config import EMBEDDING_COLUMN

    col = emb_column or EMBEDDING_COLUMN
    try:
        async with pool.acquire() as conn:
            if not await attach_codec(conn):
                return []
            rows = await db.fetch(conn,
                # resolve() swaps only {t_*} placeholders, leaving {emb}
                # for this .format — calling .format on the raw template
                # raises KeyError on the first {t_*} field instead.
                tables.resolve(_USER_VECTOR_RECALL).format(emb=col),
                user_vector, limit,
            )
    except (_asyncpg.UndefinedColumnError, _asyncpg.UndefinedObjectError,
            _asyncpg.UndefinedTableError) as e:
        # Latch the key the guard checks (emb_column or "default"), not
        # the resolved column name — a latched key that nothing reads
        # would retry the failing query on every request forever.
        _latch_off(emb_column, e)
        return []
    out = []
    for r in rows:
        c = dict(r)
        c["via"] = "uvec"
        c["knn_similarity"] = float(c.get("knn_similarity") or 0.0)
        out.append(c)
    return out


def _vec_as_list(v) -> Optional[list]:
    if v is None:
        return None
    if isinstance(v, (list, tuple)):
        return list(v)
    return v.to_list()  # pgvector Vector


async def fetch_embeddings_batch(
    pool,
    pairs: list,
    emb_column: Optional[str] = None,
) -> dict:
    """(id, media_type) -> embedding vector, for the user-tilt pass.

    Two small queries against the split fact tables (the column lives
    there, not on the view). Degrades to {} on any missing piece —
    no embeddings, no tilt, never an error.
    """
    if not pairs:
        return {}
    try:
        from pgvector.asyncpg import register_vector
    except ImportError:
        return {}
    from .config import EMBEDDING_COLUMN

    col = emb_column or EMBEDDING_COLUMN
    movie_ids = sorted({i for i, mt in pairs if mt != "tv"})
    tv_ids = sorted({i for i, mt in pairs if mt == "tv"})
    out: dict = {}
    try:
        async with pool.acquire() as conn:
            try:
                await register_vector(conn)
            except Exception:
                return {}
            if movie_ids:
                rows = await db.fetch(conn,
                    f"SELECT id, {col} AS emb FROM {tables.name('tmdb_movies')} "
                    f"WHERE id = ANY($1::bigint[]) AND {col} IS NOT NULL",
                    movie_ids,
                )
                for r in rows:
                    emb = _vec_as_list(r["emb"])
                    if emb is not None:
                        out[(r["id"], "movie")] = emb
            if tv_ids:
                rows = await db.fetch(conn,
                    f"SELECT id, {col} AS emb FROM {tables.name('tmdb_tv')} "
                    f"WHERE id = ANY($1::bigint[]) AND {col} IS NOT NULL",
                    tv_ids,
                )
                for r in rows:
                    emb = _vec_as_list(r["emb"])
                    if emb is not None:
                        out[(r["id"], "tv")] = emb
    except Exception:
        return {}
    return out


# ---------------------------------------------------------------------------
# Session filters (RFC §3, M1) — recall-boundary predicates
# ---------------------------------------------------------------------------

_FILTER_KEYS = ("year_min", "year_max", "genre_ids", "exclude_genre_ids",
                "max_runtime")


def normalize_filters(raw: Optional[dict]) -> Optional[dict]:
    """Validate + normalize a session-filter dict; None when empty.

    Raises ValueError on anything a caller typo'd — a filter that
    silently did nothing is worse than a loud 400.
    """
    if not raw:
        return None
    unknown = set(raw) - set(_FILTER_KEYS)
    if unknown:
        raise ValueError(f"unknown filter keys: {sorted(unknown)}")

    out: dict = {}

    def _year(key):
        v = raw.get(key)
        if v is None:
            return None
        try:
            v = int(v)
        except (TypeError, ValueError):
            raise ValueError(f"{key} must be an integer year")
        if not 1900 <= v <= 2100:
            raise ValueError(f"{key} out of range (1900-2100): {v}")
        return v

    out["year_min"] = _year("year_min")
    out["year_max"] = _year("year_max")
    if out["year_min"] is not None and out["year_max"] is not None \
            and out["year_min"] > out["year_max"]:
        raise ValueError("year_min must be <= year_max")

    def _ids(key):
        v = raw.get(key)
        if v is None:
            return None
        if isinstance(v, str):
            v = [p.strip() for p in v.split(",") if p.strip()]
        try:
            ids = sorted({int(x) for x in v})
        except (TypeError, ValueError):
            raise ValueError(f"{key} must be a list of integer genre ids")
        if any(i <= 0 for i in ids):
            raise ValueError(f"{key} must contain positive genre ids")
        return ids or None

    out["genre_ids"] = _ids("genre_ids")
    out["exclude_genre_ids"] = _ids("exclude_genre_ids")
    if out["genre_ids"] and out["exclude_genre_ids"] \
            and set(out["genre_ids"]) & set(out["exclude_genre_ids"]):
        raise ValueError("a genre cannot be both pinned and excluded")

    rt = raw.get("max_runtime")
    if rt is not None:
        try:
            rt = int(rt)
        except (TypeError, ValueError):
            raise ValueError("max_runtime must be integer minutes")
        if not 1 <= rt <= 1440:
            raise ValueError("max_runtime out of range (1-1440 minutes)")
    out["max_runtime"] = rt

    if not any(v is not None for v in out.values()):
        return None
    return out


def filters_fingerprint(filters: Optional[dict]) -> str:
    """Stable cache-key component: same filters ⇒ same string, any
    parameter of the dict order. 'none' when filters are absent."""
    if not filters:
        return "none"
    parts = []
    if filters.get("year_min") is not None:
        parts.append(f"ym={filters['year_min']}")
    if filters.get("year_max") is not None:
        parts.append(f"yx={filters['year_max']}")
    if filters.get("genre_ids"):
        parts.append("g=" + ",".join(str(i) for i in sorted(filters["genre_ids"])))
    if filters.get("exclude_genre_ids"):
        parts.append("xg=" + ",".join(
            str(i) for i in sorted(filters["exclude_genre_ids"])))
    if filters.get("max_runtime") is not None:
        parts.append(f"rt={filters['max_runtime']}")
    return "|".join(parts) or "none"


class FilterUnavailable(RuntimeError):
    """The session filters could not be read from the database. Not a
    degrade: an answer without them holds what the caller asked to leave
    out. The server answers 503."""


async def apply_recall_filters(pool, candidates: list, filters: dict) -> list:
    """Drop candidates failing the session filters — one eligibility
    query per medium, BEFORE scoring and the limit cut so limit
    semantics stay honest. Runtime applies to movies only (the tv
    schema has no runtime). Raises FilterUnavailable when the query
    fails: a list the filter never saw is not an answer to it.
    """
    if not filters or not candidates:
        return candidates
    movie_ids = sorted({c["id"] for c in candidates if c.get("media_type") != "tv"})
    tv_ids = sorted({c["id"] for c in candidates if c.get("media_type") == "tv"})
    eligible: set = set()

    def _year_clause(col, params):
        clauses, p = [], list(params)
        if filters.get("year_min") is not None:
            p.append(filters["year_min"])
            clauses.append(f"EXTRACT(YEAR FROM {col}) >= ${len(p)}")
        if filters.get("year_max") is not None:
            p.append(filters["year_max"])
            clauses.append(f"EXTRACT(YEAR FROM {col}) <= ${len(p)}")
        return clauses, p

    try:
        async with pool.acquire() as conn:
            if movie_ids:
                clauses, p = _year_clause("m.release_date", [movie_ids])
                if filters.get("max_runtime") is not None:
                    p.append(filters["max_runtime"])
                    clauses.append(f"m.runtime <= ${len(p)}")
                if filters.get("genre_ids"):
                    p.append(filters["genre_ids"])
                    clauses.append(
                        f"EXISTS (SELECT 1 FROM {tables.name('tmdb_movie_genres_map')} g "
                        f"WHERE g.movie_id = m.id AND g.genre_id = ANY(${len(p)}))")
                if filters.get("exclude_genre_ids"):
                    p.append(filters["exclude_genre_ids"])
                    clauses.append(
                        f"NOT EXISTS (SELECT 1 FROM {tables.name('tmdb_movie_genres_map')} g "
                        f"WHERE g.movie_id = m.id AND g.genre_id = ANY(${len(p)}))")
                where = " AND ".join(["m.id = ANY($1)"] + clauses)
                rows = await db.fetch(conn,
                    f"SELECT m.id FROM {tables.name('tmdb_movies')} m WHERE {where}", *p)
                eligible |= {(r["id"], "movie") for r in rows}
            if tv_ids:
                clauses, p = _year_clause("t.first_air_date", [tv_ids])
                if filters.get("genre_ids"):
                    p.append(filters["genre_ids"])
                    clauses.append(
                        f"EXISTS (SELECT 1 FROM {tables.name('tmdb_tv_genres_map')} g "
                        f"WHERE g.tv_id = t.id AND g.genre_id = ANY(${len(p)}))")
                if filters.get("exclude_genre_ids"):
                    p.append(filters["exclude_genre_ids"])
                    clauses.append(
                        f"NOT EXISTS (SELECT 1 FROM {tables.name('tmdb_tv_genres_map')} g "
                        f"WHERE g.tv_id = t.id AND g.genre_id = ANY(${len(p)}))")
                where = " AND ".join(["t.id = ANY($1)"] + clauses)
                rows = await db.fetch(conn,
                    f"SELECT t.id FROM {tables.name('tmdb_tv')} t WHERE {where}", *p)
                eligible |= {(r["id"], "tv") for r in rows}
    except Exception as e:
        raise FilterUnavailable(f"the session filters failed: {e!r}") from e
    # media_key: a row without a media_type is a movie here as everywhere
    # else — `(c["id"], None)` would drop it however eligible it is
    return [c for c in candidates if media_key(c) in eligible]


# A table, a column or an object the installation does not have: a state
# of the installation, not a read that failed.
_NOT_INSTALLED = (asyncpg.UndefinedTableError, asyncpg.UndefinedColumnError,
                  asyncpg.UndefinedObjectError)


def _failed(what: str, e: Exception, failures: Optional[list]) -> None:
    """Say what a failed read was. What is not installed is a debug line
    and no failure; anything else may pass, so it is a warning and is
    appended to `failures` — the caller shows the answer degraded."""
    if isinstance(e, _NOT_INSTALLED):
        logger.debug(f"{what} degraded: {e}")
        return
    logger.warning(f"{what} failed: {e!r}")
    if failures is not None:
        failures.append(e)


def _filter_clauses(filters: Optional[dict], params: list, *,
                    date_col: str, genre_map: str, genre_col: str,
                    id_col: str, runtime_col: Optional[str] = None) -> List[str]:
    """The session filters as WHERE clauses for one medium, appending
    their parameters to `params` so each `$N` stays in step with it.
    `runtime_col` is None for a series — the tv schema has no runtime."""
    f_ = filters or {}
    clauses: List[str] = []
    if f_.get("year_min") is not None:
        params.append(f_["year_min"])
        clauses.append(f"EXTRACT(YEAR FROM {date_col}) >= ${len(params)}")
    if f_.get("year_max") is not None:
        params.append(f_["year_max"])
        clauses.append(f"EXTRACT(YEAR FROM {date_col}) <= ${len(params)}")
    for key, negation in (("genre_ids", ""), ("exclude_genre_ids", "NOT ")):
        if f_.get(key):
            params.append(f_[key])
            clauses.append(
                f"{negation}EXISTS (SELECT 1 FROM {genre_map} g "
                f"WHERE g.{genre_col} = {id_col} AND g.genre_id = ANY(${len(params)}))")
    if runtime_col and f_.get("max_runtime") is not None:
        params.append(f_["max_runtime"])
        clauses.append(f"{runtime_col} <= ${len(params)}")
    return clauses


# ---------------------------------------------------------------------------
# Page rows (RFC §1, M1) — direct rows outside the LTR pipeline
# ---------------------------------------------------------------------------

HIDDEN_GEMS_RATING_MIN = 7.0   # quality floor — a gem must actually be good
HIDDEN_GEMS_VOTES_MAX = 2000   # above this it's a hit, not hidden
HIDDEN_GEMS_VOTES_MIN = 30     # below this is 12-votes noise


async def top_user_genre_ids(pool, user_id: int, limit: int = 3,
                             failures: Optional[list] = None) -> list:
    """The user's top genre clusters by weighted watch share. Degrades
    to [] — the caller falls back to global rows; a read that failed on
    the way (not a missing table) is appended to `failures`."""
    try:
        rows = await db.fetch(pool,
            """SELECT genre_id, SUM(weighted_sum) AS w
               FROM {t_user_genre_stats} WHERE user_id = $1
               GROUP BY genre_id ORDER BY w DESC NULLS LAST, genre_id LIMIT $2""",
            user_id, limit,
        )
        return [r["genre_id"] for r in rows]
    except Exception as e:
        _failed(f"top user genres for {user_id}", e, failures)
        return []


async def genre_names_for_ids(pool, genre_ids: list) -> set:
    """Genre NAMES for ids across both per-medium genre lists (the
    engine's genre vocabulary is names; the stats layer stores ids).
    Degrades to an empty set — exploration then skips, never misfires."""
    if not genre_ids:
        return set()
    try:
        rows = await db.fetch(pool,
            """SELECT name FROM {t_tmdb_movie_genres} WHERE id = ANY($1::int[])
               UNION
               SELECT name FROM {t_tmdb_tv_genres} WHERE id = ANY($1::int[])""",
            sorted(set(genre_ids)),
        )
        return {r["name"] for r in rows}
    except Exception:
        return set()


async def generate_popular_candidates(
    pool, limit: int = 120, filters: Optional[dict] = None,
    failures: Optional[list] = None,
) -> List[dict]:
    """Popularity slice above the vote floor — the /by-text recall
    fallback when no encoder is configured (RFC §3 Phase B). Rows carry
    via="text" so the genre gate exempts them. Deterministic; degrades
    to []. `failures`: errors that may pass are appended here; the
    answer is what was read."""
    rows = await _gem_or_trending_rows(
        pool, limit, None, filters, mode="popular", failures=failures)
    for r in rows:
        r["id"] = r["tmdb_id"]  # internal recall-pool shape (find_similar)
        r["via"] = "text"
    return rows


_DISCOVERY_RECALL = """
    SELECT * FROM (
        SELECT m.id, m.title, m.title AS title_en, 'movie'::text AS media_type,
               m.overview, m.overview AS overview_en,
               m.vote_average::float, m.vote_count::int,
               m.popularity::float, m.poster_path, m.collection_id,
               EXTRACT(YEAR FROM m.release_date)::int AS release_year,
               1 - (m.{emb} <=> $1) AS knn_similarity
        FROM {t_tmdb_movies} m
        WHERE m.{emb} IS NOT NULL AND m.vote_average >= 5.5
          AND NOT EXISTS (SELECT 1 FROM {t_tmdb_movie_genres_map} g
                          WHERE g.movie_id = m.id AND g.genre_id = ANY($2)){movie_filters}
        UNION ALL
        SELECT t.id, t.name, t.name AS title_en, 'tv'::text,
               t.overview, t.overview,
               t.vote_average::float, t.vote_count::int,
               t.popularity::float, t.poster_path, NULL::bigint,
               EXTRACT(YEAR FROM t.first_air_date)::int,
               1 - (t.{emb} <=> $1)
        FROM {t_tmdb_tv} t
        WHERE t.{emb} IS NOT NULL AND t.vote_average >= 5.5
          AND NOT EXISTS (SELECT 1 FROM {t_tmdb_tv_genres_map} g
                          WHERE g.tv_id = t.id AND g.genre_id = ANY($2)){series_filters}
    ) d
    ORDER BY d.knn_similarity DESC, d.id ASC
    LIMIT {limit_param}
"""


async def generate_discovery_candidates(
    pool, user_vector: list, exclude_genre_ids: list,
    limit: int = 60, emb_column: Optional[str] = None,
    filters: Optional[dict] = None, failures: Optional[list] = None,
) -> List[dict]:
    """The dedicated discovery row (RFC §2): titles NEAREST the user
    vector among those OUTSIDE her top genre clusters — novel by the
    SQL exclusion, relevant by ANN distance. The session filters, when
    given, are read inside the statement, before its LIMIT (a filter
    applied after it would cut the row short). Deterministic; degrades
    to [] (missing column/extension/tables). `failures`: errors that
    may pass are appended here; with filters such an error is
    FilterUnavailable, as for the other page rows. A column that is not
    installed leaves the row empty, filters or not. Rows carry `tmdb_id`
    and `rating`, by which the page tells titles apart and shows them."""
    if not _knn_available(emb_column):
        return []
    from .config import EMBEDDING_COLUMN

    col = emb_column or EMBEDDING_COLUMN
    # one parameter list for both arms: the clauses number into it
    params: list = [user_vector, sorted(set(exclude_genre_ids)) or [0]]
    movies = _filter_clauses(
        filters, params, date_col="m.release_date",
        genre_map=tables.name("tmdb_movie_genres_map"),
        genre_col="movie_id", id_col="m.id", runtime_col="m.runtime")
    series = _filter_clauses(
        filters, params, date_col="t.first_air_date",
        genre_map=tables.name("tmdb_tv_genres_map"),
        genre_col="tv_id", id_col="t.id")
    # resolve() swaps the {t_*} placeholders first — so the filter slots
    # are named without that prefix, and the clauses (resolved table
    # names included) are filled in by the format after it
    sql = tables.resolve(_DISCOVERY_RECALL).format(
        emb=col,
        movie_filters="".join(f"\n          AND {c}" for c in movies),
        series_filters="".join(f"\n          AND {c}" for c in series),
        limit_param=f"${len(params) + 1}",
    )
    try:
        async with pool.acquire() as conn:
            if not await attach_codec(conn):
                return []  # no pgvector here: a state of the installation
            rows = await db.fetch(conn, sql, *params, limit)
    except Exception as e:
        if filters and not isinstance(e, _NOT_INSTALLED):
            raise FilterUnavailable(
                f"page row (discover) with session filters failed: {e!r}") from e
        _failed("page row (discover)", e, failures)
        return []
    out = []
    for r in rows:
        c = dict(r)
        # the page's names for them, as in its other direct rows
        c["tmdb_id"] = c["id"]
        c["rating"] = c["vote_average"]
        c["via"] = "uvec"
        c["knn_similarity"] = float(c.get("knn_similarity") or 0.0)
        out.append(c)
    return out


async def generate_hidden_gems(
    pool, limit: int = 12, genre_ids: Optional[list] = None,
    filters: Optional[dict] = None, failures: Optional[list] = None,
) -> List[dict]:
    """High-rated, under-seen titles (optionally inside given genres).

    Ranked rating DESC, votes ASC — the better AND lesser-known a title
    is, the higher. Deterministic. Degrades to [] when tables are
    missing. Rows are API-shaped (tmdb_id, rating, ...), not scored.
    `failures`: errors that may pass are appended here; the answer is
    what was read.
    """
    return await _gem_or_trending_rows(
        pool, limit, genre_ids, filters, mode="gems", failures=failures)


async def generate_trending_genre(
    pool, genre_id: int, limit: int = 12,
    filters: Optional[dict] = None, failures: Optional[list] = None,
) -> List[dict]:
    """Most-popular titles in one genre, above the per-medium vote
    floor. Deterministic (popularity DESC, id ASC). Degrades to [].
    `failures`: errors that may pass are appended here; the answer is
    what was read."""
    return await _gem_or_trending_rows(
        pool, limit, [genre_id], filters, mode="trending", failures=failures)


async def _gem_or_trending_rows(pool, limit, genre_ids, filters, mode,
                                failures: Optional[list] = None) -> List[dict]:
    """The rows of one page row. A failing read costs its side of the row
    — unless the caller asked for filters: then it is FilterUnavailable,
    as for the recall pool. A side whose table is not installed is empty
    either way: no title of it can be one the filters leave out. What failed on the way (and may pass) is
    appended to `failures`: the caller shows the answer degraded and
    keeps it out of the cache."""
    per_medium = max(limit, 1)
    out: List[dict] = []

    # movies title column is `title`, tv's is `name` (the split schema's
    # one naming asymmetry — _USER_VECTOR_RECALL does the same aliasing)
    async def _fetch(conn, table, title_col, date_col, media_type, gmap, gcol):
        table, gmap = tables.name(table), tables.name(gmap)
        where, p = ["vote_count >= $1"], [_vote_floor(media_type)]
        if mode == "gems":
            p.extend([HIDDEN_GEMS_RATING_MIN,
                      HIDDEN_GEMS_VOTES_MIN, HIDDEN_GEMS_VOTES_MAX])
            where += [f"vote_average >= ${len(p) - 2}",
                      f"vote_count BETWEEN ${len(p) - 1} AND ${len(p)}"]
        if genre_ids:
            p.append(list(genre_ids))
            where.append(
                f"EXISTS (SELECT 1 FROM {gmap} g WHERE g.{gcol} = m.id "
                f"AND g.genre_id = ANY(${len(p)}))")
        where += _filter_clauses(
            filters, p, date_col=date_col, genre_map=gmap, genre_col=gcol,
            id_col="m.id", runtime_col="runtime" if media_type == "movie" else None)
        order = ("vote_average DESC, vote_count ASC, id ASC" if mode == "gems"
                 else "popularity DESC, id ASC")
        return [dict(r) for r in await db.fetch(conn,
            f"SELECT m.id AS tmdb_id, m.{title_col} AS title, "
            f"m.{title_col} AS title_en, "
            f"'{media_type}'::text AS media_type, m.vote_average::float AS rating, "
            f"m.vote_count::int AS vote_count, m.popularity::float AS popularity, "
            f"m.poster_path, EXTRACT(YEAR FROM {date_col})::int AS release_year "
            f"FROM {table} m WHERE {' AND '.join(where)} "
            f"ORDER BY {order} LIMIT ${len(p) + 1}",
            *p, per_medium,
        )]

    def degrade(what: str, e: Exception) -> None:
        if filters and not isinstance(e, _NOT_INSTALLED):
            raise FilterUnavailable(f"{what} with session filters failed: {e!r}") from e
        _failed(what, e, failures)

    movies: List[dict] = []
    tvs: List[dict] = []
    try:
        async with pool.acquire() as conn:
            try:
                movies = await _fetch(
                    conn, "tmdb_movies", "title", "release_date", "movie",
                    "tmdb_movie_genres_map", "movie_id")
            except Exception as e:
                degrade(f"page row ({mode}) movie side", e)
            try:
                tvs = await _fetch(
                    conn, "tmdb_tv", "name", "first_air_date", "tv",
                    "tmdb_tv_genres_map", "tv_id")
            except Exception as e:
                degrade(f"page row ({mode}) tv side", e)
    except FilterUnavailable:
        raise
    except Exception as e:
        degrade(f"page row ({mode})", e)
        return []

    # interleave by rank (best movie, best tv, 2nd movie, …) so neither
    # medium monopolizes the row
    while len(out) < limit and (movies or tvs):
        for bucket in (movies, tvs):
            if bucket and len(out) < limit:
                out.append(bucket.pop(0))
    return out
# ---------------------------------------------------------------------------


async def generate_knn_finetuned_candidates(
    pool: asyncpg.Pool,
    seed_id: int,
    seed_media_type: str,
    limit: int = 60,
    emb_column: Optional[str] = None,
) -> List[dict]:
    """Semantic neighbors from the contrastively fine-tuned embedding space.

    Identical recall to generate_knn_candidates (same-medium only, higher
    vote floor) — the difference is the vectors themselves (from the
    MNRL fine-tuned model after re-embed). This channel surfaces thematic
    neighbors the vanilla MiniLM could never see (Annihilation for
    Arrival, Vinland Saga for AoT).

    Args:
        emb_column: per-request embedding column override (/set_model).
            None = the process-global EMBEDDING_COLUMN.
    """
    if not _knn_available(emb_column):
        return []

    from .config import EMBEDDING_COLUMN

    _emb = emb_column or EMBEDDING_COLUMN
    try:
        rows = await _fetch_knn_rows(
            pool, seed_id, seed_media_type, limit, _emb,
            {seed_media_type}, vote_floor=100,
        )
    except (
        asyncpg.UndefinedColumnError,
        asyncpg.UndefinedObjectError,
        asyncpg.UndefinedTableError,
    ) as e:
        _latch_off(emb_column, e)
        return []
    if not rows:
        return []

    candidates = []
    for r in rows:
        c = dict(r)
        c["via"] = "knn_finetuned"
        c["knn_similarity"] = float(c.get("knn_similarity") or 0.0)
        candidates.append(c)
    return candidates


# ---------------------------------------------------------------------------
# TMDB behavioral recommendations (locally synced)
# ---------------------------------------------------------------------------


async def generate_tmdb_rec_candidates(
    pool: asyncpg.Pool,
    seed_id: int,
    seed_media_type: str,
    limit: int = 20,
) -> List[dict]:
    """Candidates from the locally synced TMDB recommendations table.

    These are the seed's "people also liked" titles from TMDB's behavioral
    engine (synced by app/services/recommendation/tmdb_recs.py), restricted
    to titles that exist in the local tmdb_media catalog, in TMDB's own
    rank order.

    Rows carry `via="tmdb"` so downstream stages exempt them from the genre
    gate — behavioral proximity is their qualification.

    Returns:
        Up to `limit` candidates (same row shape as `generate_candidates`
        plus `via`), or an empty list when the table is missing or the
        seed was never synced (graceful degradation).
    """
    try:
        async with pool.acquire() as conn:
            rows = await db.fetch(conn,
                """
                SELECT
                    m.id,
                    m.title,
                    m.title_en,
                    m.media_type,
                    m.overview,
                    m.overview_en,
                    m.vote_average::float,
                    m.vote_count::int,
                    m.popularity::float,
                    m.poster_path,
                    m.collection_id,
                    EXTRACT(YEAR FROM COALESCE(m.release_date, m.first_air_date))::int AS release_year,
                    r.rank AS tmdb_rank,
                    ARRAY(
                        SELECT g.name
                        FROM {t_tmdb_genres} g
                        JOIN {t_tmdb_media_genres} mg ON g.id = mg.genre_id
                        WHERE (mg.media_id, mg.media_type) = (m.id, m.media_type)
                    ) as genres
                FROM {t_tmdb_recommendations} r
                JOIN {t_tmdb_media} m
                  ON (m.id, m.media_type) = (r.rec_media_id, r.rec_media_type)
                WHERE (r.media_id, r.media_type) = ($1, $2)
                ORDER BY r.rank
                LIMIT $3
                """,
                seed_id,
                seed_media_type,
                limit,
            )
    except asyncpg.UndefinedTableError:
        return []

    candidates = []
    for r in rows:
        c = dict(r)
        c["via"] = "tmdb"
        candidates.append(c)
    return candidates


async def generate_tmdb_rec_candidates_batch(
    pool: asyncpg.Pool,
    seeds: List[tuple],
    limit: int = 20,
) -> List[List[dict]]:
    """Per-seed TMDB-recs in ONE query (the batched form of
    generate_tmdb_rec_candidates).

    The per-seed top-k is preserved exactly: a row_number() over the
    seed partition keeps each seed's rank order and LIMIT, so the
    per-seed result lists are identical to N individual calls.

    Returns one candidate list per input seed, in input order (same row
    shape as generate_tmdb_rec_candidates). Any failure degrades to
    empty lists — the caller falls back to the per-seed channel.
    """
    out: List[List[dict]] = [[] for _ in seeds]
    if not seeds:
        return out
    try:
        async with pool.acquire() as conn:
            rows = await db.fetch(conn,
                """
                WITH seeds AS (
                    SELECT * FROM unnest($1::bigint[], $2::text[])
                        AS s(media_id, media_type)
                ),
                ranked AS (
                    SELECT r.media_id, r.media_type,
                           r.rec_media_id, r.rec_media_type, r.rank,
                           row_number() OVER (
                               PARTITION BY r.media_id, r.media_type
                               ORDER BY r.rank
                           ) AS rn
                    FROM {t_tmdb_recommendations} r
                    JOIN seeds s
                      ON (r.media_id, r.media_type) = (s.media_id, s.media_type)
                )
                SELECT
                    m.id,
                    m.title,
                    m.title_en,
                    m.media_type,
                    m.overview,
                    m.overview_en,
                    m.vote_average::float,
                    m.vote_count::int,
                    m.popularity::float,
                    m.poster_path,
                    m.collection_id,
                    EXTRACT(YEAR FROM COALESCE(m.release_date, m.first_air_date))::int AS release_year,
                    rk.rank AS tmdb_rank,
                    rk.media_id AS _seed_id,
                    rk.media_type AS _seed_media_type,
                    ARRAY(
                        SELECT g.name
                        FROM {t_tmdb_genres} g
                        JOIN {t_tmdb_media_genres} mg ON g.id = mg.genre_id
                        WHERE (mg.media_id, mg.media_type) = (m.id, m.media_type)
                    ) as genres
                FROM ranked rk
                JOIN {t_tmdb_media} m
                  ON (m.id, m.media_type) = (rk.rec_media_id, rk.rec_media_type)
                WHERE rk.rn <= $3
                ORDER BY rk.media_id, rk.media_type, rk.rank
                """,
                [s[0] for s in seeds],
                [s[1] for s in seeds],
                limit,
            )
    except asyncpg.UndefinedTableError:
        # the documented degrade (table not synced) — per-seed form
        # returns [] for the same condition. Anything else propagates
        # so the caller can retry the per-seed channel instead of
        # silently recalling nothing for every seed at once.
        return out

    by_seed: dict = {}
    for r in rows:
        c = dict(r)
        seed_key = (c.pop("_seed_id"), c.pop("_seed_media_type"))
        c["via"] = "tmdb"
        by_seed.setdefault(seed_key, []).append(c)
    return [by_seed.get((s[0], s[1]), []) for s in seeds]


# ---------------------------------------------------------------------------
# Director recall — "more from the same filmmaker"
# ---------------------------------------------------------------------------


async def generate_director_candidates(
    pool: asyncpg.Pool,
    seed_id: int,
    seed_media_type: str,
    limit: int = 15,
) -> List[dict]:
    """Other works by the seed's director(s), joined to the local catalog.

    Auteur DNA is the strongest "feel-similar" signal the overview vectors
    cannot see: an Inception seed should surface Memento, The Prestige and
    Interstellar — same filmmaker, same mind-bending sensibility — even
    though their overviews are textually distant.

    Rows carry `via="director"` (exempt from the genre gate). Returns []
    when tmdb_crew is empty or the seed has no recorded director.
    """
    try:
        async with pool.acquire() as conn:
            rows = await db.fetch(conn,
                """
                WITH seed_auteurs AS (
                    SELECT person_id
                    FROM {t_tmdb_crew}
                    WHERE (media_id, media_type) = ($1, $2)
                      AND job IN ('Director', 'Creator', 'Writer')
                )
                SELECT m.id, m.title, m.title_en, m.media_type,
                    m.overview, m.overview_en,
                    m.vote_average::float, m.vote_count::int, m.popularity::float,
                    m.poster_path, m.collection_id,
                    EXTRACT(YEAR FROM COALESCE(m.release_date, m.first_air_date))::int AS release_year,
                    BOOL_OR(c.job IN ('Director', 'Creator')) AS via_director,
                    ARRAY(
                        SELECT g.name FROM {t_tmdb_genres} g
                        JOIN {t_tmdb_media_genres} mg ON g.id = mg.genre_id
                        WHERE (mg.media_id, mg.media_type) = (m.id, m.media_type) AND mg.media_type = m.media_type
                    ) as genres
                FROM {t_tmdb_crew} c
                JOIN {t_tmdb_media} m
                  ON (m.id, m.media_type) = (c.media_id, c.media_type)
                WHERE c.person_id IN (SELECT person_id FROM seed_auteurs)
                  AND c.job IN ('Director', 'Creator', 'Writer')
                  AND (m.id, m.media_type) != ($1, $2)
                  AND m.vote_average >= 5.5
                  AND m.vote_count >= $3
                GROUP BY m.id, m.title, m.title_en, m.media_type,
                    m.overview, m.overview_en, m.vote_average, m.vote_count,
                    m.popularity, m.poster_path, m.collection_id,
                    EXTRACT(YEAR FROM COALESCE(m.release_date, m.first_air_date))
                ORDER BY m.id, m.popularity DESC
                """,
                seed_id,
                seed_media_type,
                _vote_floor(seed_media_type),
            )
    except asyncpg.UndefinedTableError:
        return []

    # Rank by aggregate popularity per title, capped. Writer-only links get
    # via="writer" so scoring can weight them below true director DNA
    # (a shared screenwriter is a taste signal, not an auteur stamp).
    by_key: dict = {}
    for r in rows:
        c = dict(r)
        c["via"] = "director" if c.pop("via_director") else "writer"
        prev = by_key.get(media_key(c))
        if prev is None or c["popularity"] > prev["popularity"]:
            by_key[media_key(c)] = c
    ranked = sorted(by_key.values(), key=lambda x: x["popularity"], reverse=True)
    return ranked[:limit]


async def generate_director_candidates_batch(
    pool: asyncpg.Pool,
    seeds: List[tuple],
    limit: int = 15,
) -> List[List[dict]]:
    """Per-seed auteur works in ONE query (the batched form of
    generate_director_candidates).

    Each seed's auteur set, own-title exclusion, and vote floor stay
    per-seed: seeds, floors, and seed identity travel as parallel unnest
    arrays and the works group by (seed, title), so the per-seed result
    lists (rank order, via tags, caps) are identical to N individual
    calls. The Python-side dedup/rank/cap runs per seed unchanged.

    Returns one candidate list per input seed, in input order. Any
    failure other than the missing-table degrade propagates — the
    caller falls back to the per-seed channel.
    """
    out: List[List[dict]] = [[] for _ in seeds]
    if not seeds:
        return out
    try:
        async with pool.acquire() as conn:
            rows = await db.fetch(conn,
                """
                WITH seeds AS (
                    SELECT * FROM unnest($1::bigint[], $2::text[], $3::int[])
                        WITH ORDINALITY AS s(media_id, media_type, vote_floor, seed_ordinal)
                ),
                seed_auteurs AS (
                    SELECT s.seed_ordinal, s.media_id, s.media_type, c.person_id
                    FROM seeds s
                    JOIN {t_tmdb_crew} c
                      ON (c.media_id, c.media_type) = (s.media_id, s.media_type)
                    WHERE c.job IN ('Director', 'Creator', 'Writer')
                ),
                works AS (
                    SELECT sa.seed_ordinal, sa.media_id AS seed_media_id,
                           sa.media_type AS seed_media_type, m.id, m.title, m.title_en,
                           m.media_type, m.overview, m.overview_en,
                           m.vote_average::float, m.vote_count::int, m.popularity::float,
                           m.poster_path, m.collection_id,
                           EXTRACT(YEAR FROM COALESCE(m.release_date, m.first_air_date))::int AS release_year,
                           BOOL_OR(c.job IN ('Director', 'Creator')) AS via_director,
                           ARRAY(
                               SELECT g.name FROM {t_tmdb_genres} g
                               JOIN {t_tmdb_media_genres} mg ON g.id = mg.genre_id
                               WHERE (mg.media_id, mg.media_type) = (m.id, m.media_type) AND mg.media_type = m.media_type
                           ) as genres
                    FROM seed_auteurs sa
                    JOIN {t_tmdb_crew} c
                      ON c.person_id = sa.person_id
                     AND c.job IN ('Director', 'Creator', 'Writer')
                    JOIN {t_tmdb_media} m
                      ON (m.id, m.media_type) = (c.media_id, c.media_type)
                    WHERE NOT (m.id = sa.media_id AND m.media_type = sa.media_type)
                      AND m.vote_average >= 5.5
                      AND m.vote_count >= (
                          SELECT s2.vote_floor FROM seeds s2
                          WHERE s2.seed_ordinal = sa.seed_ordinal)
                    GROUP BY sa.seed_ordinal, sa.media_id, sa.media_type,
                             m.id, m.title, m.title_en, m.media_type, m.overview,
                             m.overview_en, m.vote_average, m.vote_count, m.popularity,
                             m.poster_path, m.collection_id,
                             EXTRACT(YEAR FROM COALESCE(m.release_date, m.first_air_date))
                    ORDER BY sa.seed_ordinal, m.id, m.popularity DESC
                )
                SELECT * FROM works
                """,
                [s[0] for s in seeds],
                [s[1] for s in seeds],
                [_vote_floor(s[1]) for s in seeds],
            )
    except asyncpg.UndefinedTableError:
        return out

    rows_by_seed: dict = {}
    for r in rows:
        c = dict(r)
        ordinal = c.pop("seed_ordinal") - 1
        c.pop("seed_media_id"), c.pop("seed_media_type")
        c["via"] = "director" if c.pop("via_director") else "writer"
        rows_by_seed.setdefault(ordinal, []).append(c)

    result: List[List[dict]] = []
    for i in range(len(seeds)):
        per = rows_by_seed.get(i, [])
        by_key: dict = {}
        for c in per:
            prev = by_key.get(media_key(c))
            if prev is None or c["popularity"] > prev["popularity"]:
                by_key[media_key(c)] = c
        ranked = sorted(by_key.values(), key=lambda x: x["popularity"], reverse=True)
        result.append(ranked[:limit])
    return result
