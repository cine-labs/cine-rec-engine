"""Stage 8 — rerank: the same-story dedup, the two auteur decays and
the MMR selection, in that order.

Each stage re-sorts by itself, because each one moves scores or order.
`finalize_scores` rounds and logs; the cache store follows it.

The four steps are also the slots a layer's Reranker sorts itself among
(`layers.hooks.rerank` interleaves them by `order`, and a `replaces`
takes one's place): `core_steps` is that form of the same four."""

from __future__ import annotations

from typing import Callable, List, Tuple

from loguru import logger

from ..config import (
    AUTEUR_DECAY_FACTORS,
    GENRE_MISMATCH_AUTEUR_FACTOR,
    MMR_ENABLED,
    MMR_LAMBDA,
)
from ..layers.api import CORE_RERANK_PARTS
from ..scoring import canonical_genres
from . import seam
from .state import SimilarState, result_key

#: (order, name, step) — the names are `CORE_RERANK_PARTS`, in that order.
CoreStep = Tuple[int, str, Callable[[], None]]


def core_steps(st: SimilarState) -> List[CoreStep]:
    """The engine's four steps as (order, name, run)."""
    seed_director_ids = _seed_director_ids(st)
    dedup, auteur, genre, mmr = CORE_RERANK_PARTS
    return [
        (100, dedup, lambda: dedup_same_story(st)),
        (200, auteur, lambda: auteur_decay(st, seed_director_ids)),
        (300, genre, lambda: genre_mismatch_auteur(st, seed_director_ids)),
        (400, mmr, lambda: mmr_select(st)),
    ]


def rerank(st: SimilarState) -> None:
    for _, _, step in core_steps(st):
        step()


def dedup_same_story(st: SimilarState) -> None:
    """Sort by score (the deterministic base order), then keep one
    representative per story — remakes and re-series of the same title,
    or the same collection — so duplicates stop wasting list slots. Done
    before the cache store, so cached lists are deduped too."""
    st.results.sort(key=lambda x: x["score"], reverse=True)
    before = len(st.results)
    st.results = seam.dedup_same_story(st.results)
    if len(st.results) != before:
        logger.debug(f"same-story dedup: {before} -> {len(st.results)}")


def _seed_director_ids(st: SimilarState) -> set:
    seed_director_ids: set = set()
    for s in st.seed_infos:
        seed_director_ids.update(s.get("director_ids") or [])
    return seed_director_ids


def auteur_decay(st: SimilarState, seed_director_ids: set) -> None:
    """Geometric decay per over-represented director. The seed director's
    FIRST title keeps its full score, the second decays, the third and
    beyond decay harder. A Villeneuve seed still surfaces Dune and Enemy,
    but Prisoners and Sicario can no longer squat in every slot while
    cerebral matches starve — a recall channel bug must surface loudly."""
    if not (seed_director_ids and len(AUTEUR_DECAY_FACTORS) > 1):
        return
    per_director_seen: dict[int, int] = {}
    for r in st.results:
        cand_dir_ids = st.enriched.get(result_key(r), {}).get("director_ids") or []
        shared = seed_director_ids & set(cand_dir_ids)
        if not shared:
            continue
        occurrence = max(per_director_seen.get(p, 0) + 1 for p in shared)
        for p in shared:
            per_director_seen[p] = per_director_seen.get(p, 0) + 1
        idx = min(occurrence, len(AUTEUR_DECAY_FACTORS)) - 1
        r["score"] *= AUTEUR_DECAY_FACTORS[idx]
    # Re-sort: the decay moved scores, the list order must follow —
    # otherwise the limit slice keeps the pre-decay ranking.
    st.results.sort(key=lambda x: x["score"], reverse=True)


def genre_mismatch_auteur(st: SimilarState, seed_director_ids: set) -> None:
    """Genre-conditional auteur decay: a SECOND-plus title from the seed
    director whose genres do NOT overlap the seed's is the Sicario-for-
    Arrival failure — auteur brand with zero thematic bridge. Same-director
    titles that DO share the seed's genre world (Dune for Arrival) keep
    their full score."""
    if not seed_director_ids:
        return
    seed_genre_set = set()
    for s in st.seed_infos:
        seed_genre_set.update(canonical_genres(s.get("genres", [])))
    for r in st.results:
        cand_dir_ids = st.enriched.get(result_key(r), {}).get("director_ids") or []
        shared = seed_director_ids & set(cand_dir_ids)
        if not shared:
            continue
        cand_genre_set = canonical_genres(r.get("genres") or [])
        if not (seed_genre_set & cand_genre_set):
            r["score"] *= GENRE_MISMATCH_AUTEUR_FACTOR
    st.results.sort(key=lambda x: x["score"], reverse=True)


def mmr_select(st: SimilarState) -> None:
    """Greedy Maximal Marginal Relevance over the fully re-ranked list,
    immediately before the final limit: each pick maximizes
    λ·relevance_norm − (1−λ)·max_sim(c, already_selected). Relevance is
    min-max normalized per list (both terms in [0,1], λ = true 70/30).
    Similarity graded: collection 1.0 > director 0.85 > genre Jaccard
    capped 0.5. λ=1.0 control skips the loop entirely."""
    limit = st.req.limit
    if MMR_ENABLED and limit and MMR_LAMBDA < 1.0 and len(st.results) > (limit or 0):
        st.results = seam.mmr_order(st.results, MMR_LAMBDA, limit)


def finalize_scores(st: SimilarState) -> None:
    """Round to three decimals. The variety noise is applied AFTER the
    media balancing (applying it before let noise-shuffled movies win
    slots that the tv-balance then dropped), so it is not rounded here."""
    for r in st.results:
        r["score"] = round(r["score"], 3)

    logger.info(
        f"Recommendation: {len(st.req.tmdb_ids)} seeds -> {len(st.results)} results "
        f"(movie_ratio={st.movie_ratio:.0%}, limit={st.req.limit}, "
        f"randomness={st.req.randomness})"
    )
