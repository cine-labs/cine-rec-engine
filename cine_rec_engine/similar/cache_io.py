"""The cache side of the pipeline: the read (with the re-weight a hit may
need) and the write.

The cached payload is user-agnostic and stays so: whatever depends on
the user runs on the copy a call gets, never on the stored list.
"""

from __future__ import annotations

from typing import Dict, List, NamedTuple, Optional

from loguru import logger

from .. import metrics as _metrics
from ..layers import hooks as _hooks
from .state import SimilarRequest, SimilarState


class CacheHit(NamedTuple):
    results: List[dict]
    movie_ratio: float


async def cache_lookup(cache, key: str, req: SimilarRequest) -> Optional[CacheHit]:
    """What the cache holds for this request, or None on a miss.

    Raises whatever the cache raises — the caller decides what a failing
    cache means (here: compute instead).
    """
    cached = await cache.get(key)
    _metrics.observe_cache("hit" if cached else "miss")
    if not cached:
        return None
    logger.debug(f"Recommendation cache HIT: {len(req.tmdb_ids)} seeds")
    # Stored format: {"movie_ratio": float, "results": list,
    #                 "seed_ids": list, "raw_per_seed": dict}
    if isinstance(cached, dict):
        movie_ratio = cached["movie_ratio"]
        results = cached["results"]

        # Re-weight if seed_weights provided and raw data available
        if (
            req.seed_weights is not None
            and "raw_per_seed" in cached
            and "seed_ids" in cached
        ):
            results = reweight_from_raw(
                cached["seed_ids"],
                cached["raw_per_seed"],
                cached["results"],
                req.seed_weights,
            )
    else:
        # Legacy cache format (list only) — backward compat
        movie_count = sum(1 for r in cached if r["media_type"] == "movie")
        movie_ratio = movie_count / len(cached) if cached else 1.0
        results = cached
    return CacheHit(results, movie_ratio)


async def cache_store(svc, cache, key: str, st: SimilarState) -> None:
    """Store the list as it left the reranker. A failed store is logged
    and forgotten: the cache is an optimization, never a dependency.

    An hour, as ever — but a minute when a layer failed or was skipped
    on the way: that list lacks the layer (`layers.hooks.cache_ttl`)."""
    if not cache:
        return
    try:
        await cache.set(
            key,
            {
                "movie_ratio": st.movie_ratio,
                "results": st.results,
                "seed_ids": [s["id"] for s in st.seed_infos],
                "raw_per_seed": st.raw_per_seed,
            },
            ttl=_hooks.cache_ttl(svc, st),
        )
        _metrics.observe_cache("store")
        logger.debug(f"Recommendation cache STORE: {st.req.tmdb_ids}")
    except Exception as e:
        logger.debug(f"Recommendation cache store error: {e}")


def _as_int_key(value) -> Optional[int]:
    """int form of a cache-payload key, or None when it is not one.

    Both cache backends are JSON, so the int keys written at store time
    come back as strings ("155") on a hit.
    """
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def reweight_from_raw(
    seed_ids: list[int],
    raw_per_seed: dict,
    cached_results: list[dict],
    seed_weights: Dict[int, float],
) -> list[dict]:
    """Re-compute weighted average from cached raw per-seed scores.

    Used when a cached result is hit but the caller provides different seed_weights.
    The payload arrives JSON-restored, so both key levels of raw_per_seed
    may be strings — they are normalized back to ints here.
    """
    weights = [1.0 / float(seed_weights.get(sid, 1.0)) for sid in seed_ids]
    total_weight = sum(weights)
    if total_weight <= 0:
        return cached_results

    result_map = {r["tmdb_id"]: r for r in cached_results}
    result = []
    for cid, seed_map in raw_per_seed.items():
        if not seed_map:
            continue
        cid_key = _as_int_key(cid)
        scores = {sid_key: score for sid, score in seed_map.items()
                  if (sid_key := _as_int_key(sid)) is not None}
        weighted = sum(
            scores[sid] * w for sid, w in zip(seed_ids, weights) if sid in scores
        )
        if weighted <= 0:
            continue
        avg = weighted / total_weight
        orig = result_map.get(cid_key)
        if orig:
            result.append({**orig, "score": avg})
    result.sort(key=lambda x: x["score"], reverse=True)
    return result
