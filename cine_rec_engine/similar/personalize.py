"""Stage 9 — the per-user pass, the limit with the media-type balance,
and the noise. One function for the cache-hit path and the compute
path."""

from __future__ import annotations

import asyncio
from typing import Any, List, Optional

from ..layers import hooks as _hooks
from . import seam
from .state import SimilarRequest, seed_guard_ids


def start_user_prefetch(svc, req: SimilarRequest) -> dict:
    """Start the exclusion set and the seed-saga block alongside the
    cache read (and, on a miss, the recall fan-out), so the per-user pass
    awaits background work instead of serializing two query chains after
    it. They depend only on the request, never on the result list. Both
    coroutines degrade internally (they never raise), so a task abandoned
    by an error elsewhere in the hit branch cannot leak an unretrieved
    exception."""
    prefetch: dict = {}
    if req.exclude is not None:
        if (req.user_context or {}).get("exclusions") is None:
            prefetch["merged"] = asyncio.ensure_future(
                svc._merged_exclusions(req.exclude, req.user_id))
        prefetch["blocked"] = asyncio.ensure_future(
            svc._seed_saga_blocked(seed_guard_ids(req)))
    return prefetch


async def personalize(
    svc,
    req: SimilarRequest,
    prefetch: dict,
    results: List[dict],
    movie_ratio: float,
    layer_run: Optional[Any] = None,
) -> List[dict]:
    """Filter, tilt, cut to the limit, add noise — in that order.

    The per-user pass runs BEFORE the balancing so a freed slot is
    refilled by the next-best candidate, and the noise runs AFTER it, so
    a noise-shuffled title cannot win a slot that the media balance then
    drops. Without a user context (benchmark and eval calls) the pass is
    skipped, to keep comparisons stable — exploration included: the same
    request gets the same list from the cache and from a fresh compute.
    """
    result = results
    # `is not None`, not truthiness: an EMPTY watch set is still a user
    # context — a truthiness check would skip the seed guard entirely for
    # users with no history.
    if req.exclude is not None:
        merged = (req.user_context or {}).get("exclusions")
        if merged is None and "merged" in prefetch:
            merged = await prefetch["merged"]
        elif req.exclude:
            merged = set(merged or ()) | set(req.exclude)
        blocked = (
            await prefetch["blocked"]
            if "blocked" in prefetch else None)
        result = await svc._apply_user_filters(
            result, merged, seed_guard_ids(req), blocked=blocked,
        )
        tilt_ctx = req.user_context if isinstance(req.user_context, dict) else {}
        if req.user_id is not None:
            result = await svc._apply_user_tilt(
                result, req.user_id, req.model_key, context=tilt_ctx)
    else:
        tilt_ctx = {}
    # The layers' `post_cache` rerankers: after the user's own pass, so
    # they see what this user can be shown, and before the cut, so the
    # limit keeps its meaning. Nothing at all without one.
    result = await _hooks.rerank_after_cache(svc, req, result, run=layer_run)
    if req.limit is not None:
        if req.user_id is not None and req.explore_share > 0 \
                and tilt_ctx.get("affinities"):
            result = await svc._apply_exploration(
                result, req.user_id, movie_ratio, req.limit,
                req.explore_share, tilt_ctx)
        else:
            result = seam.balance_by_media_type(result, movie_ratio, req.limit)
    if req.randomness > 0:
        result = seam.apply_noise(result, req.randomness)
        for r in result:
            r["score"] = round(r["score"], 3)
    return result
