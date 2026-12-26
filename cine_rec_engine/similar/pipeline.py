"""find_similar itself: the stages in order, over one SimilarState.

    resolve → cache_lookup → on a hit: personalize, and return
           → load_seeds → recall → prefilter → enrich → score → rerank
           → cache_store → personalize

Every stage is timed into /metrics, with or without layers, so the cost
of the pipeline itself stays visible. The names tests and benchmarks
replace live on the `find_similar` module; `seam` is how they are
reached, at call time."""

from __future__ import annotations

import time
from typing import Awaitable, Callable, Dict, List, Optional, Tuple, Union

from loguru import logger

from .. import metrics as _metrics
from ..layers import hooks as _hooks
from ..layers.registry import layers_of
from .cache_io import cache_lookup, cache_store
from .enrich import enrich_pool, prefilter
from .personalize import personalize, start_user_prefetch
from .rerank import finalize_scores
from .resolve import build_cache_key, resolve_request
from .score import score_candidates
from .seam import dispatch_seed_sync, get_cache
from .seeds import attach_seed_cinematic, load_seed_infos
from .state import SimilarAnswer, SimilarState


class _Timed:
    """`with _Timed("recall"): ...` — one stage's wall time into /metrics,
    recorded even when the stage raises. A plain class, not a generator
    context manager: it runs on the cache-hit path, where microseconds
    show."""

    __slots__ = ("name", "t0")

    def __init__(self, name: str) -> None:
        self.name = name

    def __enter__(self) -> "_Timed":
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *_exc) -> None:
        _metrics.observe_stage(self.name, (time.perf_counter() - self.t0) * 1000)


async def find_similar(
    svc,
    tmdb_id: Union[int, List[int], List[Tuple[int, str]]],
    limit: Optional[int] = None,
    randomness: float = 0.0,
    allow_cross_media: bool = False,
    seed_weights: Optional[Dict[int, float]] = None,
    media_type: Optional[str] = None,
    rec_model: Optional[str] = None,
    exclude: Optional[set] = None,
    seed_vectors: Optional[Dict[int, Dict[str, list]]] = None,
    seed_info_override: Optional[dict] = None,
    user_id: Optional[int] = None,
    extra_candidates: Optional[List[dict]] = None,
    extra_factory: Optional[Callable[[], Awaitable[List[dict]]]] = None,
    extra_limit: int = 60,
    filters: Optional[dict] = None,
    explore: Optional[float] = None,
    user_context: Optional[dict] = None,
    sync_mode: Optional[str] = None,
) -> List[dict]:
    """Find similar movies/series, ranked by score.

    Supports single seed (tmdb_id: int) or multi-seed (tmdb_id: List[int]).
    Multi-seed scores each candidate against ALL seeds and averages the scores.
    Results are balanced by media_type proportion of the seeds.

    Results are cached in Redis (TTL: 1h).
    Subsequent calls for the same tmdb_id(s) return instantly.

    Args:
        tmdb_id: TMDB ID (int), list of TMDB IDs, or list of (tmdb_id, media_type)
            tuples. If int, treated as [int]. Up to 20 seeds (MAX_SEEDS).
        limit: Max results to return (None = no limit, return all).
        randomness: Noise factor for controlled shuffling (0.0 = deterministic).
            0.0 = exact score order (best match first)
            0.1-0.3 = slight shuffle, close scores may swap
            0.5+ = significant randomness, still biased toward top scores
        allow_cross_media: If True, candidates from both movies and series
            are included regardless of the seed's media_type. Default False
            preserves the same-type-only behavior.
        seed_weights: tmdb_id -> INFLUENCE (higher = MORE influence;
            internally inverted to 1/w). Passing personalization w_i
            values directly is correct; passing inverse weights is the
            classic mistake.
            Controls the relative influence of each seed on scoring via
            Final_Score(c) = Σ(Score(c, sᵢ) · 1/wᵢ) / Σ(1/wᵢ).
            Weight 1 = full influence (default), weight 2 = half influence,
            weight N = 1/N influence. Only relative ratios matter
            (e.g., 1:2 is the same as 50:100). Works with any positive value.
        rec_model: Per-user model key from user_models.REC_MODELS
            (/set_model). None or 'ensemble' keeps the process-global
            config; a solo key swaps the KNN retrieval column, collapses
            the cosine blend to that column, and applies its tuned
            cosine feature weight.
        seed_vectors: {tmdb_id: {embedding column: vector}} the caller
            computed. The candidates' similarity to that seed is measured
            from the given vector instead of the stored one, whichever
            channel recalled them. The KNN channel itself still searches
            by the stored vector. A vector of another dimension is
            ignored, with a warning.
        exclude: Optional set of (tmdb_id, media_type) pairs the user
            already watched — filtered from the results AFTER the cache
            (the cached payload stays user-agnostic) and BEFORE the
            media-type balancing, in both the cache-hit and fresh paths.
        extra_candidates: Pre-recalled rows (e.g. user-vector ANN)
            merged into the candidate pool; carry `via` to bypass the
            genre gate, `knn_similarity` to feed the cosine feature.
        extra_factory: Lazy form of extra_candidates — awaited only on
            the compute path (a cache hit never calls it, so the ANN
            query behind it is skipped when the answer is already
            cached). The cache key records extra_limit instead of the
            fetched row count, so the key stays stable across requests.
        extra_limit: The limit extra_factory recalls with — part of
            the cache key when extra_factory is given.
        filters: Session/context filters (RFC §3): year_min, year_max,
            genre_ids, exclude_genre_ids, max_runtime (minutes,
            movies only — tv has no runtime). Validated by
            queries.normalize_filters (ValueError on bad input),
            hashed into the cache key, and applied at the recall
            boundary BEFORE scoring and the limit cut.
        explore: Exploration budget share override (RFC §2), 0.0–0.5.
            None = config EXPLORE_SHARE (default 0.12); 0 disables.
            Post-cache and per-user, deterministic: eligible picks
            are genre-disjoint from the user's top clusters AND
            affinity ≥ the main list's median.
        user_context: Precomputed per-request context {"exclusions":
            set, "uvec": list} — a page computes it once and threads
            it through every row instead of re-querying per row.
            Pure optimization; results are identical without it.
        user_id: Per-user context — merges the user's watched ∪ rated
            ∪ disliked pairs into `exclude`, advances sagas, then
            applies a GENTLE taste tilt: near-tied candidates break
            toward the user's profile (boost-only, capped by
            USER_TILT_ALPHA, applied after the hard filters, per
            request — the shared cache stays user-agnostic). The
            seed's relevance stays primary; this reorders near-ties,
            never the candidate pool. Explicit `exclude` kept.
        sync_mode: On-demand TMDB sync for cold seeds — "blocking"
            (default, the CINE_REC_SYNC_MODE env value) awaits the
            fetch inline so the behavioral channel is part of THIS
            answer; "background" answers immediately from the other
            channels and warms the seed fire-and-forget for the next
            press. Only affects a seed's very first query (cache hits
            and warm seeds never wait).

    Returns:
        List of dicts sorted by score (descending), each containing:
        - tmdb_id: int
        - score: float
        - title: str
        - media_type: str
        - rating: float
        - genres: list[str]
        - poster_path: str | None
    """
    answer = await find_similar_detailed(
        svc, tmdb_id, limit=limit, randomness=randomness,
        allow_cross_media=allow_cross_media, seed_weights=seed_weights,
        media_type=media_type, rec_model=rec_model, exclude=exclude,
        seed_vectors=seed_vectors, seed_info_override=seed_info_override, user_id=user_id,
        extra_candidates=extra_candidates, extra_factory=extra_factory,
        extra_limit=extra_limit, filters=filters, explore=explore,
        user_context=user_context, sync_mode=sync_mode)
    return answer.results


async def find_similar_detailed(
    svc,
    tmdb_id: Union[int, List[int], List[Tuple[int, str]]],
    limit: Optional[int] = None,
    randomness: float = 0.0,
    allow_cross_media: bool = False,
    seed_weights: Optional[Dict[int, float]] = None,
    media_type: Optional[str] = None,
    rec_model: Optional[str] = None,
    exclude: Optional[set] = None,
    seed_vectors: Optional[Dict[int, Dict[str, list]]] = None,
    seed_info_override: Optional[dict] = None,
    user_id: Optional[int] = None,
    extra_candidates: Optional[List[dict]] = None,
    extra_factory: Optional[Callable[[], Awaitable[List[dict]]]] = None,
    extra_limit: int = 60,
    filters: Optional[dict] = None,
    explore: Optional[float] = None,
    user_context: Optional[dict] = None,
    sync_mode: Optional[str] = None,
) -> SimilarAnswer:
    """`find_similar` — the same arguments, the same list — with whether
    the answer is degraded: a recall channel, the overview cosine or a
    layer failed while it was computed. A degraded list is cached for a
    minute, and a hit on it is degraded too."""
    layers = layers_of(svc)
    with _Timed("resolve"):
        req = resolve_request(
            tmdb_id, limit=limit, randomness=randomness,
            allow_cross_media=allow_cross_media, seed_weights=seed_weights,
            media_type=media_type, rec_model=rec_model, exclude=exclude,
            seed_vectors=seed_vectors, seed_info_override=seed_info_override,
            user_id=user_id, extra_candidates=extra_candidates,
            extra_factory=extra_factory, extra_limit=extra_limit,
            filters=filters, explore=explore, user_context=user_context,
            sync_mode=sync_mode, layers=layers)
        cache_key = await _hooks.cache_key(svc, build_cache_key(svc, req))
        prefetch = start_user_prefetch(svc, req)

    cache = await get_cache()
    if cache:
        try:
            with _Timed("cache_lookup"):
                hit = await cache_lookup(cache, cache_key, req)
            if hit is not None:
                # The stored payload stays user-agnostic: the per-user
                # pass runs on the copy this call got.
                with _Timed("personalize"):
                    run = (layers.runtime.run(svc.pool, req, None)
                           if layers.rerankers_post else None)
                    results = await personalize(
                        svc, req, prefetch, hit.results, hit.movie_ratio, layer_run=run)
                return SimilarAnswer(
                    results, hit.degraded or bool(run is not None and run.degraded))
        except Exception as e:
            logger.debug(f"Recommendation cache error: {e}")

    st = SimilarState(req=req, cache=cache, layers=layers)

    with _Timed("load_seeds"):
        if not await load_seed_infos(svc, st):
            return SimilarAnswer([])
        seed_infos = st.seed_infos
        failure = await attach_seed_cinematic(svc, seed_infos)
        if failure is not None:
            st.mark_degraded(f"the seeds' cinematic tags failed: {failure!r}")
        await _hooks.enrich_seeds(svc, st)

        # What the list is balanced to: the share of the seeds that are
        # movies.
        movie_count = sum(1 for s in seed_infos if s["media_type"] == "movie")
        st.movie_ratio = movie_count / len(seed_infos)

        # On-demand TMDB sync: seeds without locally cached behavioral
        # recommendations get them fetched now (bounded, rate-limited).
        # After the first query of a seed this is a no-op DB check;
        # background mode moves a cold seed's first press off the
        # request path (see the shim's _dispatch_seed_sync).
        await dispatch_seed_sync(
            svc.pool, [(s["id"], s["media_type"]) for s in seed_infos],
            req.sync_mode)

    with _Timed("recall"):
        # The four core channels — and the layers' next to them, when
        # there are any — then the merge.
        await _hooks.recall(svc, st)
    if not st.candidates:
        logger.debug(f"Recommendation: no candidates for {req.tmdb_ids}")
        return SimilarAnswer([], st.degraded)

    with _Timed("prefilter"):
        if not await prefilter(svc, st):
            return SimilarAnswer([], st.degraded)

    with _Timed("enrich"):
        await enrich_pool(svc, st)
        # Over the final pool, after the outside candidates were merged.
        await _hooks.enrich_candidates(svc, st)

    with _Timed("score"):
        await _hooks.compute_features(svc, st)
        score_candidates(st)

    with _Timed("rerank"):
        # The engine's four steps — and the layers' rerankers among them,
        # when there are any.
        await _hooks.rerank(svc, st)
        finalize_scores(st)

    if cache:
        with _Timed("cache_store"):
            await cache_store(svc, cache, cache_key, st)

    with _Timed("personalize"):
        results = await personalize(svc, req, prefetch, st.results, st.movie_ratio,
                                    layer_run=st.layer_run)
    return SimilarAnswer(results, st.degraded)
