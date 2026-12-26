"""Stages 5 and 6 — the prefilter and the enrichment.

The order inside `enrich_pool` is the engine's own and it is load-bearing:
the recalled candidates are enriched and given their semantic similarity
first, and the caller's outside candidates are merged after — so those
score without enrichment, on the bigram cosine. (The RFC keeps this as
an open decision; layer Enrichers run over the final pool for that
reason.)"""

from __future__ import annotations

from typing import List, Set

from loguru import logger

from ..layers import hooks as _hooks
from ..queries import apply_recall_filters, enrich_by_key, filters_fingerprint
from ..scoring import optimize_candidate_selection, semantic_similarity_by_key
from .state import MediaKey, SimilarState, media_key, seed_guard


async def prefilter(svc, st: SimilarState) -> bool:
    """Session filters at the recall boundary, then the rating and vote
    floors, the genre gate and the curated cap. False when the filters
    left nothing.

    Both run before the scoring and the limit cut, so the limit keeps its
    meaning (RFC §3).

    Rows a layer's channel recalled sit the core selection out and take
    a reserved seat after it (`layers.hooks.reserve_intake`): the core
    keeps at most 105 via-tagged rows and theirs arrive last, so inside
    the selection a layer channel would contribute nothing. With no
    layer channel the pool is exactly what it was."""
    req = st.req
    if req.session_filters:
        st.candidates = await apply_recall_filters(
            svc.pool, st.candidates, req.session_filters)
        # The caller's outside candidates are filtered on their own when
        # they join; with some to come, an empty pool is not the end.
        if not st.candidates and not (req.extra_candidates or req.extra_factory):
            logger.debug(
                f"Recommendation: filters {filters_fingerprint(req.session_filters)}"
                f" removed every candidate for {req.tmdb_ids}")
            return False

    # every seed's genres, for the overlap gate
    all_genres: List[str] = []
    for s in st.seed_infos:
        all_genres.extend(s["genres"])

    pool = st.candidates
    layer_keys = {media_key(row) for rows in st.layer_intake.values() for row in rows}
    core_rows = [c for c in pool if media_key(c) not in layer_keys] if layer_keys else pool
    st.candidates = optimize_candidate_selection(core_rows, all_genres, target_count=150)
    _hooks.reserve_intake(st, pool)
    return True


async def enrich_pool(svc, st: SimilarState) -> None:
    """Enrich the pool with crew, cast, keywords and the rest, give every
    seed × candidate pair its semantic similarity, then merge the
    caller's outside candidates."""
    req = st.req
    cand_keys = [media_key(c) for c in st.candidates]
    st.enriched = await enrich_by_key(svc.pool, cand_keys)

    # One batched cross-join query per blend column instead of one query
    # per seed. `_score_candidate_vs_seed` is synchronous, so all
    # similarities are fetched up-front and passed in. Similarities
    # already harvested from the KNN ranking results are kept (they are
    # the same cosine, computed for free). Missing embeddings silently
    # degrade to legacy bigram similarity.
    emb_column = req.emb_column
    if cand_keys:
        given: Set[MediaKey] = set()
        extra = {"given_seeds": given} if req.seed_vectors else {}
        try:
            # A space on a layer's own table has a query of its own.
            batched = await _hooks.pair_similarity(svc, st)
            if batched is None:
                batched = await semantic_similarity_by_key(
                    svc.pool,
                    [media_key(s) for s in st.seed_infos],
                    cand_keys,
                    columns=[emb_column] if emb_column else None,
                    weights=[1.0] if emb_column else None,
                    seed_vectors=req.seed_vectors,
                    **extra,
                )
        except Exception as e:
            st.mark_degraded(f"the overview cosine failed: {e!r}")
            batched = {}
            given.clear()
        # The harvest was measured from the stored vector: for a seed whose
        # vector the caller gave, those are not its similarities.
        for seed_key in given:
            st.seed_sim_by_seed.pop(seed_key, None)
        for seed_key, sims in batched.items():
            existing = st.seed_sim_by_seed.setdefault(seed_key, {})
            for key, sim in sims.items():
                existing.setdefault(key, sim)

    # Caller-injected candidates (user-vector ANN, /by-text's recall):
    # merged through the same (id, media_type) dedup + seed guard as the
    # recall channels.
    # The factory form resolves HERE — a cache hit returns before this
    # point, so its ANN query never runs when the list is already
    # cached. A factory failure degrades to no extras, like the eager
    # path always has.
    extras = req.extra_candidates
    if req.extra_factory and not extras:
        try:
            extras = await req.extra_factory()
        except Exception as e:
            st.mark_degraded(f"the outside candidates failed: {e!r}")
            extras = None
    if extras:
        guarded = seed_guard(req)
        fresh: List[dict] = []
        for c in extras:
            key = media_key(c)
            if key not in st.seen_keys and key not in guarded:
                st.seen_keys.add(key)
                fresh.append(c)
        # They were recalled after the prefilter, so the session filters
        # see them here.
        if req.session_filters:
            fresh = await apply_recall_filters(svc.pool, fresh, req.session_filters)
        st.candidates.extend(fresh)
