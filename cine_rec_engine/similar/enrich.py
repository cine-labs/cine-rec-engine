"""Stages 5 and 6 — the prefilter and the enrichment.

The order inside `enrich_pool` is the engine's own and it is load-bearing:
the recalled candidates are enriched and given their semantic similarity
first, and the caller's outside candidates are merged after — so those
score without enrichment, on the bigram cosine. (The RFC keeps this as
an open decision; layer Enrichers run over the final pool for that
reason.)"""

from __future__ import annotations

from typing import List

from loguru import logger

from ..layers import hooks as _hooks
from ..queries import apply_recall_filters, enrich_candidates_batch, filters_fingerprint
from ..scoring import optimize_candidate_selection, semantic_overview_similarity_batch
from .state import SimilarState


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
        if not st.candidates:
            logger.debug(
                f"Recommendation: filters {filters_fingerprint(req.session_filters)}"
                f" removed every candidate for {req.tmdb_ids}")
            return False

    # every seed's genres, for the overlap gate
    all_genres: List[str] = []
    for s in st.seed_infos:
        all_genres.extend(s["genres"])

    pool = st.candidates
    layer_ids = {row["id"] for rows in st.layer_intake.values() for row in rows}
    core_rows = [c for c in pool if c["id"] not in layer_ids] if layer_ids else pool
    st.candidates = optimize_candidate_selection(core_rows, all_genres, target_count=150)
    _hooks.reserve_intake(st, pool)
    return True


async def enrich_pool(svc, st: SimilarState) -> None:
    """Enrich the pool with crew, cast, keywords and the rest, give every
    seed × candidate pair its semantic similarity, then merge the
    caller's outside candidates."""
    req = st.req
    candidate_ids = [c["id"] for c in st.candidates]
    st.enriched = await enrich_candidates_batch(
        svc.pool, candidate_ids,
        media_types=[c["media_type"] for c in st.candidates],
    )

    # One batched cross-join query per blend column instead of one query
    # per seed. `_score_candidate_vs_seed` is synchronous, so all
    # similarities are fetched up-front and passed in. Similarities
    # already harvested from the KNN ranking results are kept (they are
    # the same cosine, computed for free). Missing embeddings silently
    # degrade to legacy bigram similarity.
    emb_column = req.emb_column
    if candidate_ids:
        try:
            # A space on a layer's own table has a query of its own.
            batched = await _hooks.pair_similarity(svc, st)
            if batched is None:
                batched = await semantic_overview_similarity_batch(
                    svc.pool,
                    [s["id"] for s in st.seed_infos],
                    candidate_ids,
                    columns=[emb_column] if emb_column else None,
                    weights=[1.0] if emb_column else None,
                    seed_vectors=req.seed_vectors,
                )
        except Exception as e:
            logger.debug(f"batched semantic similarity failed: {e}")
            batched = {}
        for sid, cmap in batched.items():
            existing = st.seed_sim_by_seed.setdefault(sid, {})
            for cid, sim in cmap.items():
                existing.setdefault(cid, sim)

    # Caller-injected candidates (user-vector ANN, /by-text's recall):
    # merged through the same dedup + seed guard as the recall channels.
    # The factory form resolves HERE — a cache hit returns before this
    # point, so its ANN query never runs when the list is already
    # cached. A factory failure degrades to no extras, like the eager
    # path always has.
    extras = req.extra_candidates
    if req.extra_factory and not extras:
        try:
            extras = await req.extra_factory()
        except Exception as e:
            logger.debug(f"extra candidates factory failed: {e}")
            extras = None
    if extras:
        seed_id_set = set(req.tmdb_ids)
        for c in extras:
            if c["id"] not in st.seen_ids and c["id"] not in seed_id_set:
                st.seen_ids.add(c["id"])
                st.candidates.append(c)
