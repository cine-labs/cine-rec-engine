"""Stage 7 — score every candidate against every seed and keep the
weighted average.

The pair loop is the engine's hot path: per-entity profiles are built
once, the request's weights are taken as a list once, and the loop body
is set operations and math. The scoring names resolve through the
service module at call time — they are rebindable, and the optional
compiled extension rebinds them."""

from __future__ import annotations

from typing import List

from ..layers.hooks import row_facts
from .shaping import build_seed_weights
from .state import SimilarState


def score_candidates(st: SimilarState) -> None:
    """Fill `st.results` and `st.raw_per_seed`.

    A candidate that scores 0 against every seed is dropped. So is one
    with no renderable title: it would surface as an empty, unclickable
    row in any UI (the title backfill covers known rows; this skips
    anything the sync writes title-less in the future).
    """
    # call-time import: the names are rebindable, and service imports the shim
    from .. import service as _svc

    req = st.req
    seed_infos = st.seed_infos
    weights = build_seed_weights(seed_infos, req.seed_weights)
    total_weight = sum(weights)

    # The extension vector (RFC §6): core + Σ w_ext·f_ext. It exists only
    # when a layer computed one, so without layers nothing here changes —
    # not the order of the float operations.
    ext_weights = st.layers.feature_space.ext_weights if st.ext_matrix is not None else ()
    ext = st.ext_matrix if ext_weights else None
    # What a layer wrote for a candidate reaches its row — except the keys
    # a FeatureProvider reads: those are scoring input, and a vector per
    # row has no business in a result list or in the cache.
    scoring_inputs = st.layers.provider_inputs

    enriched = st.enriched
    seed_sim_by_seed = st.seed_sim_by_seed
    raw_per_seed: dict[int, dict[int, float]] = {}
    results: List[dict] = []
    # Per-entity profiles built ONCE (not once per pair) + the request's
    # weights as a list — the pair loop below is pure set ops + math.
    seed_profiles = [_svc._entity_profile(seed, None) for seed in seed_infos]
    w_list = list(req.score_weights.values()) if req.score_weights \
        else _svc.HEURISTIC_ACTIVE_LIST
    for ci, cand in enumerate(st.candidates):
        cid = cand["id"]
        cand_data = enriched.get(cid, {})
        cand_genres = cand.get("genres", [])
        cp = _svc._entity_profile(cand, cand_data, genres_override=cand_genres)
        cand_genres_set = set(cand_genres) if cand_genres else None

        seed_score_map: dict[int, float] = {}
        weighted_scores: list[float] = []
        for si, ((seed, w), sp) in enumerate(zip(zip(seed_infos, weights), seed_profiles)):
            overview_sim = seed_sim_by_seed.get(seed["id"], {}).get(cid, 0.0)
            # `score`, not `s`: a seed is a dict — one name, one type
            # keeps checkers honest.
            score = _svc._score_pair_fast(
                sp, cp, cand, cand_data, cand_genres_set,
                overview_sim, w_list,
            )
            if ext is not None and gate_passes(seed, cand, cand_genres_set):
                # The genre gate is evaluated here, once, in Python: a
                # pair it rejects gets no extension.
                score += sum(w_ext * f_ext for w_ext, f_ext in zip(ext_weights, ext[si][ci]))
            if score > 0:
                seed_score_map[seed["id"]] = score
                weighted_scores.append(score * w)

        if not weighted_scores:
            continue

        if not ((cand.get("title_en") or "").strip() or (cand.get("title") or "").strip()):
            continue

        raw_per_seed[cid] = seed_score_map
        avg_score = sum(weighted_scores) / total_weight if total_weight > 0 else 0

        row = {
                "tmdb_id": cid,
                "score": avg_score,
                "title": cand.get("title", ""),
                "title_en": cand.get("title_en"),
                "media_type": cand.get("media_type", "movie"),
                "rating": cand.get("vote_average") or 0,
                "genres": cand_genres,
                "poster_path": cand.get("poster_path"),
                # Story identity for same-collection/sequel dedup and
                # the collapse-to-series-start step (the candidate SQL
                # carries both; they were missing here until now, which
                # silently disabled the collection branch of
                # _story_key — sequels of one saga sat in separate slots).
                "collection_id": cand.get("collection_id"),
                "release_year": cand.get("release_year"),
                # For intra-list diversity metrics (evaluation-side);
                # person_ids of this title's Director/Creator rows.
                "director_ids": enriched.get(cid, {}).get("director_ids", []),
        }
        facts = row_facts(cand.get("ext"), scoring_inputs)
        if facts:
            row["ext"] = facts
        results.append(row)
    st.results = results
    st.raw_per_seed = raw_per_seed


def gate_passes(seed: dict, cand: dict, cand_genres) -> bool:
    """Whether the scorer's genre gate lets this pair through.

    Classic-recall candidates must share a genre with the seed; a row
    with a `via` tag is exempt — its proximity signal is the
    qualification. The same condition `_score_candidate_vs_seed` returns
    0.0 on, kept apart so an extension can tell "failed the gate" from
    "scored 0". Unused by the core.
    """
    base_genres = seed.get("genres", [])
    return not (
        base_genres
        and cand_genres
        and not cand.get("via")
        and not (set(base_genres) & set(cand_genres))
    )
