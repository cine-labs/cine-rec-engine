"""Stage 1 — resolve the arguments into a `SimilarRequest`, and build
the cache key from it.

Resolution validates in a fixed order (filters, explore budget, sync
mode) and raises `ValueError` on bad input before anything is read from
the database or the service: a filter that silently did nothing is
worse than a loud error.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple, Union

from loguru import logger

from ..config import EMBEDDING_COLUMN, EXPLORE_SHARE, SYNC_MODE
from ..model_spaces import REC_MODELS, normalize_model
from ..queries import filters_fingerprint, normalize_filters
from .state import MAX_SEEDS, SimilarRequest


def resolve_request(
    tmdb_id: Union[int, List[int], List[Tuple[int, str]]],
    *,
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
    layers: Optional[Any] = None,
) -> SimilarRequest:
    """Normalize the input, resolve the per-request model, and validate.

    Same argument contract as `pipeline.find_similar`; `layers` is the
    service's layer registry, which an embedding space of a layer is
    selected from.
    """
    # call-time import: service imports this package's shim
    from .. import service as _svc

    # Per-user model override (/set_model): resolve the spec once and
    # thread it through retrieval + scoring. Unknown keys degrade to
    # the process default — same as no override at all.
    model_key = normalize_model(rec_model)
    model_spec = REC_MODELS.get(model_key) if model_key else None
    emb_column = model_spec["column"] if model_spec else None
    score_weights = None
    if model_spec and model_spec["cosine_weight"] is not None:
        score_weights = dict(_svc.ACTIVE_WEIGHTS)
        score_weights["cosine_sim"] = float(model_spec["cosine_weight"])
        logger.debug(
            f"Recommendation: per-user model={model_key} column={emb_column} "
            f"cosine_w={model_spec['cosine_weight']}"
        )

    # An embedding space of a layer, by its full name "<layer>.<key>". It
    # lives in the layer registry, not in REC_MODELS (RFC §4), so only
    # this path takes it. A weight of None leaves the cosine unscored.
    emb_space = None
    if model_spec is None and layers is not None:
        emb_space = layers.space_for(rec_model)
        if emb_space is not None:
            model_key = emb_space.name
            emb_column = emb_space.column
            score_weights = dict(_svc.ACTIVE_WEIGHTS)
            score_weights["cosine_sim"] = float(emb_space.space.cosine_weight or 0.0)
            logger.debug(
                f"Recommendation: layer space={model_key} column={emb_column} "
                f"cosine_w={emb_space.space.cosine_weight}")

    session_filters = normalize_filters(filters)
    # Exploration budget (RFC §2) — post-cache and per-user, so it is
    # deliberately NOT part of the cache key.
    explore_share = EXPLORE_SHARE if explore is None else float(explore)
    if not 0.0 <= explore_share <= 0.5:
        raise ValueError(f"explore must be in [0.0, 0.5], got {explore}")
    # On-demand TMDB sync mode — same resolution pattern as explore:
    # per-request override on top of the process default.
    resolved_sync_mode = SYNC_MODE if sync_mode is None else sync_mode
    if resolved_sync_mode not in ("blocking", "background"):
        raise ValueError(
            f"sync_mode must be 'blocking' or 'background', got {sync_mode!r}")

    # Normalize input and extract per-seed media_types
    seed_media_types: Dict[int, str] = {}
    if isinstance(tmdb_id, int):
        tmdb_ids = [tmdb_id]
    elif tmdb_id and isinstance(tmdb_id[0], tuple):
        # List[Tuple[int, str]] — per-seed media_type
        tmdb_ids = []
        for sid, smt in tmdb_id:
            tmdb_ids.append(sid)
            seed_media_types[sid] = smt
    else:
        tmdb_ids = list(tmdb_id)  # type: ignore[arg-type]

    # Cap seed count to avoid excessive candidate generation
    if len(tmdb_ids) > MAX_SEEDS:
        logger.debug(f"Recommendation: capping {len(tmdb_ids)} seeds to {MAX_SEEDS}")
        tmdb_ids = tmdb_ids[:MAX_SEEDS]
        if seed_media_types:
            seed_media_types = {
                sid: mt for sid, mt in seed_media_types.items() if sid in set(tmdb_ids)
            }

    return SimilarRequest(
        tmdb_ids=tmdb_ids,
        seed_media_types=seed_media_types,
        media_type=media_type,
        limit=limit,
        randomness=randomness,
        allow_cross_media=allow_cross_media,
        seed_weights=seed_weights,
        seed_vectors=seed_vectors,
        seed_info_override=seed_info_override,
        user_id=user_id,
        exclude=exclude,
        user_context=user_context,
        extra_candidates=extra_candidates,
        extra_factory=extra_factory,
        extra_limit=extra_limit,
        model_key=model_key,
        emb_column=emb_column,
        score_weights=score_weights,
        session_filters=session_filters,
        explore_share=explore_share,
        sync_mode=resolved_sync_mode,
        emb_space=emb_space,
    )


def build_cache_key(svc, req: SimilarRequest) -> str:
    """Every parameter that changes the result MUST be in the key —
    limit/randomness/seed_weights/embedding column/extra candidates were
    missing once, so a hit could serve stale/wrong lists."""
    # Build media_type fingerprint for cache key
    if req.seed_media_types:
        mt_fingerprint = ",".join(
            f"{sid}={req.seed_media_types[sid]}" for sid in sorted(req.seed_media_types)
        )
    elif req.media_type:
        mt_fingerprint = req.media_type
    else:
        mt_fingerprint = "any"
    # the lazy factory's key records the limit it recalls with, not the
    # fetched row count, so the key stays stable across requests
    if req.extra_candidates:
        extra_tag: object = len(req.extra_candidates)
    elif req.extra_factory:
        extra_tag = f"f{req.extra_limit}"
    else:
        extra_tag = 0

    return (
        f"{svc.CACHE_PREFIX}{','.join(str(i) for i in sorted(map(str, req.tmdb_ids)))}"
        f":cm={int(req.allow_cross_media)}:mt={mt_fingerprint}"
        f":m={req.model_key or 'def'}"
        f":li={req.limit if req.limit is not None else -1}"
        f":rnd={round(req.randomness, 4)}"
        f":sw={sorted((k, round(v, 4)) for k, v in (req.seed_weights or {}).items())}"
        f":emb={EMBEDDING_COLUMN}"
        f":xc={extra_tag}"
        f":fl={filters_fingerprint(req.session_filters)}"
        f":cs={_caller_seed_fingerprint(req.seed_info_override, req.seed_vectors)}"
        f":v=4"  # cache format version — bump on any result-shape change
    )


def _caller_seed_fingerprint(
    seed_info_override: Optional[dict],
    seed_vectors: Optional[Dict[int, Dict[str, list]]],
) -> str:
    """Cache-key component for a seed the caller supplies instead of the
    catalog.

    /by-text passes the query as a virtual seed (id 0) and, with an
    encoder, its embedding. The id is the same for every query, so keyed
    on the ids alone each text query after the first was answered from
    that one's entry for the rest of the TTL.
    """
    if not seed_info_override and not seed_vectors:
        return "none"
    payload = json.dumps([seed_info_override, seed_vectors], sort_keys=True,
                         default=str, separators=(",", ":"))
    return hashlib.blake2b(payload.encode("utf-8"), digest_size=8).hexdigest()
