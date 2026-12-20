"""find_similar — the seam.

The flow lives in `cine_rec_engine.similar`: `pipeline.find_similar` is
the entry point, one stage per module. This module stays for three
reasons.

- `service.py`, `user_context.py`, the benchmarks and the tests import
  from here: the function and the helpers keep their old names.
- Tests and benchmarks replace `_get_cache`, `_dispatch_seed_sync`,
  `_balance_by_media_type`, `_apply_noise`, `_mmr_order` and
  `_dedup_same_story` ON THIS MODULE. The stages never bind those names;
  they reach them through `similar.seam`, at call time.
- `_dispatch_seed_sync` reads `ensure_seeds_synced` and
  `start_background_sync` from here, where the tests replace them.
"""

from __future__ import annotations

from typing import List, Tuple

from loguru import logger

from .scoring import _modality as _modality
from .similar.pipeline import find_similar as find_similar
from .similar.cache_io import (  # noqa: F401 — the old name, importable from here
    reweight_from_raw as _reweight_from_raw,
)
from .similar.shaping import (  # noqa: F401 — the old names, importable from here
    apply_noise as _apply_noise,
    balance_by_media_type as _balance_by_media_type,
    build_seed_weights as _build_seed_weights,
    dedup_same_story as _dedup_same_story,
    mmr_order as _mmr_order,
    mmr_pair_key as _mmr_pair_key,
    pair_similarity as _pair_similarity,
    pair_similarity_fast as _pair_similarity_fast,
    story_key as _story_key,
)
from .tmdb_recs import ensure_seeds_synced, start_background_sync


async def _dispatch_seed_sync(pool, seeds: List[Tuple[int, str]], mode: str) -> None:
    """Step 1.5: route the on-demand TMDB sync per sync mode.

    "blocking" (default) awaits the rate-bounded inline sync so the
    behavioral channel is part of THIS answer — a failure degrades to
    a debug log, the historical contract. "background" spawns the
    fire-and-forget warm-up: this answer runs without the behavioral
    channel (it degrades to empty, exactly like a seed with no TMDB
    key) and the next press finds the seed warm.
    """
    if mode == "background":
        start_background_sync(pool, seeds)
        return
    try:
        await ensure_seeds_synced(pool, seeds)
    except Exception as e:
        logger.debug(f"Recommendation: on-demand TMDB sync failed: {e}")


async def _get_cache():
    """Get the global AsyncCacheClient (lazy init, same as PostgresTMDBService pattern).

    Returns None if Redis is unavailable.
    """
    try:
        from .cache import get_cache

        return await get_cache()
    except Exception:
        return None
