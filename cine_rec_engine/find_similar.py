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
from .similar.pipeline import find_similar_detailed as find_similar_detailed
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

# Names this module imported for its own use up to 1.3.1, so
# `from cine_rec_engine.find_similar import MMR_LAMBDA` worked: they stay
# importable from here (tests/test_compat_v1_3_1.py). They are the same
# objects as in their own modules; replacing one HERE changes nothing in
# the pipeline, whose stages import them where they live.
from .config import (
    AUTEUR_DECAY_FACTORS as AUTEUR_DECAY_FACTORS,
    EMBEDDING_COLUMN as EMBEDDING_COLUMN,
    EXPLORE_SHARE as EXPLORE_SHARE,
    GENRE_MISMATCH_AUTEUR_FACTOR as GENRE_MISMATCH_AUTEUR_FACTOR,
    KNN_CANDIDATES_PER_SEED as KNN_CANDIDATES_PER_SEED,
    MMR_ENABLED as MMR_ENABLED,
    MMR_LAMBDA as MMR_LAMBDA,
    SYNC_MODE as SYNC_MODE,
)
from .model_spaces import REC_MODELS as REC_MODELS, normalize_model as normalize_model
from .queries import (
    apply_recall_filters as apply_recall_filters,
    enrich_candidates_batch as enrich_candidates_batch,
    filters_fingerprint as filters_fingerprint,
    generate_candidates as generate_candidates,
    generate_director_candidates as generate_director_candidates,
    generate_director_candidates_batch as generate_director_candidates_batch,
    generate_knn_candidates as generate_knn_candidates,
    generate_tmdb_rec_candidates as generate_tmdb_rec_candidates,
    generate_tmdb_rec_candidates_batch as generate_tmdb_rec_candidates_batch,
    get_movie_info_batch as get_movie_info_batch,
    normalize_filters as normalize_filters,
)
from .scoring import (
    canonical_genres as canonical_genres,
    optimize_candidate_selection as optimize_candidate_selection,
    semantic_overview_similarity_batch as semantic_overview_similarity_batch,
)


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
