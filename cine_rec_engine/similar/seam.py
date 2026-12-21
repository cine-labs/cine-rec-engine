"""The names the stages must not bind.

Tests and benchmarks replace `_get_cache`, `_dispatch_seed_sync`,
`_balance_by_media_type`, `_apply_noise`, `_mmr_order` and
`_dedup_same_story` on the `find_similar` module, and expect the engine
to pick the replacement up. So no stage holds those functions: it asks
the shim for them here, at call time.
"""

from __future__ import annotations

import sys
from typing import List, Tuple

SHIM = __name__.rsplit(".", 1)[0].rsplit(".", 1)[0] + ".find_similar"


def _shim():
    return sys.modules[SHIM]


async def get_cache():
    """The engine's cache client, or None."""
    return await _shim()._get_cache()


async def dispatch_seed_sync(pool, seeds: List[Tuple[int, str]], mode: str) -> None:
    await _shim()._dispatch_seed_sync(pool, seeds, mode)


def balance_by_media_type(results: List[dict], movie_ratio: float, limit: int) -> List[dict]:
    return _shim()._balance_by_media_type(results, movie_ratio, limit)


def apply_noise(items: List[dict], randomness: float) -> List[dict]:
    return _shim()._apply_noise(items, randomness)


def mmr_order(results: list, lam: float, k: int) -> list:
    return _shim()._mmr_order(results, lam, k)


def dedup_same_story(items: List[dict]) -> List[dict]:
    return _shim()._dedup_same_story(items)
