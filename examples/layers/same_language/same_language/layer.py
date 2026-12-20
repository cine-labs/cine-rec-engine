"""same_language — a layer for cine-rec-engine, and the smallest one that
changes a score: one feature, read from the titles themselves. Nothing to
store and nothing to build, so it needs no migration: enable it by name.
"""

from __future__ import annotations

from typing import Sequence

from cine_rec_engine.layers import FeatureSpec, LayerBase


class SameOriginalLanguage:
    """A FeatureProvider: one number per pair.

    `compute_batch` gets the whole matrix at once — every seed, every
    candidate — and returns, per seed, per candidate, one number per
    spec. Here one: 1.0 when both titles were made in the same language,
    else 0.0. What a provider may read is on the `Entity`: `key`, `info`
    (the engine's own fields of the title) and `ext` (what Enrichers
    wrote — there are none here).
    """

    specs = (FeatureSpec("same_language", "made in the same language", 0.0),)
    requires = frozenset()       # the `ext` keys it reads: none
    needs_core_vector = False    # True to be handed the engine's 28 values per pair too
    offload = False              # True to run in a worker thread, under the budget

    def compute_batch(self, seeds: Sequence, cands: Sequence, pair=None):
        return [[[self._same(seed, cand)] for cand in cands] for seed in seeds]

    @staticmethod
    def _same(seed, cand) -> float:
        language = seed.info.get("original_language")
        return 1.0 if language and language == cand.info.get("original_language") else 0.0


class LAYER(LayerBase):
    """The layer as the engine loads it. `name` is lower-case letters and
    underscores; `version` enters the cache key — raise it when what the
    feature means, or what it was computed from, changes."""

    name = "same_language"
    version = "0.1.0"

    def features(self):
        """What the layer adds to a score: weight × value, on top of the
        engine's own. The weight starts at 0, so the layer changes no
        order until it is given one — in the layers config file, or
        fitted with the public tuner on your own judgments."""
        return (SameOriginalLanguage(),)
