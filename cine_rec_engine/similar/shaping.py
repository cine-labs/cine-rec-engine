"""Pure list shaping: the helpers that reshape or re-order what the
scorer produced, with no I/O and no service. They live apart from the
stages because the per-user pass and the reranker both use them, and
because they are the names tests and benchmarks replace on the shim."""

from __future__ import annotations

from typing import Dict, Optional


def build_seed_weights(
    seed_infos: list[dict],
    seed_weights: Optional[Dict[int, float]],
) -> list[float]:
    """Build influence weights (1/w) aligned with seed_infos.

    Uses the formula: Final_Score(c) = Σ(Score(c, sᵢ) · 1/wᵢ) / Σ(1/wᵢ)
    Weight 1 = full influence, weight 2 = half influence, weight N = 1/N influence.
    """
    weights = []
    for seed in seed_infos:
        w = 1.0
        if seed_weights is not None and seed["id"] in seed_weights:
            w = float(seed_weights[seed["id"]])
        weights.append(1.0 / w)  # Invert: higher weight = lower influence
    return weights
