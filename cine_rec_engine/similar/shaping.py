"""Pure list shaping: the helpers that reshape or re-order what the
scorer produced, with no I/O and no service. They live apart from the
stages because the per-user pass and the reranker both use them, and
because they are the names tests and benchmarks replace — the
`find_similar` module re-exports them under their old names, and the
stages reach them through `seam`."""

from __future__ import annotations

import random
from typing import Dict, List, Optional

from ..scoring import canonical_genres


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


def balance_by_media_type(
    results: List[dict],
    movie_ratio: float,
    limit: int,
) -> List[dict]:
    """Split results into movies/series by ratio, then interleave by score.

    Args:
        results: Already sorted by score (descending).
        movie_ratio: 0.0 (all series) to 1.0 (all movies).
        limit: Max total results to return.

    Returns:
        Balanced list, sorted by score, with exactly `limit` items.
    """
    if not results:
        return []

    # Pure single type — no balancing needed, just filter to that type
    if movie_ratio in (0.0, 1.0):
        target_type = "movie" if movie_ratio == 1.0 else "tv"
        return [r for r in results if r["media_type"] == target_type][:limit]

    MIN_FRACTION = 0.1  # At least 10% for the minority type

    movie_slots = round(limit * movie_ratio)
    tv_slots = limit - movie_slots

    # Enforce minimum fraction for the minority type
    if movie_slots > 0 and tv_slots < limit * MIN_FRACTION:
        tv_slots = max(1, round(limit * MIN_FRACTION))
        movie_slots = limit - tv_slots
    elif tv_slots > 0 and movie_slots < limit * MIN_FRACTION:
        movie_slots = max(1, round(limit * MIN_FRACTION))
        tv_slots = limit - movie_slots

    movies = [r for r in results if r["media_type"] == "movie"]
    series = [r for r in results if r["media_type"] == "tv"]

    # Take top X from each type (already sorted by score)
    selected = movies[:movie_slots] + series[:tv_slots]

    # Re-sort by score so movies and series are interleaved
    selected.sort(key=lambda x: x["score"], reverse=True)

    return selected


def apply_noise(items: List[dict], randomness: float) -> List[dict]:
    """Apply controlled noise to sorted results (like LLM temperature).

    Uses the score as confidence: high-score items resist shuffling,
    low-score items are more likely to swap positions. The top-3 are
    pinned — variety must never bury the engine's best answers (users
    judge a list by their head; 2026-08-23 feedback).

    Args:
        items: Already sorted by score (descending)
        randomness: 0.0 (no noise) to 1.0+ (heavy shuffle)

    Returns:
        Re-sorted list with noise applied.
    """
    if not items or randomness <= 0:
        return items

    head, tail = items[:3], items[3:]
    if not tail:
        return head

    scores = [item["score"] for item in tail]
    max_score = max(scores) if scores else 1.0
    score_range = max_score - min(scores) if len(scores) > 1 else 1.0

    for item in tail:
        noise = random.uniform(-1, 1) * randomness * score_range
        item["score"] += noise

    tail.sort(key=lambda x: x["score"], reverse=True)
    return head + tail


def story_key(item: dict) -> str:
    coll = item.get("collection_id")
    if coll:
        return f"coll:{coll}"
    t = (item.get("title_en") or item.get("title") or "").strip().lower()
    return "t:" + "".join(ch for ch in t if ch.isalnum())


def dedup_same_story(items: List[dict]) -> List[dict]:
    """One slot per story.

    Sequel sagas (same collection_id) keep their EARLIEST member — the
    series start — rather than the top-scored sequel, so a list that
    surfaced "John Wick 3" collapses toward the first John Wick.
    Same-title remakes keep the top-scored version (no meaningful
    "first" there). Falls back to top-scored when years are unknown.
    """
    best: dict[str, dict] = {}
    for it in sorted(items, key=lambda x: x["score"], reverse=True):
        key = story_key(it)
        cur = best.get(key)
        if cur is None:
            best[key] = it
            continue
        if key.startswith("coll:"):
            ya, yb = it.get("release_year"), cur.get("release_year")
            if ya and yb and ya < yb:
                best[key] = it
    return sorted(best.values(), key=lambda x: x["score"], reverse=True)


def pair_similarity(a: dict, b: dict) -> float:
    """Graded diversity similarity between two result rows (in-memory only).

    1.0 same collection (sequel pile-up is the strongest redundancy),
    0.85 shared director person_id (a genuine second masterpiece can
    still surface when its relevance is exceptional), genre Jaccard
    capped at 0.5 (genre overlap must not erase good picks).
    """

    ca, cb = a.get("collection_id"), b.get("collection_id")
    if ca and cb and ca == cb:
        return 1.0
    da = set(a.get("director_ids") or [])
    if da & set(b.get("director_ids") or []):
        return 0.85
    ga, gb = canonical_genres(a.get("genres") or []), canonical_genres(b.get("genres") or [])
    if not ga or not gb:
        return 0.0
    return min(len(ga & gb) / len(ga | gb), 1.0) * 0.5


def mmr_pair_key(item: dict) -> tuple:
    """Per-item precomputed inputs of pair_similarity (identical logic)."""
    return (
        item.get("collection_id"),
        frozenset(item.get("director_ids") or []),
        frozenset(canonical_genres(item.get("genres") or [])),
    )


def pair_similarity_fast(ka: tuple, kb: tuple) -> float:
    """pair_similarity over precomputed keys — same values."""
    ca, da, ga = ka
    cb, db, gb = kb
    if ca and cb and ca == cb:
        return 1.0
    if da & db:
        return 0.85
    if not ga or not gb:
        return 0.0
    return min(len(ga & gb) / len(ga | gb), 1.0) * 0.5


def mmr_order(results: list, lam: float, k: int) -> list:
    """Greedy MMR: build the final order by repeatedly picking
    argmax λ·rel_norm − (1−λ)·max_sim(c, selected); the remainder keeps
    relevance order after the selected prefix.

    Incremental: each pool item keeps its running MAX similarity against
    the selected set — adding a selection updates only the new pairs.
    n·k similarity computations instead of k²·n/2, same pick order
    (max is associative; the argmax comparison is untouched).
    """
    lo = min(r["score"] for r in results)
    hi = max(r["score"] for r in results)
    spread = (hi - lo) or 1.0
    keys = {id(r): mmr_pair_key(r) for r in results}
    pool = list(results)
    pen = {id(r): 0.0 for r in results}  # running max sim vs selected
    selected: list = []
    while pool and len(selected) < k:
        best, best_val = None, -1e9
        for c in pool:
            val = lam * ((c["score"] - lo) / spread) - (1 - lam) * pen[id(c)]
            if val > best_val:
                best, best_val = c, val
        selected.append(best)
        pool.remove(best)
        bk = keys[id(best)]
        for c in pool:
            sim = pair_similarity_fast(bk, keys[id(c)])
            if sim > pen[id(c)]:
                pen[id(c)] = sim
    return selected + pool
