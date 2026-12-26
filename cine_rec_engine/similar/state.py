"""What one find_similar call is given, and what it builds up.

`SimilarRequest` is the resolved input: validated and normalized. No
stage reads the raw arguments again. `SimilarState` is the mutable
working set the stages hand to each other.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Dict, List, NamedTuple, Optional, Set, Tuple

from loguru import logger

from ..layers.registry import LayerRegistry
from ..media_keys import (  # noqa: F401 — re-exported for the stages
    MEDIA_TYPES,
    MediaKey,
    guard_keys,
    media_key,
    result_key,
)

MAX_SEEDS = 20


class SimilarAnswer(NamedTuple):
    """What `find_similar_detailed` returns: the ranked list, and whether
    something that should have shaped it failed on the way — a recall
    channel, the overview cosine, a layer. Such a list is right as far as
    it goes, and a later request may get a better one."""

    results: List[dict]
    degraded: bool = False


def seed_guard(req: "SimilarRequest") -> Set[MediaKey]:
    """The titles a request's seeds keep out of its own results.

    A seed given with its media type — `(155, "tv")`, or a request-wide
    `media_type` — guards that one title: movie 155 can still be
    recommended for tv 155. A bare seed id says nothing about its medium,
    so it guards both. Built from the request alone, so the compute path
    and a cache hit guard the same titles."""
    return guard_keys(seed_guard_ids(req))


def seed_guard_ids(req: "SimilarRequest") -> set:
    """`seed_guard` in the form the per-user passes take: a seed with a
    known media type as its (id, media_type) key, a bare seed as its bare
    id (`media_keys.guard_keys` reads both)."""
    return {(sid, mt) if mt else sid for sid, mt in req.seeds}


@dataclass(frozen=True)
class SimilarRequest:
    """The resolved input of one call. A stage reads it, never rewrites
    it."""

    tmdb_ids: List[int]
    seed_media_types: Dict[int, str]      # only for (id, media_type) seeds;
    # one medium per id, so read `seeds` for which titles were asked for
    media_type: Optional[str]
    limit: Optional[int]
    randomness: float
    allow_cross_media: bool
    seed_weights: Optional[Dict[int, float]]
    seed_vectors: Optional[Dict[int, Dict[str, list]]]
    seed_info_override: Optional[dict]
    user_id: Optional[int]
    exclude: Optional[set]
    user_context: Optional[dict]
    extra_candidates: Optional[List[dict]]
    extra_factory: Optional[Callable[[], Awaitable[List[dict]]]]
    extra_limit: int
    # resolved from the arguments
    model_key: Optional[str]
    emb_column: Optional[str]
    score_weights: Optional[Dict[str, float]]
    session_filters: Optional[dict]
    explore_share: float
    sync_mode: str
    # The seeds as asked for, in order: (id, its media type — the
    # request's when the seed has none — or None when neither says). A
    # movie and a series that share an id are two seeds.
    seeds: Tuple[Tuple[int, Optional[str]], ...] = ()
    # The layer's embedding space `rec_model` selected ("<layer>.<key>"),
    # when it did. None for the engine's own space — and then nothing in
    # the pipeline looks at it.
    emb_space: Optional[Any] = None


@dataclass
class SimilarState:
    """The working set of one compute path. The cache-hit path never
    builds one."""

    req: SimilarRequest
    cache: object = None                  # this call's cache client; None = none
    prefetch: dict = field(default_factory=dict)
    movie_ratio: float = 1.0
    seed_infos: List[dict] = field(default_factory=list)
    # channel_rows[channel][seed] — that channel's rows for that seed,
    # or the Exception it failed with
    channel_rows: List[list] = field(default_factory=list)
    channel_names: Tuple[str, ...] = ()
    candidates: List[dict] = field(default_factory=list)
    # every (id, media_type) recall brought in, before any filter drops
    # it: the outside candidates must not bring one of them back
    seen_keys: Set[MediaKey] = field(default_factory=set)
    # the catalog's enrichment (queries.enrich_by_key)
    enriched: Dict[MediaKey, dict] = field(default_factory=dict)
    # {(seed_id, media_type): {(cand_id, media_type): cosine}}
    seed_sim_by_seed: Dict[MediaKey, Dict[MediaKey, float]] = field(default_factory=dict)
    results: List[dict] = field(default_factory=list)
    # {(cand_id, media_type): {(seed_id, media_type): score}}
    raw_per_seed: Dict[MediaKey, Dict[MediaKey, float]] = field(default_factory=dict)
    # Layers (docs/rfc-layers.md). The registry in force — empty unless a
    # layer is enabled — and what they computed for this pool.
    layers: LayerRegistry = field(default_factory=lambda: LayerRegistry.EMPTY)
    # The request's layer state (layers.runtime.LayerRun), created by the
    # first stage that calls a layer; None when none did.
    layer_run: Any = None
    # What the layers add to each pair's score, (seeds, candidates): the
    # extension features already multiplied by their weights and summed,
    # 0.0 where the genre gate said no. None when no layer computed any.
    ext_scores: Optional[list] = None
    # The layers' recall channels: their columns of the channel matrix
    # (they join `channel_names` / `channel_rows` after the core's), and —
    # once the pool is assembled — each channel's rows that entered it,
    # for the seats the prefilter reserves.
    layer_channel_names: Tuple[str, ...] = ()
    layer_channel_rows: List[list] = field(default_factory=list)
    layer_intake: Dict[str, List[dict]] = field(default_factory=dict)
    # A part of the engine's own failed, in a way that may pass
    # (`mark_degraded`). A layer's failures are on `layer_run`.
    failed: bool = False

    def mark_degraded(self, what: str) -> None:
        """This answer lacks something it should have: say so in the log,
        in the answer and in how long it is cached."""
        self.failed = True
        logger.warning(f"Recommendation: {what} — the answer is degraded")

    @property
    def degraded(self) -> bool:
        return self.failed or bool(getattr(self.layer_run, "degraded", False))
