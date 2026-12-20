"""What one find_similar call is given, and what it builds up.

`SimilarRequest` is the resolved input: validated and normalized. No
stage reads the raw arguments again. `SimilarState` is the mutable
working set the stages hand to each other.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

from ..layers.registry import LayerRegistry

MAX_SEEDS = 20


@dataclass(frozen=True)
class SimilarRequest:
    """The resolved input of one call. A stage reads it, never rewrites
    it."""

    tmdb_ids: List[int]
    seed_media_types: Dict[int, str]      # only for (id, media_type) seeds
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
    # every id recall brought in, before any filter drops it: the
    # outside candidates must not bring one of them back
    seen_ids: set = field(default_factory=set)
    enriched: Dict[int, dict] = field(default_factory=dict)
    seed_sim_by_seed: Dict[int, Dict[int, float]] = field(default_factory=dict)
    results: List[dict] = field(default_factory=list)
    raw_per_seed: Dict[int, Dict[int, float]] = field(default_factory=dict)
    # Layers (docs/rfc-layers.md). The registry in force — empty unless a
    # layer is enabled — and what they computed for this pool:
    # ext_matrix[seed][candidate][feature], finite and in range, or None
    # when no layer feature was computed.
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
