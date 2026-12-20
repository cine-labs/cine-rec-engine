"""The layer API: what a layer is and what it may add.

A layer is one object that returns any combination of five component
kinds — features, recall channels, Enrichers, Rerankers and embedding
spaces — plus the migrations and the build jobs behind them. The
interfaces are `typing.Protocol`s, so a layer does not inherit from an
engine class. `LayerBase` implements every hook as empty: a layer with
one feature writes only `features()`.

The engine reads attributes, never types. A layer package imports these
definitions (`from cine_rec_engine.layers.api import FeatureSpec`) or
brings dataclasses with the same fields. `API_VERSION` is the version of
this contract: a layer declares the one it was written against in
`Layer.api_version`, and a layer that speaks a version the engine does
not know does not load.

Provisional (docs/stability.md): a breaking change raises
`API_VERSION`; names and fields do not change within a version.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import (
    TYPE_CHECKING,
    Any,
    Awaitable,
    Callable,
    FrozenSet,
    List,
    Literal,
    Mapping,
    Optional,
    Protocol,
    Sequence,
    Tuple,
    Union,
    runtime_checkable,
)

if TYPE_CHECKING:  # pragma: no cover — typing only, keeps the package import cycle-free
    from ..similar.state import SimilarRequest

__all__ = [
    "API_VERSION",
    "Array",
    "COMPONENT_NAME",
    "CORE_RERANK_PARTS",
    "EmbeddingSpace",
    "Enricher",
    "Entity",
    "FeatureProvider",
    "FeatureSpec",
    "Job",
    "LAYER_NAME",
    "Layer",
    "LayerBase",
    "LayerContext",
    "LayerError",
    "LayerPool",
    "MediaKey",
    "Migration",
    "PairInputs",
    "PairwiseFeature",
    "RecallChannel",
    "Recalled",
    "Reranker",
]

#: The version of this contract. A layer declares the one it was written
#: against in `Layer.api_version`; a breaking change raises this number.
API_VERSION = 1

#: (tmdb_id, media_type) — always both: TMDB ids collide across media.
MediaKey = Tuple[int, str]

#: A (seeds × candidates × specs) tensor of feature values: a nested list
#: or an ndarray. numpy stays a dependency of the layer that wants it.
Array = Any

#: A layer name: lower-case letters and underscores, no digits. Its tables
#: become `{t_<layer>__<table>}` placeholders and that grammar admits
#: nothing else. Component names may contain digits.
LAYER_NAME = re.compile(r"[a-z][a-z_]*")
COMPONENT_NAME = re.compile(r"[a-z][a-z0-9_]*")

#: The engine's own rerank steps, stage 8, in the order they run — what a
#: Reranker's `replaces` names and where its `order` places it among them.
CORE_RERANK_PARTS: Tuple[str, ...] = (
    "core.dedup",            # 100: one row per story
    "core.auteur_decay",     # 200: a seed director's later titles decay
    "core.genre_auteur",     # 300: ... more so with no genre in common
    "core.mmr",              # 400: the diverse cut to the limit
)


class LayerError(Exception):
    """Startup refuses to continue: an explicitly enabled layer could not
    load, or the layer config file is wrong. Raised from
    `RecommendationService.initialize` and `cine-rec layers check` —
    never from a request, where a failing layer only switches itself
    off."""


@dataclass(frozen=True)
class LayerContext:
    """What a hook receives: one per request, read-only.

    pool: the database as a layer sees it on the request path. The read
        methods of an asyncpg pool (`fetch`, `fetchrow`, `fetchval`), each
        query run inside a read-only transaction with a statement timeout
        — a layer cannot write during a request, not even by mistake. A
        build job gets the real pool instead.
    request: the resolved request — seeds, filters, model key. A layer
        with `reads_user_data=False` gets a copy that carries no
        `user_id`, `exclude` or `user_context`.
    config: the layer's own `config` object from the config file.
    cache: the engine's cache client, or None when there is none.
    deadline: `time.monotonic()` by which the hook must finish.
    table: logical table name -> physical name.
    fetch: a read-only, statement-timeout-bounded query runner.
    """

    pool: "LayerPool"
    request: "SimilarRequest"
    config: Mapping[str, Any]
    cache: Optional[Any]
    deadline: float
    table: Callable[[str], str]
    fetch: Callable[..., Awaitable[list]]


class LayerPool(Protocol):
    """The slice of an asyncpg pool a layer may use on the request path."""

    async def fetch(self, query: str, *args: Any, timeout: Optional[float] = None) -> list: ...

    async def fetchrow(
        self, query: str, *args: Any, timeout: Optional[float] = None
    ) -> Optional[Any]: ...

    async def fetchval(
        self, query: str, *args: Any, timeout: Optional[float] = None
    ) -> Any: ...


@dataclass(frozen=True)
class Entity:
    """One side of a pair (a seed or a candidate)."""

    key: MediaKey
    info: Mapping[str, Any] = field(default_factory=dict)  # the core's fields, read-only
    # ext[layer]: what the layer's Enrichers wrote
    ext: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    via: Optional[str] = None  # the channel that recalled the candidate


@dataclass(frozen=True)
class FeatureSpec:
    """One feature a FeatureProvider computes.

    name: local, e.g. "director_style"; the full name is "<layer>.<name>"
        and is what the weights file and the why use.
    label: for the why, e.g. "similar directing style".
    default_weight: the weight when neither the config file nor a
        learned weights file says otherwise.
    boring: hidden from the why, like the core's near-constant features.
    lo, hi: the declared range. Out-of-range values are clipped and NaN
        becomes 0 before anything is scored.
    """

    name: str
    label: str
    default_weight: float
    boring: bool = False
    lo: float = -1.0
    hi: float = 1.0


class FeatureProvider(Protocol):
    """Per-pair features for the whole (seeds × candidates) matrix.

    The interface is per matrix, not per pair, because this is the hot
    part: 20 seeds × up to 300 candidates. `requires` names the ext keys
    the provider reads, by full name ("person_dna.director_vec"); every
    one needs an Enricher that provides it. A pair the core's genre gate
    rejects gets no extension features at all.
    """

    specs: Sequence[FeatureSpec]
    requires: FrozenSet[str]
    needs_core_vector: bool  # the engine also passes the 28 core values (expensive)
    offload: bool  # run compute_batch in a worker thread, under the budget

    def compute_batch(
        self, seeds: Sequence[Entity], cands: Sequence[Entity],
        pair: Optional["PairInputs"] = None,
    ) -> Array:
        """Shape (len(seeds), len(cands), len(specs))."""
        ...


@dataclass(frozen=True)
class PairInputs:
    """What the engine already knows about every pair, handed to
    `compute_batch` so a layer does not compute it twice.

    overview_sim: the semantic similarity of each pair, (seeds, candidates)
        — what the core's cosine feature reads.
    core_vectors: the 28 core values of each pair, (seeds, candidates,
        28) — only when the provider sets `needs_core_vector`: it costs
        one `feature_vector` call per pair.
    """

    overview_sim: Sequence[Sequence[float]]
    core_vectors: Optional[Sequence[Sequence[Sequence[float]]]] = None


class PairwiseFeature:
    """A FeatureProvider for features that are easiest to write per pair:
    give `compute(seed, cand) -> one value per spec` and the matrix comes
    out of it. For a small layer; a heavy one writes `compute_batch`
    itself, once for the whole matrix."""

    def __init__(self, compute: Callable[[Entity, Entity], Sequence[float]],
                 specs: Sequence[FeatureSpec], requires: Sequence[str] = (),
                 needs_core_vector: bool = False, offload: bool = False) -> None:
        self._compute = compute
        self.specs = tuple(specs)
        self.requires = frozenset(requires)
        self.needs_core_vector = needs_core_vector
        self.offload = offload

    def compute_batch(self, seeds: Sequence[Entity], cands: Sequence[Entity],
                      pair: Optional[PairInputs] = None) -> Array:
        return [[list(self._compute(seed, cand)) for cand in cands] for seed in seeds]


@dataclass(frozen=True)
class Recalled:
    """One candidate a channel found for one seed."""

    key: MediaKey
    score: Optional[float] = None  # kept in ext[layer]["recall_score"]


class RecallChannel(Protocol):
    """A source of candidates.

    `recall` returns one list per seed, in the order of `seeds` — keys
    only: the engine completes the rows (title, genres, votes, …) with
    one query. A channel that returns nothing for a seed returns an
    empty list for it.

    name: local; the full name is "<layer>.<name>".
    gate_exempt: the candidates bypass the core's genre gate. Their `via`
        is then "ext:<layer>.<name>", a prefix that cannot collide with
        the core's "tmdb", "director" and "writer".
    order: position in the merge. The core channels are 0–3; a layer
        channel starts at 100, so the core's order never changes.
    max_per_seed: the per-seed cap the engine enforces on what comes back.
    """

    name: str
    gate_exempt: bool
    order: int
    max_per_seed: int

    async def recall(
        self, ctx: LayerContext, seeds: Sequence[Entity]
    ) -> Sequence[Sequence[Recalled]]: ...


class Enricher(Protocol):
    """Extra data for seeds or candidates, one call for all the keys.

    `enrich` returns, per key it has data for, the mapping the engine
    stores under `ext["<layer>"]`. One call per request: a seed Enricher
    runs when the seeds load, a candidate Enricher over the final pool —
    after the outside candidates are merged, so a late candidate still
    gets its data.

    name: local; the full name is "<layer>.<name>".
    scope: "seed", "candidate" or "both".
    provides: the keys it writes, local names.
    """

    name: str
    scope: Literal["seed", "candidate", "both"]
    provides: FrozenSet[str]

    async def enrich(
        self, ctx: LayerContext, keys: Sequence[MediaKey]
    ) -> Mapping[MediaKey, Mapping[str, Any]]: ...


class Reranker(Protocol):
    """A pass over the result rows.

    May change scores, reorder and drop rows. May not add a row that was
    not in the list: it has no core score. It is handed copies of the
    rows and the list it returns replaces them; editing the rows in
    place and returning them, or returning None, counts the same. A row
    that was not handed, a row twice over, or a score that is not a
    finite number is a failure of shape: the list stays as it was.

    name: local; the full name is "<layer>.<name>".
    stage: "pre_cache" runs in stage 8, among the engine's own steps,
        and its result is stored in the shared cache — so it must be
        deterministic and must not depend on the user. "post_cache"
        runs in stage 9, before the limit is applied, on every request
        a cache hit answers too; its result is never stored.
    order: when a "pre_cache" reranker runs. The engine's steps are
        `CORE_RERANK_PARTS`, at 100, 200, 300 and 400.
    replaces: an engine step this reranker stands in for, one of
        `CORE_RERANK_PARTS`. It then runs in that step's place, whatever
        its own `order`. "pre_cache" only; the engine refuses two
        layers that replace the same step.
    """

    name: str
    stage: Literal["pre_cache", "post_cache"]
    order: int
    replaces: Optional[str]

    def rerank(self, ctx: LayerContext, rows: List[dict]) -> List[dict]: ...


@dataclass(frozen=True)
class EmbeddingSpace:
    """A vector column on the catalog: the generalization of `REC_MODELS`.

    Deliberately not registered in `REC_MODELS`: those keys are
    selectable through `/set_model` and `vector_space=`, and the
    user-vector path resolves them to columns on the catalog tables. A
    layer space has its own registry and its own SQL.

    key: registered as "<layer>.<key>".
    table: a logical name; the layer's own table is allowed.
    key_columns: the (id, media_type) pair of the table.
    cosine_weight: the weight of the space's cosine feature; None leaves
        it unscored.
    dim: checked against the column at setup when given.
    """

    key: str
    column: str
    table: str = "tmdb_media"
    key_columns: Tuple[str, str] = ("id", "media_type")
    cosine_weight: Optional[float] = 10.0
    dim: Optional[int] = None


@dataclass(frozen=True)
class Migration:
    """One schema step of a layer. `id` sorts lexicographically
    ("0001_init"); `sql` is a statement or an async function taking the
    connection. Each runs in one transaction, tracked by the engine, and
    a changed checksum on one that already ran stops startup."""

    id: str
    sql: Union[str, Callable[[Any], Awaitable[None]]]


@dataclass(frozen=True)
class Job:
    """One build step, run off the request path by `cine-rec layers build`.

    `run(pool, since, config)` gets the real pool — a job is the only
    place a layer writes — the time of the previous successful run (None
    on a full build) and the layer's `config` object. `depends_on` names
    jobs of the same layer that run first."""

    name: str
    run: Callable[..., Awaitable[Any]]
    depends_on: Tuple[str, ...] = ()


@runtime_checkable
class Layer(Protocol):
    """One extension: its identity, and the hooks that return its parts.

    name: unique; see LAYER_NAME.
    version: semver — enters the cache key and a learned weights file.
    api_version: the layer API the layer was written against.
    reads_user_data: default False — the layer's context then carries no
        user_id, and a layer never sees users without declaring that it
        will.

    Two hooks are optional and deliberately not part of this protocol,
    so that a layer written without them stays a `Layer`.

    `tables()` returns the local names of the layer's own tables. Each
    is registered as "<layer>__<table>", lives in "ext_<layer>" unless
    the schema map remaps it, and is reachable in SQL as
    `{t_<layer>__<table>}`.

    `describe(seed, cand, feature)` returns a line for the why in place
    of one of the layer's feature labels — "same directing themes:
    revenge, heist" — or None to keep the label. `seed` and `cand` are
    the `Entity` objects a FeatureProvider gets, `feature` the
    `FeatureSpec`. It is asked only when a list or a pair is explained.
    """

    name: str
    version: str
    api_version: int
    reads_user_data: bool

    def features(self) -> Sequence[FeatureProvider]: ...
    def channels(self) -> Sequence[RecallChannel]: ...
    def enrichers(self) -> Sequence[Enricher]: ...
    def rerankers(self) -> Sequence[Reranker]: ...
    def spaces(self) -> Sequence[EmbeddingSpace]: ...
    def migrations(self) -> Sequence[Migration]: ...
    def jobs(self) -> Sequence[Job]: ...

    async def setup(self, pool: Any, config: Mapping[str, Any]) -> None:
        """Once, at initialize. A failure there counts as a failed layer."""
        ...

    async def cache_token(self, pool: Any) -> str:
        """A value that changes when the layer's data changes, e.g.
        max(updated_at). It enters the cache key, so a finished build
        job empties the cache of stale results on its own."""
        ...


class LayerBase:
    """`Layer` with every hook empty.

    Inherit from it or not — the engine reads the same attributes either
    way. A layer with one feature writes `name`, `version` and
    `features()` and nothing else.
    """

    name: str = ""
    version: str = "0.0.0"
    api_version: int = API_VERSION
    reads_user_data: bool = False

    def features(self) -> Tuple[()]:
        return ()

    def channels(self) -> Tuple[()]:
        return ()

    def enrichers(self) -> Tuple[()]:
        return ()

    def rerankers(self) -> Tuple[()]:
        return ()

    def spaces(self) -> Tuple[()]:
        return ()

    def migrations(self) -> Tuple[()]:
        return ()

    def tables(self) -> Tuple[()]:
        return ()

    def jobs(self) -> Tuple[()]:
        return ()

    async def setup(self, pool: Any, config: Mapping[str, Any]) -> None:
        return None

    async def cache_token(self, pool: Any) -> str:
        return ""

    def describe(self, seed: Any, cand: Any, feature: Any) -> None:
        return None
