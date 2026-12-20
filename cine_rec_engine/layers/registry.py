"""Loading layers and deciding which ones are on.

Nothing installed loads on its own. A layer becomes part of the engine
only through an explicit act, and the registry is built in
`RecommendationService.initialize` — never at import, because the
module-level weight globals are computed before anything can know which
features exist.

Sources, in the order they take in the registry (the order breaks merge
ties):

- code: `RecommendationService(layers=[...])`, the class-level
  `DEFAULT_LAYERS`, or `layers.register(layer)` before `initialize`;
- the names in `CINE_REC_LAYERS`, each resolved to an installed package
  (entry point group `cine_rec_engine.layers`) or to a file in
  `CINE_REC_LAYER_PATHS`;
- with `*`: every other installed layer, by name.

Loading from a package imports its module, so a package that is installed
but not enabled never runs. A layer that was enabled explicitly and fails
validation stops startup with `LayerError`; `CINE_REC_LAYERS_STRICT=0`
turns that into a warning and the layer is skipped. A layer that came in
through `*` is never explicit: its failure is always a warning.
"""

from __future__ import annotations

import asyncio
import hashlib
import importlib.metadata
import importlib.util
import inspect
import math
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import (
    Any,
    Callable,
    ClassVar,
    Dict,
    FrozenSet,
    List,
    Mapping,
    NamedTuple,
    Optional,
    Sequence,
    Set,
    Tuple,
    TypeGuard,
)

from loguru import logger

from .api import API_VERSION, COMPONENT_NAME, CORE_RERANK_PARTS, LAYER_NAME, LayerError
from .config import LayerSettings, from_env
from .features import FeatureSpace
from .spaces import BoundSpace, check_all
from .storage import register_tables_of, startup as migrations_startup
from .tokens import TokenKey
from .runtime import DEFAULT_REQUEST_BUDGET_MS, LayerRuntime, env_request_budget_ms

__all__ = [
    "ENTRY_POINT_GROUP",
    "ENV_LAYERS",
    "ENV_PATHS",
    "ENV_STRICT",
    "BoundLayer",
    "LayerProblem",
    "LayerRegistry",
    "build_registry",
    "check_report",
    "health",
    "inventory",
    "layer_problems",
    "layers_of",
    "registered",
    "table_names_of",
    "register",
    "registry_problems",
    "reset_registered",
]

ENTRY_POINT_GROUP = "cine_rec_engine.layers"
ENV_LAYERS = "CINE_REC_LAYERS"
ENV_STRICT = "CINE_REC_LAYERS_STRICT"
ENV_PATHS = "CINE_REC_LAYER_PATHS"

#: The core recall channels are 0–3; a layer channel sorts after all of them.
MIN_CHANNEL_ORDER = 100
#: What a channel may bring back per seed when it declares no cap.
DEFAULT_MAX_PER_SEED = 60
#: `setup` runs once at initialize, off the request path: generous, not unbounded.
SETUP_TIMEOUT_S = 30.0

_KINDS = ("features", "channels", "enrichers", "rerankers", "spaces", "migrations", "jobs")
_SCOPES = ("seed", "candidate", "both")
_STAGES = ("pre_cache", "post_cache")
_MIGRATION_ID = re.compile(r"[A-Za-z0-9_]+")
_IDENT = re.compile(r"[a-z_][a-z0-9_]*")

_REGISTERED: List[Any] = []


class LayerProblem(NamedTuple):
    """A layer that was asked for and could not load, or failed validation."""

    name: str  # the requested or declared name; "" when there is none
    source: str  # "code" | "entry_point" | "file" | "config"
    message: str


@dataclass(frozen=True)
class BoundLayer:
    """A loaded, validated layer: its object, its settings from the config
    file, where it came from, and the components its hooks returned."""

    layer: Any
    settings: LayerSettings
    source: str
    features: Tuple[Any, ...] = ()
    channels: Tuple[Any, ...] = ()
    enrichers: Tuple[Any, ...] = ()
    rerankers: Tuple[Any, ...] = ()
    spaces: Tuple[Any, ...] = ()
    migrations: Tuple[Any, ...] = ()
    jobs: Tuple[Any, ...] = ()

    @property
    def name(self) -> str:
        return str(self.layer.name)

    @property
    def version(self) -> str:
        return str(self.layer.version)


@dataclass
class LayerRegistry:
    """The layers of one service instance, and their components flattened
    per kind as `(owner, component)` pairs — the owner carries the layer's
    name and settings, which is what every stage needs."""

    layers: Tuple[BoundLayer, ...] = ()
    problems: Tuple[LayerProblem, ...] = ()
    # Everything the layers may take together, per request (ms).
    request_budget_ms: float = DEFAULT_REQUEST_BUDGET_MS

    EMPTY: ClassVar["LayerRegistry"]

    runtime: LayerRuntime = field(init=False)
    provider_inputs: FrozenSet[Tuple[str, str]] = field(init=False, default=frozenset())
    _feature_space: Optional[FeatureSpace] = field(init=False, default=None)

    features: Tuple[Tuple[BoundLayer, Any], ...] = field(init=False, default=())
    channels: Tuple[Tuple[BoundLayer, Any], ...] = field(init=False, default=())
    enrichers: Tuple[Tuple[BoundLayer, Any], ...] = field(init=False, default=())
    rerankers: Tuple[Tuple[BoundLayer, Any], ...] = field(init=False, default=())
    # Bound, not bare: a `BoundSpace` also carries what the database said
    # about its column at startup.
    spaces: Tuple[BoundSpace, ...] = field(init=False, default=())
    # What the layers add to the cache key; the data tokens it read stay here.
    tokens: TokenKey = field(init=False)
    migrations: Tuple[Tuple[BoundLayer, Any], ...] = field(init=False, default=())
    jobs: Tuple[Tuple[BoundLayer, Any], ...] = field(init=False, default=())
    # The Rerankers by stage, each in the order it runs them: `order`,
    # then the registry's.
    rerankers_pre: Tuple[Tuple[BoundLayer, Any], ...] = field(init=False, default=())
    rerankers_post: Tuple[Tuple[BoundLayer, Any], ...] = field(init=False, default=())

    def __post_init__(self) -> None:
        self.runtime = LayerRuntime(self.request_budget_ms)
        for kind in _KINDS:
            setattr(self, kind, tuple((b, c) for b in self.layers for c in getattr(b, kind)))
        pre: List[Any] = []
        post: List[Any] = []
        for i, (bound, reranker) in enumerate(self.rerankers):
            slot = (getattr(reranker, "order", 0), i, bound, reranker)
            (pre if getattr(reranker, "stage", None) == "pre_cache" else post).append(slot)
        pre.sort(key=lambda slot: slot[:2])
        post.sort(key=lambda slot: slot[:2])
        self.rerankers_pre = tuple((b, r) for _, _, b, r in pre)
        self.rerankers_post = tuple((b, r) for _, _, b, r in post)
        self.spaces = tuple(
            BoundSpace.bind(bound, space)
            for bound in self.layers for space in getattr(bound, "spaces"))
        self.tokens = TokenKey(self.layers)
        if self.features:
            # Built here, so a weights file's problems surface at startup.
            self._feature_space = FeatureSpace.build(self)
        # What the FeatureProviders read from ext, as (layer, key): scoring
        # input, which stays off the result rows and out of the cache.
        self.provider_inputs = frozenset(
            (bound.name, str(name).partition(".")[2])
            for bound, provider in self.features for name in getattr(provider, "requires", ())
        )

    @property
    def feature_space(self) -> FeatureSpace:
        """The core features plus the layers' — names, weights, providers.
        The shared empty registry builds the core-only space on first use:
        at import the core's own names do not exist yet."""
        if self._feature_space is None:
            self._feature_space = FeatureSpace.build(self)
        return self._feature_space

    def space_for(self, name: Optional[str]) -> Optional[BoundSpace]:
        """The enabled layer space a request selects by its full name
        "<layer>.<key>"; None when there is none — or when startup
        switched it off, in which case the engine's own space answers."""
        if not name:
            return None
        for space in self.spaces:
            if space.name == name:
                return space if space.available else None
        return None

    @property
    def empty(self) -> bool:
        return not self.layers

    @property
    def names(self) -> Tuple[str, ...]:
        return tuple(b.name for b in self.layers)


LayerRegistry.EMPTY = LayerRegistry()


class _Loaded(NamedTuple):
    layer: Any
    source: str
    explicit: bool


# ---------------------------------------------------------------------------
# Validation — pure: no database, no state
# ---------------------------------------------------------------------------


def _is_int(value: Any) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _components(layer: Any, kind: str) -> Tuple[Any, ...]:
    """What `layer.<kind>()` returned; empty for a missing or raising hook
    (validation reports the raise — this is for the layers that passed)."""
    try:
        hook = getattr(layer, kind, None)
        return () if hook is None else tuple(hook() or ())
    except Exception:  # noqa: BLE001 — a broken hook is an empty layer here
        return ()


def _check_features(p: Any, label: str, taken: Dict[str, str]) -> List[str]:
    out: List[str] = []
    if not callable(getattr(p, "compute_batch", None)):
        out.append(f"{label}: compute_batch is not callable")
    specs = getattr(p, "specs", None)
    if not isinstance(specs, Sequence) or isinstance(specs, (str, bytes)) or not specs:
        out.append(f"{label}: specs must be a non-empty sequence of FeatureSpec")
        specs = ()
    for j, spec in enumerate(specs):
        slug = f"{label}.specs[{j}]"
        name = getattr(spec, "name", None)
        if not isinstance(name, str) or not COMPONENT_NAME.fullmatch(name):
            out.append(
                f"{slug}: name {name!r} must be lower-case letters, digits and underscores"
            )
            continue
        slug = f"{label}.specs[{name!r}]"
        if name in taken:
            out.append(f"{slug}: {taken[name]} already declared a feature named {name!r}")
        taken[name] = label
        if not isinstance(getattr(spec, "label", None), str) or not spec.label:
            out.append(f"{slug}: label must be a non-empty string")
        for member in ("default_weight", "lo", "hi"):
            if not _is_number(getattr(spec, member, None)):
                out.append(f"{slug}: {member} must be a finite number")
        if _is_number(getattr(spec, "lo", None)) and _is_number(getattr(spec, "hi", None)):
            if spec.lo > spec.hi:
                out.append(f"{slug}: lo {spec.lo} is above hi {spec.hi}")
    requires: Any = getattr(p, "requires", frozenset())
    if not all(isinstance(r, str) and r for r in requires):
        out.append(f"{label}: requires must hold non-empty strings")
    return out


def _check_channels(c: Any, label: str) -> List[str]:
    out: List[str] = []
    if not callable(getattr(c, "recall", None)):
        out.append(f"{label}: recall is not callable")
    order = getattr(c, "order", None)
    if not _is_int(order) or order < MIN_CHANNEL_ORDER:
        out.append(
            f"{label}: order {order!r} must be an integer >= {MIN_CHANNEL_ORDER}"
            " (the core channels are 0–3)"
        )
    cap = getattr(c, "max_per_seed", DEFAULT_MAX_PER_SEED)
    if not _is_int(cap) or cap < 1:
        out.append(f"{label}: max_per_seed {cap!r} must be a positive integer")
    if not isinstance(getattr(c, "gate_exempt", False), bool):
        out.append(f"{label}: gate_exempt must be a bool")
    return out


def _check_enrichers(e: Any, label: str) -> List[str]:
    out: List[str] = []
    scope = getattr(e, "scope", None)
    if scope not in _SCOPES:
        out.append(f"{label}: scope {scope!r} must be one of {', '.join(_SCOPES)}")
    provides = getattr(e, "provides", None)
    keys = tuple(provides) if isinstance(provides, (set, frozenset, list, tuple)) else ()
    if not keys or not all(isinstance(k, str) and COMPONENT_NAME.fullmatch(k) for k in keys):
        out.append(
            f"{label}: provides must be a non-empty collection of keys — lower-case"
            " letters, digits and underscores"
        )
    if not callable(getattr(e, "enrich", None)):
        out.append(f"{label}: enrich is not callable")
    return out


def _check_rerankers(r: Any, label: str) -> List[str]:
    out: List[str] = []
    stage = getattr(r, "stage", None)
    if stage not in _STAGES:
        out.append(f"{label}: stage {stage!r} must be one of {', '.join(_STAGES)}")
    if not _is_int(getattr(r, "order", 0)):
        out.append(f"{label}: order must be an integer")
    target = getattr(r, "replaces", None)
    if target is not None:
        if target not in CORE_RERANK_PARTS:
            out.append(
                f"{label}: replaces {target!r} must be None or one of"
                f" {', '.join(CORE_RERANK_PARTS)}"
            )
        elif stage != "pre_cache":
            out.append(
                f"{label}: replaces {target!r}, but only a pre_cache reranker can —"
                " the engine's steps run before the cache"
            )
    if not callable(getattr(r, "rerank", None)):
        out.append(f"{label}: rerank is not callable")
    return out


def _check_spaces(s: Any, label: str) -> List[str]:
    out: List[str] = []
    column = getattr(s, "column", None)
    if not isinstance(column, str) or not _IDENT.fullmatch(column):
        out.append(f"{label}: column {column!r} must be a lower-case identifier")
    if not isinstance(getattr(s, "table", None), str) or not s.table:
        out.append(f"{label}: table must be a logical table name")
    cols = getattr(s, "key_columns", ("id", "media_type"))
    if not (isinstance(cols, tuple) and len(cols) == 2 and all(isinstance(c, str) for c in cols)):
        out.append(f"{label}: key_columns must be a pair of column names")
    elif not all(_IDENT.fullmatch(c) for c in cols):  # they enter a statement unquoted
        out.append(f"{label}: key_columns {cols!r} must be lower-case identifiers")
    weight = getattr(s, "cosine_weight", 10.0)
    if weight is not None and not _is_number(weight):
        out.append(f"{label}: cosine_weight must be None or a finite number")
    dim = getattr(s, "dim", None)
    if dim is not None and (not _is_int(dim) or dim < 1):
        out.append(f"{label}: dim must be None or a positive integer")
    return out


def _check_migrations(m: Any, label: str) -> List[str]:
    mid = getattr(m, "id", None)
    if not isinstance(mid, str) or not _MIGRATION_ID.fullmatch(mid):
        return [f"{label}: id {mid!r} must be letters, digits and underscores ('0001_init')"]
    sql = getattr(m, "sql", None)
    if not (isinstance(sql, str) or callable(sql)):
        return [f"{label}: sql must be a statement or an async callable"]
    return []


_CHECKS: Dict[str, Callable[[Any, str], List[str]]] = {
    "channels": _check_channels,
    "enrichers": _check_enrichers,
    "rerankers": _check_rerankers,
    "spaces": _check_spaces,
}


def _check_jobs(jobs: Tuple[Any, ...]) -> List[str]:
    """Jobs are checked as a set: each `depends_on` must name a job of the
    same layer, and the graph must have an order."""
    out: List[str] = []
    names: Set[Any] = set()
    for j in jobs:
        name = getattr(j, "name", None)
        if not isinstance(name, str) or not name or name in names:
            out.append(f"jobs()[{name!r}]: every job needs a unique name")
        names.add(name)
        if not callable(getattr(j, "run", None)):
            out.append(f"jobs()[{name!r}]: run is not callable")
    graph = {getattr(j, "name", None): set(getattr(j, "depends_on", ())) for j in jobs}
    for name, deps in graph.items():
        unknown = sorted(repr(d) for d in deps if d not in graph)
        if unknown:
            out.append(f"jobs()[{name!r}]: depends on jobs that do not exist: {', '.join(unknown)}")
    done: Set[Any] = set()
    pending = dict(graph)
    while pending:
        ready = [n for n, deps in pending.items() if deps <= done]
        if not ready:
            out.append("jobs: dependency cycle among " + ", ".join(sorted(map(repr, pending))))
            break
        for n in ready:
            done.add(n)
            del pending[n]
    return out


def layer_problems(layer: Any) -> List[str]:
    """The structural checks on one layer — names, versions, shapes. Pure:
    no database, no state. Empty for a layer that is well-formed."""
    out: List[str] = []
    name = getattr(layer, "name", None)
    if not isinstance(name, str) or not LAYER_NAME.fullmatch(name):
        out.append(f"layer name {name!r} must be lower-case letters and underscores")
    version = getattr(layer, "version", None)
    if not isinstance(version, str) or not version.strip():
        out.append("version must be a non-empty string")
    api = getattr(layer, "api_version", None)
    if api != API_VERSION:
        out.append(f"api_version {api!r} is not supported; this engine speaks {API_VERSION}")
    if not isinstance(getattr(layer, "reads_user_data", False), bool):
        out.append("reads_user_data must be a bool")

    taken: Dict[str, str] = {}  # feature name -> where it was declared
    for kind in _KINDS:
        try:
            hook = getattr(layer, kind, None)
            items = () if hook is None else tuple(hook() or ())
        except Exception as e:  # noqa: BLE001 — reported, never raised past here
            out.append(f"{kind}() raised {e!r}")
            continue
        if kind == "jobs":
            out.extend(_check_jobs(items))
            continue
        seen: Set[Any] = set()
        for i, item in enumerate(items):
            if kind == "features":
                # A provider has no name of its own: its specs have.
                out.extend(_check_features(item, f"{kind}()[{i}]", taken))
                continue
            if kind == "migrations":  # known by id, in a grammar of their own
                ident = getattr(item, "id", None)
                label = f"{kind}()[{ident!r}]"
                out.extend(_check_migrations(item, label))
            else:
                attr = "key" if kind == "spaces" else "name"
                ident = getattr(item, attr, None)
                label = f"{kind}()[{i}]"
                if not isinstance(ident, str) or not COMPONENT_NAME.fullmatch(ident):
                    out.append(
                        f"{label}: {attr} {ident!r} must be lower-case letters, digits"
                        " and underscores"
                    )
                    continue
                label = f"{kind}()[{ident!r}]"
                checker = _CHECKS[kind]
                out.extend(checker(item, label))
            if isinstance(ident, str) and ident in seen:
                out.append(f"{label}: declared twice in this layer")
            seen.add(ident)
    return out


def registry_problems(layers: Sequence[Any]) -> List[List[str]]:
    """`layer_problems` for each layer, in order, plus the checks that span
    layers: two layers with one name, a `requires` that no Enricher of the
    enabled layers provides, two Rerankers replacing the same core part."""
    out = [layer_problems(layer) for layer in layers]
    seen: Set[Any] = set()
    for layer, problems in zip(layers, out):
        name = getattr(layer, "name", None)
        if name in seen:
            problems.append(f"two enabled layers are named {name!r}")
        seen.add(name)

    provided: Set[Tuple[str, str]] = set()
    replaced: Dict[str, str] = {}
    for layer in layers:
        lname = str(getattr(layer, "name", ""))
        for e in _components(layer, "enrichers"):
            provided.update((lname, str(k)) for k in getattr(e, "provides", ()))
    for layer, problems in zip(layers, out):
        lname = str(getattr(layer, "name", ""))
        for i, p in enumerate(_components(layer, "features")):
            for r in getattr(p, "requires", ()):
                owner, _, key = str(r).partition(".")
                if (owner, key) not in provided:
                    problems.append(
                        f"features()[{i}] requires {r!r}, but no Enricher of the enabled"
                        " layers provides it"
                    )
        for r in _components(layer, "rerankers"):
            target = getattr(r, "replaces", None)
            if target:
                first = replaced.setdefault(target, lname)
                if first != lname:
                    problems.append(
                        f"rerankers()[{getattr(r, 'name', '?')!r}] replaces {target!r},"
                        f" which {first!r} already replaces"
                    )
    return out


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def layers_of(svc: Any) -> LayerRegistry:
    """The registry a service carries. The empty one for a service that
    has none — a test double, or one never taken through `initialize`."""
    return getattr(svc, "layers", None) or LayerRegistry.EMPTY


def register(layer: Any) -> None:
    """Enable a layer object from code, for every registry built after this
    call in the process. For notebooks, tests and embedders that use the
    engine as a library; `RecommendationService(layers=[...])` is the same
    thing scoped to one service."""
    _REGISTERED.append(layer)


def registered() -> Tuple[Any, ...]:
    """The layers given to `register` so far, in that order."""
    return tuple(_REGISTERED)


def reset_registered() -> None:
    """Forget the layers given to `register` (test teardown)."""
    _REGISTERED.clear()


def _env(name: str) -> str:
    return os.environ.get(name, "").strip()


def _strict() -> bool:
    return _env(ENV_STRICT).lower() not in ("0", "false", "no", "off")


def _split(value: str) -> List[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def _entry_points() -> List[Any]:
    """The layers installed in this environment — metadata only. Nothing is
    imported here: a package runs only once one of its layers is enabled."""
    try:
        eps = list(importlib.metadata.entry_points(group=ENTRY_POINT_GROUP))
    except TypeError:  # pragma: no cover — the dict interface before the select API
        legacy: Dict[str, Any] = dict(importlib.metadata.entry_points())
        eps = list(legacy.get(ENTRY_POINT_GROUP, ()))
    return eps


def _instantiate(obj: Any) -> Any:
    """The entry point or attribute may name the layer object or its class."""
    return obj() if inspect.isclass(obj) else obj


def _import_path(entry: str) -> Any:
    """`/opt/layers/mood.py:LAYER` — the file is imported (the operator
    named it, so it is code they chose to run) and the attribute is the
    layer. A file that imported fine stays imported; one that raised is
    forgotten, so the next attempt reports the error again."""
    path_text, sep, attr = entry.rpartition(":")
    if not sep or not path_text or not attr:
        raise LayerError(f"{ENV_PATHS} entry {entry!r} is not path.py:NAME")
    path = Path(path_text).expanduser().resolve()
    if not path.is_file():
        raise LayerError(f"layer file {str(path)!r} does not exist")
    module_name = "_cine_rec_layer_" + hashlib.sha1(str(path).encode()).hexdigest()[:12]
    module = sys.modules.get(module_name)
    if module is None or getattr(module, "__file__", None) != str(path):
        spec = importlib.util.spec_from_file_location(module_name, str(path))
        if spec is None or spec.loader is None:
            raise LayerError(f"cannot import layer file {str(path)!r}")
        module = importlib.util.module_from_spec(spec)
        # Before exec: dataclasses resolve their module's globals through it.
        sys.modules[module_name] = module
        try:
            spec.loader.exec_module(module)
        except BaseException as e:
            sys.modules.pop(module_name, None)
            raise LayerError(f"layer file {str(path)!r} failed to import: {e!r}") from e
    layer = getattr(module, attr, None)
    if layer is None:
        raise LayerError(f"layer file {str(path)!r} has no {attr!r}")
    return _instantiate(layer)


_Loader = Callable[[], Any]


def _discover() -> Tuple[Dict[str, Tuple[str, _Loader]], List[LayerProblem]]:
    """Every layer that can be reached: installed entry points, then the
    files in `CINE_REC_LAYER_PATHS` (a file wins over a package of the same
    name — it is the development override)."""
    found: Dict[str, Tuple[str, _Loader]] = {}
    problems: List[LayerProblem] = []
    for ep in _entry_points():
        found.setdefault(str(ep.name), ("entry_point", ep.load))
    for entry in _split(_env(ENV_PATHS)):
        try:
            layer = _import_path(entry)
        except LayerError as e:
            problems.append(LayerProblem("", "file", str(e)))
            continue
        name = getattr(layer, "name", None)
        if not isinstance(name, str) or not name:
            problems.append(LayerProblem("", "file", f"{ENV_PATHS} entry {entry!r} names no layer"))
            continue
        if name in found:
            logger.warning(f"layers: {name!r} is both installed and in {ENV_PATHS}; using the file")
        def _fixed(layer: Any = layer) -> Any:
            return layer

        found[name] = ("file", _fixed)
    return found, problems


def _bind(layer: Any, source: str, settings: LayerSettings) -> BoundLayer:
    parts = {kind: _components(layer, kind) for kind in _KINDS}
    return BoundLayer(layer=layer, settings=settings, source=source, **parts)


def table_names_of(name: str) -> Tuple[str, ...]:
    """The local table names of a layer, enabled or not — what
    `cine-rec layers drop` needs from a layer that may be switched off by
    now. A layer given to `register` is asked directly; an installed one
    is loaded for the purpose. `()` for a layer that is neither, cannot
    be imported, or declares none."""
    for layer in _REGISTERED:
        if getattr(layer, "name", None) == name:
            return _declared_tables(layer)
    try:
        found, _ = _discover()
    except Exception:  # noqa: BLE001 — metadata that cannot be listed names nothing
        return ()
    entry = found.get(name)
    if entry is None:
        return ()
    try:
        return _declared_tables(_instantiate(entry[1]()))
    except Exception:  # noqa: BLE001 — a layer that cannot import declares nothing
        return ()


def _declared_tables(layer: Any) -> Tuple[str, ...]:
    hook = getattr(layer, "tables", None)
    return () if hook is None else tuple(str(n) for n in (hook() or ()))


async def _setup(layer: Any, pool: Any, config: Mapping[str, Any]) -> None:
    hook = getattr(layer, "setup", None)
    if hook is None:
        return
    result = hook(pool, dict(config))
    if inspect.isawaitable(result):
        try:
            await asyncio.wait_for(result, timeout=SETUP_TIMEOUT_S)
        except asyncio.TimeoutError:
            raise RuntimeError(f"setup exceeded {SETUP_TIMEOUT_S:g}s") from None


def _unique(layers: Sequence[Any]) -> Tuple[Any, ...]:
    out: List[Any] = []
    seen: Set[int] = set()
    for layer in layers:
        if id(layer) not in seen:
            seen.add(id(layer))
            out.append(layer)
    return tuple(out)


async def build_registry(pool: Any, code_layers: Sequence[Any] = (),
                         check_migrations: bool = True,
                         strict: Optional[bool] = None,
                         default_settings: Optional[LayerSettings] = None,
                         request_budget_ms: Optional[float] = None) -> LayerRegistry:
    """The registry for one service: discover, validate, run each layer's
    `setup(pool, config)` once, and — with a pool — ask its migrations
    whether it may serve.

    Raises `LayerError` when the config file is wrong, or — in strict mode,
    the default — when a layer that was enabled explicitly could not load.
    The caller binds its pool only after this returns.

    `check_migrations=False` is for `cine-rec layers migrate`, which is
    about to apply what the check would refuse. `strict=False` is for
    `cine-rec layers check`: it wants every skipped layer reported, where
    a server would have stopped at the first load.

    `default_settings` stands in for a layer the config file says nothing
    about, and `request_budget_ms` for what the layers may take together —
    for the offline tools, where a fit is not a request and nothing is
    cut short."""
    strict = _strict() if strict is None else strict
    names = _split(_env(ENV_LAYERS))
    wildcard = "*" in names
    requested = [n for n in names if n != "*"]
    if wildcard:
        logger.warning(f"{ENV_LAYERS}=* loads every installed layer — for development only")
    # A wrong config file or budget is always fatal, whatever the strictness.
    settings = from_env()
    budget_ms = env_request_budget_ms() if request_budget_ms is None else request_budget_ms
    plain = default_settings if default_settings is not None else LayerSettings()

    code = _unique(tuple(code_layers) + tuple(_REGISTERED))
    code_names = [getattr(layer, "name", None) for layer in code]
    issues: List[Tuple[bool, LayerProblem]] = []  # (explicit?, what went wrong)
    loaded = [_Loaded(layer, "code", True) for layer in code]

    if requested or wildcard:
        try:
            found, found_problems = _discover()
        except Exception as e:  # noqa: BLE001 — broken distribution metadata
            raise LayerError(f"cannot list the installed layers: {e!r}") from e
        issues.extend((True, p) for p in found_problems)

        def take(name: str, explicit: bool) -> None:
            entry = found.get(name)
            if entry is None:
                issues.append((True, LayerProblem(
                    name, "entry_point",
                    f"{ENV_LAYERS} enables {name!r}, but no layer by that name is installed"
                    f" (entry point group {ENTRY_POINT_GROUP}, or {ENV_PATHS})")))
                return
            source, loader = entry
            try:
                layer = _instantiate(loader())
                actual = getattr(layer, "name", None)
                if source == "entry_point" and actual != name:
                    raise LayerError(
                        f"entry point {name!r} loads a layer named {actual!r}; {ENV_LAYERS}"
                        " names the layer's own name"
                    )
            except LayerError as e:
                issues.append((explicit, LayerProblem(name, source, str(e))))
                return
            except Exception as e:  # noqa: BLE001 — an import that blew up
                issues.append((explicit, LayerProblem(
                    name, source, f"failed to import: {e!r}")))
                return
            if actual in code_names:
                logger.warning(f"layers: {actual!r} is given in code; the installed one is ignored")
                return
            loaded.append(_Loaded(layer, source, explicit))

        for name in dict.fromkeys(requested):
            if name not in code_names:
                take(name, True)
        if wildcard:
            for name in sorted(found):
                if name not in requested and name not in code_names:
                    take(name, False)

    def prune() -> None:
        """Drop every layer with a problem until the rest is consistent —
        dropping one can leave another's `requires` unmet."""
        kept = loaded
        while True:
            problems = registry_problems([item.layer for item in kept])
            bad = [i for i, ps in enumerate(problems) if ps]
            if not bad:
                return
            for i in reversed(bad):
                item = kept.pop(i)
                issues.append((item.explicit, LayerProblem(
                    str(getattr(item.layer, "name", "") or "?"), item.source,
                    "; ".join(problems[i]))))

    prune()

    for item in list(loaded):
        layer_settings = settings.get(item.layer.name, LayerSettings())
        try:  # before `setup`: a setup may address its tables by placeholder
            register_tables_of(item.layer)
        except Exception as e:  # noqa: BLE001 — a name the map cannot hold
            issues.append((item.explicit, LayerProblem(
                str(item.layer.name), item.source, f"tables: {e}")))
            loaded.remove(item)
            continue
        try:
            await _setup(item.layer, pool, layer_settings.config)
        except Exception as e:  # noqa: BLE001 — a failed setup is a failed layer
            issues.append((item.explicit, LayerProblem(
                str(getattr(item.layer, "name", "") or "?"), item.source, f"setup failed: {e!r}")))
            loaded.remove(item)
    prune()

    if pool is not None and check_migrations:
        # RFC §7: at startup the engine only checks the migrations, unless
        # CINE_REC_LAYERS_AUTO_MIGRATE=1. A layer that cannot serve from
        # its tables is a layer that failed to load.
        for item in list(loaded):
            try:
                verdict = await migrations_startup(pool, item.layer)
            except Exception as e:  # noqa: BLE001 — reported, never raised
                verdict = f"could not be checked: {e!r}"
            if verdict is None:
                continue
            issues.append((item.explicit, LayerProblem(
                str(item.layer.name), item.source, f"migrations: {verdict}")))
            loaded.remove(item)
        prune()

    if not loaded and not issues:
        return LayerRegistry.EMPTY
    registry = LayerRegistry(
        layers=tuple(
            _bind(item.layer, item.source, settings.get(item.layer.name, plain))
            for item in loaded
        ),
        problems=tuple(problem for _, problem in issues),
        request_budget_ms=budget_ms,
    )
    blocking = [problem for explicit, problem in issues if explicit]
    if strict and blocking:
        raise LayerError(
            "layers failed to load"
            + "".join(f"\n  - {p.name or p.source}: {p.message}" for p in blocking)
        )
    if pool is not None and registry.spaces:
        # What the database holds for each space. A missing column switches
        # the space off, with a warning — never the layer: an embedding is
        # an optional input.
        registry.spaces = await check_all(registry.spaces, pool)
    for _, problem in issues:
        logger.warning(f"layers: skipped {problem.name or problem.source}: {problem.message}")
    if registry.layers:
        logger.info("layers: " + ", ".join(
            f"{b.name} {b.version} ({b.source})" for b in registry.layers))
    return registry


# ---------------------------------------------------------------------------
# What the operator sees: layers list, layers check, /health
# ---------------------------------------------------------------------------


def _what_it_brought(layer: Any) -> Dict[str, int]:
    """How many components of each kind a layer declares — the kinds it
    has none of left out."""
    return {kind: len(parts) for kind in _KINDS if (parts := _components(layer, kind))}


def _imported(layer: Any, source: str, enabled: bool, how: str) -> Dict[str, Any]:
    """A layer that was imported: its identity, what it brought, and
    whether it stands on its own."""
    return {
        "name": str(getattr(layer, "name", "") or "?"),
        "source": source,
        "enabled": enabled,
        "how": how,
        "imported": True,
        "version": getattr(layer, "version", None),
        "api_version": getattr(layer, "api_version", None),
        "counts": _what_it_brought(layer),
        "tables": list(_declared_tables(layer)),
        "problem": "; ".join(layer_problems(layer)),
    }


def _not_imported(name: str, source: str, enabled: bool, how: str,
                  problem: str = "") -> Dict[str, Any]:
    return {"name": name, "source": source, "enabled": enabled, "how": how, "imported": False,
            "version": None, "api_version": None, "counts": {}, "tables": [], "problem": problem}


def inventory(import_all: bool = False) -> List[Dict[str, Any]]:
    """Every layer this process can reach, as `cine-rec layers list` shows
    it: the ones given in code, the installed entry points, the files in
    `CINE_REC_LAYER_PATHS` — and a name `CINE_REC_LAYERS` enables that
    nothing answers. Enabled ones first, then by name.

    A layer is imported only when it is enabled. That is the one rule
    that keeps an installed package from running unasked; `import_all`
    is the operator asking to see the rest too. An imported layer is
    checked on its own (`layer_problems`). Whether the enabled set is
    consistent, and whether its tables are there, needs the database:
    that is `cine-rec layers check`. No database is touched here."""
    names = _split(_env(ENV_LAYERS))
    wildcard = "*" in names
    requested = [n for n in names if n != "*"]

    def how(name: str) -> str:
        if name in requested:
            return ENV_LAYERS
        return "*" if wildcard else ""

    rows: Dict[str, Dict[str, Any]] = {}
    for layer in _unique(tuple(_REGISTERED)):
        rows[str(getattr(layer, "name", "") or "?")] = _imported(layer, "code", True, "code")
    try:
        found, problems = _discover()
    except Exception as e:  # noqa: BLE001 — broken distribution metadata
        raise LayerError(f"cannot list the installed layers: {e!r}") from e
    for index, problem in enumerate(problems):  # a file entry that is not a layer
        rows[f"file:{index}"] = _not_imported("", problem.source, False, "", problem.message)
    for name in sorted(found):
        source, loader = found[name]
        if name in rows:  # given in code: the installed one is ignored
            rows[name]["also_installed"] = source
            continue
        enabled = name in requested or wildcard
        if not enabled and not import_all:
            rows[name] = _not_imported(name, source, False, how(name))
            continue
        try:
            layer = _instantiate(loader())
            actual = getattr(layer, "name", None)
            if source == "entry_point" and actual != name:
                raise LayerError(
                    f"entry point {name!r} loads a layer named {actual!r}; {ENV_LAYERS}"
                    " names the layer's own name")
        except LayerError as e:
            rows[name] = _not_imported(name, source, enabled, how(name), str(e))
        except Exception as e:  # noqa: BLE001 — an import that blew up
            rows[name] = _not_imported(name, source, enabled, how(name), f"failed to import: {e!r}")
        else:
            rows[name] = _imported(layer, source, enabled, how(name))
    for name in dict.fromkeys(requested):
        if name not in found and name not in rows:
            rows[name] = _not_imported(name, "", True, ENV_LAYERS, (
                f"no layer by that name is installed (entry point group {ENTRY_POINT_GROUP},"
                f" or {ENV_PATHS})"))
    return sorted(rows.values(), key=lambda row: (not row["enabled"], str(row["name"])))


def health(registry: "LayerRegistry") -> List[Dict[str, Any]]:
    """The layers as `/health` lists them: each loaded one with its version
    and whether a breaker has switched part of it off right now, then each
    one that was asked for and skipped at startup, with why. A layer
    never decides the health of the service — it degrades, the service
    does not."""
    switched_off: Dict[str, List[str]] = {}
    for layer, hook in registry.runtime.open_circuits():
        switched_off.setdefault(layer, []).append(hook)
    out: List[Dict[str, Any]] = []
    for bound in registry.layers:
        entry: Dict[str, Any] = {"name": bound.name, "version": bound.version,
                                 "source": bound.source}
        hooks = switched_off.get(bound.name)
        if hooks:
            entry["status"] = "degraded"
            entry["switched_off"] = hooks
        else:
            entry["status"] = "ok"
        out.append(entry)
    for problem in registry.problems:
        out.append({"name": problem.name or problem.source, "status": "skipped",
                    "problem": problem.message})
    return out


def check_report(registry: "LayerRegistry") -> Dict[str, Any]:
    """`cine-rec layers check`'s report, from the registry the startup
    validation leaves: what loaded and what it brought, which of its
    spaces the database switched off, and what was skipped and why."""
    from .. import tables as _tables

    off: Dict[str, List[str]] = {}
    for space in registry.spaces:
        if not space.available:
            off.setdefault(str(space.bound.name), []).append(f"{space.name}: {space.problem}")
    loaded: List[Dict[str, Any]] = []
    for bound in registry.layers:
        declared = _declared_tables(bound.layer)
        loaded.append({
            "name": bound.name,
            "version": bound.version,
            "api_version": getattr(bound.layer, "api_version", None),
            "source": bound.source,
            "counts": {kind: len(parts) for kind in _KINDS if (parts := getattr(bound, kind))},
            "tables": [_tables.name(f"{bound.name}__{name}") for name in declared],
            "spaces_off": off.get(bound.name, []),
            "timeout_ms": bound.settings.timeout_ms,
            "db_role": bound.settings.db_role,
        })
    return {
        "request_budget_ms": registry.request_budget_ms,
        "loaded": loaded,
        "skipped": [{"name": problem.name or problem.source, "source": problem.source,
                     "message": problem.message} for problem in registry.problems],
    }
