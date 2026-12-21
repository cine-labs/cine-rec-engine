"""Layer stand-ins for the engine's own tests.

The smallest objects that satisfy the layer API, with a knob to break
each rule. They deliberately do not inherit `LayerBase`: the engine must
read attributes, never types. A real layer lives in its own package
(examples/layers/).
"""

from __future__ import annotations

from typing import Any, Callable, Optional, Sequence

from cine_rec_engine.layers import (
    API_VERSION,
    EmbeddingSpace,
    FeatureSpec,
    LayerBase,
    Recalled,
)

KINDS = ("features", "channels", "enrichers", "rerankers", "spaces", "migrations", "jobs")


class Features:
    """A FeatureProvider: one constant per spec, for every pair."""

    def __init__(self, *specs: FeatureSpec, requires: Sequence[str] = (), value: float = 0.0,
                 hook: Optional[Callable] = None, needs_core_vector: bool = False,
                 offload: bool = False) -> None:
        self.specs = tuple(specs) or (FeatureSpec("f", "a feature", 0.0),)
        self.requires = frozenset(requires)
        self.needs_core_vector = needs_core_vector
        self.offload = offload
        self.value = value
        self.hook = hook
        self.calls = 0

    def compute_batch(self, seeds: Sequence, cands: Sequence, pair: Any = None):
        self.calls += 1
        if self.hook is not None:
            return self.hook(seeds, cands, pair)
        return [[[self.value] * len(self.specs) for _ in cands] for _ in seeds]


class Channel:
    """A RecallChannel: the same rows for every seed (none by default)."""

    def __init__(self, name: str = "chan", gate_exempt: bool = True, order: int = 100,
                 max_per_seed: int = 60, rows: Sequence = (), hook: Optional[Callable] = None,
                 **override: Any) -> None:
        self.name = name
        self.gate_exempt = gate_exempt
        self.order = order
        self.max_per_seed = max_per_seed
        self.rows = tuple(rows)
        self.hook = hook
        self.calls = 0
        for key, value in override.items():
            setattr(self, key, value)

    async def recall(self, ctx: Any, seeds: Sequence):
        self.calls += 1
        if self.hook is not None:
            return await self.hook(ctx, seeds)
        seed_keys = {tuple(s.key if hasattr(s, "key") else s) for s in seeds}
        per_seed = [Recalled(key, 1.0) for key in self.rows if key not in seed_keys]
        return [list(per_seed) for _ in seeds]


class Enrich:
    """An Enricher: answers every key with the same payload."""

    def __init__(self, name: str = "data", scope: str = "both", provides: Sequence[str] = ("vec",),
                 payload: Optional[dict] = None, hook: Optional[Callable] = None) -> None:
        self.name = name
        self.scope = scope
        self.provides = frozenset(provides)
        self.payload = {"vec": [1.0, 0.0]} if payload is None else payload
        self.hook = hook
        self.calls = 0

    async def enrich(self, ctx: Any, keys: Sequence):
        self.calls += 1
        if self.hook is not None:
            return await self.hook(ctx, keys)
        return {tuple(k.key if hasattr(k, "key") else k): dict(self.payload) for k in keys}


class Rerank:
    """A Reranker: returns the list as it got it."""

    def __init__(self, name: str = "pass", stage: str = "pre_cache", order: int = 250,
                 replaces: Optional[str] = None, hook: Optional[Callable] = None) -> None:
        self.name = name
        self.stage = stage
        self.order = order
        self.replaces = replaces
        self.hook = hook
        self.calls = 0

    def rerank(self, ctx: Any, rows: list) -> list:
        self.calls += 1
        return self.hook(ctx, rows) if self.hook is not None else list(rows)


class StubLayer:
    """A layer built from parts, without inheriting anything."""

    def __init__(self, name: str = "stub", version: str = "1.0.0",
                 api_version: int = API_VERSION, reads_user_data: bool = False,
                 setup: Optional[Callable] = None, **parts: Any) -> None:
        self.name = name
        self.version = version
        self.api_version = api_version
        self.reads_user_data = reads_user_data
        self._tables = tuple(parts.pop("tables", ()))  # `tables()`: not a component kind
        self._parts = {kind: tuple(parts.pop(kind, ())) for kind in KINDS}
        self._setup = setup
        self.setup_calls = []  # (pool, config) per call
        for key, value in parts.items():  # extra attributes a test wants
            setattr(self, key, value)

    # The component hooks, spelled out: `isinstance` against the runtime
    # checkable protocol looks at the class, not at `__getattr__`.
    def features(self):
        return list(self._parts["features"])

    def channels(self):
        return list(self._parts["channels"])

    def enrichers(self):
        return list(self._parts["enrichers"])

    def rerankers(self):
        return list(self._parts["rerankers"])

    def spaces(self):
        return list(self._parts["spaces"])

    def migrations(self):
        return list(self._parts["migrations"])

    def tables(self):
        return list(self._tables)

    def jobs(self):
        return list(self._parts["jobs"])

    async def setup(self, pool: Any, config: Any) -> None:
        self.setup_calls.append((pool, dict(config)))
        if self._setup is not None:
            await self._setup(pool, config)

    async def cache_token(self, pool: Any) -> str:
        return ""


class FakeEntryPoint:
    """What `importlib.metadata` hands back for an installed layer."""

    def __init__(self, name: str, target: Any = None, error: Optional[Exception] = None) -> None:
        self.name = name
        self.value = f"fake_pkg:{name.upper()}"
        self.target = target
        self.error = error
        self.loads = 0

    def load(self) -> Any:
        self.loads += 1
        if self.error is not None:
            raise self.error
        return self.target


class NoopLayer(LayerBase):
    """The zero layer of RFC §10: a zero-weight feature, a channel that
    returns empty lists and a Reranker that returns its list unchanged."""

    name = "noop"
    version = "0.0.1"

    def features(self):
        return (Features(FeatureSpec("zero", "a zero-weight feature", 0.0), value=0.0),)

    def channels(self):
        return (Channel("none", rows=()),)

    def rerankers(self):
        return (Rerank("same"),)


__all__ = [
    "Channel", "Enrich", "FakeEntryPoint", "Features", "KINDS", "NoopLayer", "Rerank",
    "StubLayer", "EmbeddingSpace",
]
