"""find_similar over the snapshot harness's fake catalog, with the
optional I/O doubled — what the pipeline tests and the layer tests drive.

    @pytest.fixture()
    async def run(monkeypatch):
        return pipeline_harness.caller(monkeypatch)

`call(cache, tmdb_id=27205, **kwargs)` answers one `find_similar` call.
The caller picks the cache; every other optional I/O is a no-op, so the
test is about the wiring, not about the catalog.
"""

from __future__ import annotations

from cine_rec_engine import cache as cache_mod
from cine_rec_engine import find_similar as fs
from cine_rec_engine import metrics, queries, vector_status
from cine_rec_engine.service import RecommendationService
from test_find_similar_snapshot import _patch_everywhere


class Svc(RecommendationService):
    """The real service with only a pool. `initialize` is never called:
    the per-user passes and the layers are the caller's to replace."""

    def __init__(self, pool) -> None:
        self.pool = pool


class NoCache:
    def __init__(self) -> None:
        self.writes: list = []

    async def get(self, key):
        return None

    async def set(self, key, value, ttl=None):
        self.writes.append(key)


class BrokenCache:
    async def get(self, key):
        raise ConnectionError("cache down")

    async def set(self, *args, **kwargs):
        raise ConnectionError("cache down")


async def enable_layers(monkeypatch, *layers):
    """Give every service `caller` builds these layers."""
    from cine_rec_engine.layers import registry as reg

    registry = await reg.build_registry(None, list(layers))
    monkeypatch.setattr(Svc, "layers", registry)
    return registry


def caller(monkeypatch):
    async def semantic(*_args, **_kwargs):
        return {}

    async def synced(*_args, **_kwargs):
        return None

    async def register_vector(_conn):
        return None

    _patch_everywhere(monkeypatch, "semantic_similarity_by_key", semantic)
    _patch_everywhere(monkeypatch, "ensure_seeds_synced", synced)
    monkeypatch.setattr("pgvector.asyncpg.register_vector", register_vector)
    monkeypatch.setattr(cache_mod, "_client", None)
    monkeypatch.setattr(cache_mod, "_redis_cache", None)
    monkeypatch.setattr(cache_mod, "_client_checked", True)
    queries._KNN_DISABLED.clear()
    vector_status.reset()
    queries._CINEMATIC_KEYED.clear()
    metrics.reset()

    def call(cache, tmdb_id=27205, **kwargs):
        import snapshot_harness as h

        call.catalog = h.FakeCatalog()
        monkeypatch.setattr(cache_mod, "_fallback", cache)
        return fs.find_similar(Svc(h.FakePool(call.catalog)), tmdb_id, limit=20, **kwargs)

    return call
