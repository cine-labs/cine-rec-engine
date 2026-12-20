"""The orchestrator: which stages run, in what order, on which path — and
that every one of them is timed into /metrics.

What the stages compute is under the recorded snapshots; this is about
the wiring between them. The catalog is the snapshot harness's."""

from __future__ import annotations

import pytest

import snapshot_harness as h
from test_find_similar_snapshot import _patch_everywhere
from cine_rec_engine import cache as cache_mod
from cine_rec_engine import find_similar as fs
from cine_rec_engine import metrics, queries
from cine_rec_engine.config import SYNC_MODE
from cine_rec_engine.service import RecommendationService

COMPUTE = ["resolve", "cache_lookup", "load_seeds", "recall", "prefilter", "enrich",
           "score", "rerank", "cache_store", "personalize"]
HIT = ["resolve", "cache_lookup", "personalize"]


class _Svc(RecommendationService):
    def __init__(self, pool) -> None:
        self.pool = pool


class _NoCache:
    def __init__(self) -> None:
        self.writes: list = []

    async def get(self, key):
        return None

    async def set(self, key, value, ttl=None):
        self.writes.append(key)


class _BrokenCache:
    async def get(self, key):
        raise ConnectionError("cache down")

    async def set(self, *args, **kwargs):
        raise ConnectionError("cache down")


def _ran() -> list:
    """The stages that ran, in the order they were first seen."""
    return list(metrics.snapshot()["stages"])


@pytest.fixture()
async def run(monkeypatch):
    """find_similar over the fake catalog, with the optional I/O doubled.
    The caller picks the cache."""
    async def semantic(*_args, **_kwargs):
        return {}

    async def synced(*_args, **_kwargs):
        return None

    async def register_vector(_conn):
        return None

    _patch_everywhere(monkeypatch, "semantic_overview_similarity_batch", semantic)
    _patch_everywhere(monkeypatch, "ensure_seeds_synced", synced)
    monkeypatch.setattr("pgvector.asyncpg.register_vector", register_vector)
    monkeypatch.setattr(cache_mod, "_client", None)
    monkeypatch.setattr(cache_mod, "_redis_cache", None)
    monkeypatch.setattr(cache_mod, "_client_checked", True)
    queries._KNN_DISABLED.clear()
    queries._CINEMATIC_KEYED.clear()
    metrics.reset()

    def call(cache, tmdb_id=27205, **kwargs):
        call.catalog = h.FakeCatalog()
        monkeypatch.setattr(cache_mod, "_fallback", cache)
        return fs.find_similar(_Svc(h.FakePool(call.catalog)), tmdb_id, limit=20, **kwargs)

    return call


async def test_a_compute_runs_every_stage_once_in_order(run):
    rows = await run(_NoCache())

    assert len(rows) > 0
    assert _ran() == COMPUTE
    assert all(s["count"] == 1 for s in metrics.snapshot()["stages"].values())


async def test_a_hit_runs_three_stages_only(run):
    cache = cache_mod._TTLCache()
    await run(cache)

    metrics.reset()
    rows = await run(cache)

    assert len(rows) > 0
    assert _ran() == HIT
    assert metrics.snapshot()["cache"]["hit"] == 1
    assert metrics.snapshot()["cache"]["store"] == 0


async def test_an_unknown_seed_stops_after_the_seeds_are_loaded(run):
    assert await run(_NoCache(), 424242) == []

    assert _ran() == COMPUTE[:3]


async def test_a_cache_that_fails_costs_a_compute_not_a_request(run):
    rows = await run(_BrokenCache())

    assert len(rows) > 0
    assert _ran() == COMPUTE
    assert metrics.snapshot()["cache"]["hit_rate"] is None  # a failed read is neither


async def test_without_a_cache_the_two_cache_stages_do_not_run(run, monkeypatch):
    async def no_cache():
        return None

    monkeypatch.setattr(fs, "_get_cache", no_cache)

    await run(_NoCache())

    assert _ran() == [s for s in COMPUTE if s != "cache_lookup" and s != "cache_store"]


async def test_the_sync_is_reached_through_the_seam(run, monkeypatch):
    asked: list = []

    async def dispatch(pool, seeds, mode):
        asked.append((seeds, mode))

    monkeypatch.setattr(fs, "_dispatch_seed_sync", dispatch)

    await run(_NoCache())

    assert asked == [([(27205, "movie")], SYNC_MODE)]


async def test_the_stage_timings_reach_the_prometheus_text(run):
    await run(_NoCache())

    text = metrics.render_prometheus()
    assert 'cine_rec_stage_runs_total{stage="score"} 1' in text
    assert 'cine_rec_stage_ms_sum{stage="score"}' in text


async def test_a_stage_that_raises_is_timed_and_the_error_propagates(run, monkeypatch):
    import cine_rec_engine.similar.pipeline as pipeline

    def down(_st):
        raise RuntimeError("stage down")

    monkeypatch.setattr(pipeline, "score_candidates", down)

    with pytest.raises(RuntimeError, match="stage down"):
        await run(_NoCache())
    assert "score" in metrics.snapshot()["stages"]
    assert "rerank" not in metrics.snapshot()["stages"]


async def test_bad_input_is_rejected_before_any_query_runs(run):
    with pytest.raises(ValueError, match="sync_mode"):
        await run(_NoCache(), 27205, sync_mode="sometimes")

    assert _ran() == ["resolve"]
    assert run.catalog.log == []
