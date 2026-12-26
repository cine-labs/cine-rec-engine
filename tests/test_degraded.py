"""What a failure on the way does to an answer: a failure that may pass is
a warning, a `degraded` answer and a minute in the cache; a vector input
that is not installed is one warning and a line in /health and /metrics.
"""

from __future__ import annotations

import asyncpg
import pytest
from fastapi.testclient import TestClient
from loguru import logger

import pipeline_harness
import snapshot_harness as h
from cine_rec_engine import cache as cache_mod
from cine_rec_engine import find_similar as fs
from cine_rec_engine import metrics, queries, vector_status
from cine_rec_engine.serve import create_app
from cine_rec_engine.service import RecommendationService, similar_answer
from cine_rec_engine.similar import enrich, recall


@pytest.fixture()
def warnings():
    seen: list = []
    sink = logger.add(lambda m: seen.append(m.record["message"]), level="WARNING")
    yield seen
    logger.remove(sink)


@pytest.fixture(autouse=True)
def _clean():
    vector_status.reset()
    queries._KNN_DISABLED.clear()
    yield
    vector_status.reset()
    queries._KNN_DISABLED.clear()


class _Cache(cache_mod._TTLCache):
    def __init__(self) -> None:
        super().__init__()
        self.ttls: list = []

    async def set(self, key, value, ttl=None):
        self.ttls.append(ttl)
        await super().set(key, value, ttl=ttl)


@pytest.fixture()
def engine(monkeypatch):
    """A service over the fake catalog, and the switch that breaks a part."""
    pipeline_harness.caller(monkeypatch)
    cache = _Cache()
    monkeypatch.setattr(cache_mod, "_fallback", cache)
    svc = pipeline_harness.Svc(h.FakePool(h.FakeCatalog()))
    svc.cache = cache
    return svc


async def _boom(*_args, **_kwargs):
    raise ConnectionError("connection lost")


async def test_a_sound_answer_is_not_degraded_and_kept_an_hour(engine, warnings):
    answer = await engine.find_similar_detailed(27205, limit=20)

    assert answer.results and answer.degraded is False
    assert engine.cache.ttls == [engine.CACHE_TTL]
    assert warnings == []


@pytest.mark.parametrize("module, name, says", [
    (recall, "generate_knn_candidates", "KNN recall failed for 2 of 2 seeds"),
    (recall, "generate_candidates", "genre recall failed for 2 of 2 seeds"),
    (enrich, "semantic_similarity_by_key", "the overview cosine failed"),
])
async def test_a_failed_part_degrades_the_answer_and_its_cache_entry(
        engine, monkeypatch, warnings, module, name, says):
    monkeypatch.setattr(module, name, _boom)

    first = await engine.find_similar_detailed([27205, 133], limit=20)
    hit = await engine.find_similar_detailed([27205, 133], limit=20)

    assert first.results and first.degraded
    assert hit.degraded and hit.results == first.results  # the entry says so too
    assert engine.cache.ttls == [60]
    said, = warnings  # one line a part, whatever the number of seeds, and none on the hit
    assert says in said and "connection lost" in said


async def test_a_failed_outside_channel_degrades_the_answer(engine, warnings):
    answer = await engine.find_similar_detailed(27205, limit=20, extra_factory=_boom)
    assert answer.results and answer.degraded
    assert "outside candidates" in warnings[0]


async def test_every_channel_down_is_an_empty_degraded_answer(engine, monkeypatch):
    for name in ("generate_candidates", "generate_knn_candidates",
                 "generate_tmdb_rec_candidates", "generate_tmdb_rec_candidates_batch",
                 "generate_director_candidates", "generate_director_candidates_batch"):
        monkeypatch.setattr(recall, name, _boom)
    assert await engine.find_similar_detailed(27205) == ([], True)
    assert engine.cache.ttls == []


async def test_a_batch_that_its_fallback_repairs_is_not_degraded(engine, monkeypatch):
    monkeypatch.setattr(recall, "generate_tmdb_rec_candidates_batch", _boom)
    assert not (await engine.find_similar_detailed(27205, limit=20)).degraded


async def test_find_similar_still_returns_the_list(engine, monkeypatch):
    monkeypatch.setattr(recall, "generate_knn_candidates", _boom)
    rows = await engine.find_similar(27205, limit=20)
    assert isinstance(rows, list)
    assert rows == (await fs.find_similar_detailed(engine, 27205, limit=20)).results


# --- not installed ----------------------------------------------------------


class _Raises:
    """A pool whose vector statements raise what a database without the
    column does."""

    def __init__(self, error) -> None:
        self.error = error

    def acquire(self):
        return h._Acquire(self)

    async def execute(self, *_args):
        return "SET"

    async def fetch(self, *_args):
        raise self.error


async def test_a_missing_column_is_one_warning_and_no_failure(engine, warnings):
    pool = _Raises(asyncpg.UndefinedColumnError("column e5 does not exist"))

    for _ in range(3):
        assert await queries.generate_knn_candidates(pool, 1, "movie", emb_column="e5") == []

    assert vector_status.off() == {"e5": "column e5 does not exist"}
    assert [w for w in warnings if "e5" in w] == [
        "vector search is off for e5: column e5 does not exist"]


async def test_a_missing_extension_is_off_until_it_is_there(engine, monkeypatch, warnings):
    async def missing(_conn):
        raise ValueError("unknown type: public.vector")

    async def there(_conn):
        return None

    monkeypatch.setattr("pgvector.asyncpg.register_vector", missing)
    answer = await engine.find_similar_detailed(27205, limit=20)
    assert answer.results and not answer.degraded
    assert vector_status.off() == {"pgvector": "unknown type: public.vector"}
    assert len(warnings) == 1

    monkeypatch.setattr("pgvector.asyncpg.register_vector", there)
    await engine.find_similar_detailed(133, limit=20)
    assert vector_status.off() == {}


async def test_a_lost_connection_is_a_failure_not_a_missing_extension(engine, monkeypatch):
    monkeypatch.setattr("pgvector.asyncpg.register_vector", _boom)
    assert (await engine.find_similar_detailed(27205, limit=20)).degraded
    assert vector_status.off() == {}


def test_metrics_show_what_is_off():
    assert "cine_rec_vectors_off" not in metrics.render_prometheus()
    vector_status.switch_off("e5", "missing")
    assert 'cine_rec_vectors_off{column="e5"} 1' in metrics.render_prometheus()


# --- over HTTP --------------------------------------------------------------


class _Pool(h.FakePool):
    async def fetchval(self, *_args):
        return 1


@pytest.fixture()
def client(engine, monkeypatch):
    monkeypatch.delenv("CINE_REC_API_KEYS", raising=False)
    engine.pool = _Pool(h.FakeCatalog())
    with TestClient(create_app(service=engine)) as c:
        yield c


def test_the_answers_say_whether_they_are_degraded(client, monkeypatch):
    assert client.get("/v1/similar", params={"seed": "27205"}).json()["degraded"] is False
    page = client.get("/v1/page", params={"rows": "because:133:movie"}).json()
    assert page["rows"] and page["degraded"] is False

    monkeypatch.setattr(recall, "generate_knn_candidates", _boom)
    assert client.get("/v1/similar", params={"seed": "133"}).json()["degraded"] is True
    page = client.get("/v1/page", params={"rows": "because:1485:movie"}).json()
    assert page["rows"] and page["degraded"] is True


def test_health_names_what_is_off_and_stays_ok(client):
    assert client.get("/health").json()["vectors_off"] == {}
    vector_status.switch_off("e5", "missing")
    answer = client.get("/health")
    assert answer.status_code == 200 and answer.json()["vectors_off"] == {"e5": "missing"}


async def test_an_engine_with_its_own_find_similar_is_asked_through_it():
    class Wrapped(RecommendationService):
        async def find_similar(self, tmdb_id, **kwargs):
            return [{"tmdb_id": tmdb_id, **kwargs}]

    class StandIn:
        async def find_similar(self, tmdb_id, **kwargs):
            return ["stand-in"]

    assert await similar_answer(Wrapped(), 5, limit=1) == ([{"tmdb_id": 5, "limit": 1}], False)
    assert await similar_answer(StandIn(), 5) == (["stand-in"], False)
