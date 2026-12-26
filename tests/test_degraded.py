"""What a failure on the way does to an answer: a failure that may pass is
a warning, a `degraded` answer and a minute in the cache; a vector input
that is not installed is one warning and a line in /health and /metrics.
A page row (/v1/page) and /by-text say the same of their own reads.
"""

from __future__ import annotations

import sys
from types import SimpleNamespace

import asyncpg
import pytest
from fastapi.testclient import TestClient
from loguru import logger

import pipeline_harness
import snapshot_harness as h
from cine_rec_engine import cache as cache_mod
from cine_rec_engine import find_similar as fs
from cine_rec_engine import metrics, queries, text_query, vector_status
from cine_rec_engine.page import compose_page
from cine_rec_engine.serve import create_app
from cine_rec_engine.service import RecommendationService, similar_answer
from cine_rec_engine.similar import enrich, recall
from cine_rec_engine.similar.resolve import build_cache_key, resolve_request
from cine_rec_engine.text_query import by_text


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

    def keys(self) -> list:
        return list(self._data)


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


# --- page rows (/v1/page) ---------------------------------------------------


def _page_row(medium: str = "movie", tmdb_id: int = 5) -> dict:
    """One row with the columns of every direct page row: the discovery
    statement names two of them `id` and `vote_average`."""
    return {"tmdb_id": tmdb_id, "id": tmdb_id, "vote_average": 8.0, "title": "T", "title_en": "T",
            "media_type": medium, "rating": 8.0, "vote_count": 100,
            "popularity": 99.0, "poster_path": None, "release_year": 2001}


class _Lost:
    """A pool whose reads are lost until `up` is set; then every medium
    answers one row. `side` names the only medium that is lost."""

    def __init__(self, side=None) -> None:
        self.side = side
        self.up = False

    def acquire(self):
        return h._Acquire(self)

    async def fetch(self, sql, *_args):
        if (self.side is None or self.side in sql) and not self.up:
            raise ConnectionError("connection lost")
        return [_page_row("tv" if "tmdb_tv" in sql else "movie")]


class _Answers:
    """A pool that answers one row to every read."""

    def acquire(self):
        return h._Acquire(self)

    async def fetch(self, sql, *_args):
        return [_page_row("tv" if "tmdb_tv" in sql else "movie")]


def _row_keys(cache) -> list:
    """The page rows' cache keys (the per-user watched sets share the cache)."""
    return [k for k in cache.keys() if k.startswith("page:row:")]


@pytest.mark.parametrize("rows", ["trending:80", "hidden_gems"])
async def test_a_page_row_whose_read_was_lost_is_shown_degraded_and_not_kept(
        engine, warnings, rows):
    pool = _Lost(side="tmdb_movies")  # the movie side is lost, the series answers
    engine.pool = pool

    short = await compose_page(engine, rows=rows, row_limit=6)
    (row,) = short["rows"]
    assert [t["media_type"] for t in row["titles"]] == ["tv"]  # what was read
    assert short["degraded"] is True
    assert _row_keys(engine.cache) == []  # a row read from a lost database is not kept
    (said,) = warnings  # the query layer's one line
    assert "connection lost" in said

    pool.up = True  # the database is back
    whole = await compose_page(engine, rows=rows, row_limit=6)
    assert whole["degraded"] is False
    assert [t["media_type"] for t in whole["rows"][0]["titles"]] == ["movie", "tv"]
    assert len(_row_keys(engine.cache)) == 1  # and this one is kept


async def test_a_page_row_over_a_missing_table_is_empty_not_degraded(engine, warnings):
    class NoTable:
        def acquire(self):
            return h._Acquire(self)

        async def fetch(self, *_args):
            raise asyncpg.UndefinedTableError('relation "tmdb_movies" does not exist')

    engine.pool = NoTable()
    page = await compose_page(engine, rows="trending:80")
    assert page["rows"] == [] and page["degraded"] is False
    assert warnings == []  # a state of the installation: a debug line


async def test_a_discover_row_whose_read_was_lost_is_degraded_and_not_kept(
        engine, monkeypatch, warnings):
    import cine_rec_engine.user_vector as uv

    async def vector(*_args, **_kwargs):
        return [0.1, 0.2]

    async def top_genres(_pool, _user_id, limit=3, failures=None):
        return [80]

    monkeypatch.setattr(uv, "ensure_user_vector", vector)
    monkeypatch.setattr(queries, "top_user_genre_ids", top_genres)
    pool = _Lost()
    engine.pool = pool

    page = await compose_page(engine, user_id=42, rows="discover")
    assert page["rows"] == [] and page["degraded"] is True
    assert _row_keys(engine.cache) == []
    (said,) = warnings  # the user-context reads that failed say it at debug
    assert "connection lost" in said

    pool.up = True
    page = await compose_page(engine, user_id=42, rows="discover")
    assert page["degraded"] is False and [r["kind"] for r in page["rows"]] == ["discover"]
    assert _row_keys(engine.cache) == ["page:row:discover:u=42:n=12:fl=none"]


async def test_a_user_context_that_could_not_be_read_degrades_the_page(
        engine, monkeypatch, warnings):
    """The rows built on it are shown, but a row read without the user's
    scope must not be kept under the key of a row read with it."""
    import cine_rec_engine.user_vector as uv

    async def lost(*_args, **_kwargs):
        raise ConnectionError("vector store lost")

    async def reports(_pool, _user_id, limit=3, failures=None):
        failures.append(ConnectionError("genre stats lost"))
        return []

    monkeypatch.setattr(uv, "ensure_user_vector", lost)
    monkeypatch.setattr(queries, "top_user_genre_ids", reports)
    engine.pool = _Answers()

    page = await compose_page(engine, user_id=42, rows="hidden_gems,discover")
    assert [r["kind"] for r in page["rows"]] == ["hidden_gems"]
    assert page["degraded"] is True
    assert _row_keys(engine.cache) == []
    assert warnings == ["page: user vector for 42 failed: ConnectionError('vector store lost')"]

    page = await compose_page(engine, user_id=42, rows="trending:80")
    assert [r["kind"] for r in page["rows"]] == ["trending"]  # not built on the context
    assert _row_keys(engine.cache) == ["page:row:trend:g=80:n=12:fl=none"]  # so it is kept


# --- /by-text ---------------------------------------------------------------


class _TextService:
    """A stand-in engine: similar_answer asks it through find_similar and
    never calls its lists degraded."""

    pool = object()

    async def find_similar(self, seeds, **kwargs):
        return [{"tmdb_id": 1, "media_type": "movie", "title": "A"}]


@pytest.fixture()
def encoder(monkeypatch):
    """Set the encoder the process is configured with (None: none)."""
    def configure(fn) -> None:
        if fn is None:
            monkeypatch.delenv("CINE_REC_ENCODER", raising=False)
        else:
            monkeypatch.setenv("CINE_REC_ENCODER", "fake_enc:encode")
            monkeypatch.setitem(sys.modules, "fake_enc", SimpleNamespace(encode=fn))
        text_query._encoder_cache.clear()

    yield configure
    text_query._encoder_cache.clear()


async def test_an_encoder_that_fails_degrades_by_text_and_still_answers(
        encoder, monkeypatch, warnings):
    def broken(_text):
        raise RuntimeError("encoder down")

    encoder(broken)

    async def popular(pool, limit=120, filters=None, failures=None):
        return [{"tmdb_id": 1, "via": "text"}]

    monkeypatch.setattr(queries, "generate_popular_candidates", popular)
    out = await by_text(_TextService(), "a heist")
    assert out["results"] and out["vector_used"] is False
    assert out["degraded"] is True
    (said,) = warnings
    assert "encoder down" in said


async def test_a_failed_vector_recall_degrades_by_text(encoder, monkeypatch, warnings):
    encoder(lambda text: [0.1, 0.2])
    monkeypatch.setattr(queries, "generate_user_vector_candidates", _boom)

    async def popular(pool, limit=120, filters=None, failures=None):
        return [{"tmdb_id": 1, "via": "text"}]

    monkeypatch.setattr(queries, "generate_popular_candidates", popular)
    out = await by_text(_TextService(), "a heist")
    assert out["results"] and out["degraded"] is True
    assert "connection lost" in warnings[0]


async def test_a_popular_recall_that_was_lost_degrades_by_text(encoder, warnings):
    encoder(None)
    svc = _TextService()
    svc.pool = _Lost()
    out = await by_text(svc, "a heist")
    assert out["results"] and out["degraded"] is True
    assert len(warnings) == 2 and all("connection lost" in w for w in warnings)  # a side each


@pytest.mark.parametrize("recall", ["no encoder", "no embedding column"])
async def test_what_is_not_installed_does_not_degrade_by_text(
        encoder, monkeypatch, warnings, recall):
    async def popular(pool, limit=120, filters=None, failures=None):
        return [{"tmdb_id": 1, "via": "text"}]

    monkeypatch.setattr(queries, "generate_popular_candidates", popular)
    if recall == "no encoder":
        encoder(None)
    else:
        encoder(lambda text: [0.1, 0.2])

        async def no_column(pool, uvec, limit=60, emb_column=None):
            return []  # what the recall answers without the column

        monkeypatch.setattr(queries, "generate_user_vector_candidates", no_column)

    out = await by_text(_TextService(), "a heist")
    assert out["results"] and out["degraded"] is False
    assert warnings == []


# --- the cache key ----------------------------------------------------------


def test_the_cache_key_carries_the_new_format_version():
    key = build_cache_key(pipeline_harness.Svc(None), resolve_request(27205, limit=20))
    assert key.endswith(":v=6")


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
