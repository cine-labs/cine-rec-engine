"""A session filter that cannot be read is an error, not a filter that
passed everything: who asked for "no horror" must not get horror."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import pipeline_harness
import snapshot_harness as h
from cine_rec_engine import cache as cache_mod
from cine_rec_engine import queries
from cine_rec_engine.serve import create_app

NO_HORROR = {"exclude_genre_ids": [27]}


class _Down:
    def acquire(self):
        raise ConnectionError("password=hunter2 refused")


async def test_the_filter_raises_and_keeps_the_cause():
    rows = [{"id": 1, "media_type": "movie"}]
    with pytest.raises(queries.FilterUnavailable) as e:
        await queries.apply_recall_filters(_Down(), rows, NO_HORROR)
    assert isinstance(e.value, RuntimeError)
    assert isinstance(e.value.__cause__, ConnectionError)
    # nothing to filter, or nothing to filter by: no read, no error
    assert await queries.apply_recall_filters(_Down(), rows, {}) == rows
    assert await queries.apply_recall_filters(_Down(), [], NO_HORROR) == []


@pytest.mark.parametrize("fetch", [
    lambda pool, f: queries.generate_popular_candidates(pool, 5, filters=f),
    lambda pool, f: queries.generate_hidden_gems(pool, 5, filters=f),
    lambda pool, f: queries.generate_trending_genre(pool, 18, 5, filters=f),
])
async def test_the_filtered_rows_raise_too_and_the_plain_ones_degrade(fetch):
    class Broken:
        def acquire(self):
            return h._Acquire(self)

        async def fetch(self, *_args):
            raise ConnectionError("gone")

    for pool in (_Down(), Broken()):
        with pytest.raises(queries.FilterUnavailable):
            await fetch(pool, {"year_min": 1990})
        assert await fetch(pool, None) == []


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.delenv("CINE_REC_API_KEYS", raising=False)
    pipeline_harness.caller(monkeypatch)
    monkeypatch.setattr(cache_mod, "_fallback", cache_mod._TTLCache())
    catalog = h.FakeCatalog()
    catalog.fail = {"filter_movies", "filter_tv"}
    svc = pipeline_harness.Svc(h.FakePool(catalog))
    with TestClient(create_app(service=svc)) as c:
        yield c


@pytest.mark.parametrize("path, params", [
    ("/v1/similar", {"seed": "27205"}),
    ("/v1/page", {"rows": "because:27205:movie"}),
])
def test_http_answers_503_and_only_when_filters_were_asked_for(client, path, params):
    refused = client.get(path, params={**params, "exclude_genres": "27"})
    assert refused.status_code == 503
    assert refused.json() == {"detail": "the session filters cannot be applied right now"}

    assert client.get(path, params=params).status_code == 200


def test_by_text_with_a_year_answers_503(client, monkeypatch):
    client.app.state.service.pool = _Down()
    answer = client.get("/v1/by-text", params={"q": "a heist", "year_min": 1990})
    assert answer.status_code == 503
    assert "hunter2" not in answer.text


# --- the candidates that come from outside the recall channels --------------


def _titles(*names) -> list:
    catalog = h.FakeCatalog()
    return [dict(catalog._row(k), via="text") for k, t in h.TITLES.items() if t["title"] in names]


@pytest.fixture()
def engine(monkeypatch):
    pipeline_harness.caller(monkeypatch)
    monkeypatch.setattr(cache_mod, "_fallback", cache_mod._TTLCache())
    catalog = h.FakeCatalog()
    svc = pipeline_harness.Svc(h.FakePool(catalog))
    svc.catalog = catalog
    return svc


async def _found(engine, filters, **kwargs) -> set:
    engine.catalog.filters = filters
    rows = await engine.find_similar(27205, filters=filters, **kwargs)
    return {r["title"] for r in rows}


@pytest.mark.parametrize("lazy", [False, True])
async def test_outside_candidates_pass_the_session_filters(engine, lazy):
    """By the caller's list or its factory: /by-text and the user-vector
    recall bring titles this way."""
    extras = _titles("Titan's Assault", "Black Repertoire")  # both are dramas
    dramas = {t["title"] for t in h.TITLES.values() if 18 in t["genre_ids"]}
    assert len(extras) == 2

    async def factory():
        return extras

    given = {"extra_factory": factory} if lazy else {"extra_candidates": extras}
    plain = {r["title"] for r in await engine.find_similar(27205, **given)}
    assert {r["title"] for r in extras} <= plain  # without filters they are in the list
    found = await _found(engine, {"exclude_genre_ids": [18]}, **given)
    assert found and not found & dramas


async def test_a_filter_that_empties_the_recall_leaves_the_outside_candidates(engine, monkeypatch):
    from cine_rec_engine.similar import enrich

    async def only_outside(_pool, rows, _filters):
        return [r for r in rows if r.get("via") == "text"]

    monkeypatch.setattr(enrich, "apply_recall_filters", only_outside)
    extras = _titles("Black Repertoire")  # a series: the movie seed does not recall it
    found = await _found(engine, {"year_min": 1990}, extra_candidates=extras)
    assert found == {"Black Repertoire"}


async def test_the_page_rows_read_every_filter():
    """Genres and runtime too, not only the years; a series has no runtime."""
    asked: list = []

    class Spy:
        def acquire(self):
            return h._Acquire(self)

        async def fetch(self, sql, *args):
            asked.append((sql, args))
            return []

    await queries.generate_popular_candidates(Spy(), 5, filters={
        "genre_ids": [18], "exclude_genre_ids": [27], "max_runtime": 100, "year_min": 1990})
    (movies, movie_args), (series, series_args) = asked
    for sql, args in ((movies, movie_args), (series, series_args)):
        assert "NOT EXISTS" in sql and [18] in args and [27] in args and 1990 in args
    assert "runtime <=" in movies and 100 in movie_args
    assert "runtime" not in series and 100 not in series_args
