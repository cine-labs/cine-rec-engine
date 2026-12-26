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
