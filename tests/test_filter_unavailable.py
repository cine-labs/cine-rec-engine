"""A session filter that cannot be read is an error, not a filter that
passed everything: who asked for "no horror" must not get horror. And a
filter reaches every row of /v1/page, top_picks included."""

from __future__ import annotations

import asyncio

import asyncpg
import pytest
from fastapi.testclient import TestClient

import pipeline_harness
import snapshot_harness as h
from cine_rec_engine import cache as cache_mod
from cine_rec_engine import queries, recommend
from cine_rec_engine import service as service_mod
from cine_rec_engine import user_vector as uv
from cine_rec_engine.page import compose_page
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


async def test_a_row_without_a_medium_is_a_movie_for_the_filters_too():
    """A row without media_type is a movie everywhere else in the engine;
    `(id, None)` in the eligibility set dropped it however eligible."""

    class Eligible:
        """Only the movie statement answers: 7 is eligible as a movie."""

        def acquire(self):
            return h._Acquire(self)

        async def fetch(self, sql, *_args):
            return [{"id": 7}] if "tmdb_movies" in sql else []

    rows = [{"id": 7, "via": "text"}, {"id": 7, "media_type": "tv", "via": "text"}]
    assert await queries.apply_recall_filters(Eligible(), rows, NO_HORROR) == [rows[0]]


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


@pytest.mark.parametrize("fetch", [
    lambda pool, f: queries.generate_popular_candidates(pool, 5, filters=f),
    lambda pool, f: queries.generate_trending_genre(pool, 18, 5, filters=f),
])
async def test_a_medium_that_is_not_installed_does_not_refuse_the_filters(fetch):
    """A catalog of movies only: the filtered movies, and no 503 for good."""
    class MoviesOnly:
        def acquire(self):
            return h._Acquire(self)

        async def fetch(self, sql, *_args):
            if "tmdb_tv" in sql:
                raise asyncpg.UndefinedTableError('relation "tmdb_tv" does not exist')
            return [{"tmdb_id": 5, "media_type": "movie"}]

    rows = await fetch(MoviesOnly(), {"year_min": 1990})
    assert [(r["tmdb_id"], r["media_type"]) for r in rows] == [(5, "movie")]


async def test_by_text_reads_filters_in_every_form_find_similar_does(monkeypatch):
    from cine_rec_engine.text_query import by_text

    asked: list = []

    async def popular(pool, limit=120, filters=None, failures=None):
        asked.append(filters)
        return []

    class StandIn:
        pool = None

        async def find_similar(self, _seeds, **_kwargs):
            return []

    monkeypatch.setattr(queries, "generate_popular_candidates", popular)
    await by_text(StandIn(), "a heist", filters={"genre_ids": "28,12"})
    assert asked[0]["genre_ids"] == [12, 28]


async def test_the_page_rows_say_what_failed_on_the_way():
    """A lost connection is reported; a missing table is not — it is the
    installation, and the empty answer is the documented degrade."""

    class NoTable:
        def acquire(self):
            return h._Acquire(self)

        async def fetch(self, *_args):
            raise asyncpg.UndefinedTableError('relation "tmdb_movies" does not exist')

    class Lost(NoTable):
        async def fetch(self, *_args):
            raise ConnectionError("gone")

    for fetch in (queries.generate_popular_candidates, queries.generate_hidden_gems,
                  queries.generate_trending_genre):
        failures: list = []
        assert await fetch(Lost(), 5, failures=failures) == []
        assert [type(e) for e in failures] == [ConnectionError, ConnectionError]

        failures = []
        assert await fetch(NoTable(), 5, failures=failures) == []
        assert failures == []


async def test_the_top_user_genres_say_what_failed_on_the_way():
    class Lost:
        async def fetch(self, *_args):
            raise ConnectionError("gone")

    failures: list = []
    assert await queries.top_user_genre_ids(Lost(), 7, failures=failures) == []
    assert [type(e) for e in failures] == [ConnectionError]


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


# --- the discover row reads them inside its statement ------------------------

# The discovery statement as it reads without filters: the filters join
# it from inside, before the LIMIT, and may not move a character otherwise.
WITHOUT_FILTERS = """
    SELECT * FROM (
        SELECT m.id, m.title, m.title AS title_en, 'movie'::text AS media_type,
               m.overview, m.overview AS overview_en,
               m.vote_average::float, m.vote_count::int,
               m.popularity::float, m.poster_path, m.collection_id,
               EXTRACT(YEAR FROM m.release_date)::int AS release_year,
               1 - (m.embedding <=> $1) AS knn_similarity
        FROM tmdb_movies m
        WHERE m.embedding IS NOT NULL AND m.vote_average >= 5.5
          AND NOT EXISTS (SELECT 1 FROM tmdb_movie_genres_map g
                          WHERE g.movie_id = m.id AND g.genre_id = ANY($2))
        UNION ALL
        SELECT t.id, t.name, t.name AS title_en, 'tv'::text,
               t.overview, t.overview,
               t.vote_average::float, t.vote_count::int,
               t.popularity::float, t.poster_path, NULL::bigint,
               EXTRACT(YEAR FROM t.first_air_date)::int,
               1 - (t.embedding <=> $1)
        FROM tmdb_tv t
        WHERE t.embedding IS NOT NULL AND t.vote_average >= 5.5
          AND NOT EXISTS (SELECT 1 FROM tmdb_tv_genres_map g
                          WHERE g.tv_id = t.id AND g.genre_id = ANY($2))
    ) d
    ORDER BY d.knn_similarity DESC, d.id ASC
    LIMIT $3
"""


class _Spy:
    """A pool that keeps every statement it was asked, and answers none."""

    def __init__(self) -> None:
        self.asked: list = []

    def acquire(self):
        return h._Acquire(self)

    async def fetch(self, sql, *args):
        self.asked.append((sql, args))
        return []


@pytest.fixture()
def codec(monkeypatch):
    """pgvector's codec registers on every connection."""
    monkeypatch.setattr("pgvector.asyncpg.register_vector", lambda _conn: asyncio.sleep(0))


async def test_the_discovery_row_without_filters_is_the_statement_it_always_was(codec):
    spy = _Spy()
    await queries.generate_discovery_candidates(spy, [0.1, 0.2], [80], 10)
    assert spy.asked == [(WITHOUT_FILTERS, ([0.1, 0.2], [80], 10))]


async def test_the_discovery_row_reads_the_filters_for_both_media(codec):
    spy = _Spy()
    await queries.generate_discovery_candidates(spy, [0.1, 0.2], [80], 10, filters={
        "year_min": 1990, "genre_ids": [18], "exclude_genre_ids": [27], "max_runtime": 100})
    ((sql, args),) = spy.asked
    movies, _, series = sql.partition("UNION ALL")
    # each arm's WHERE carries its own clauses, numbered into the one
    # parameter list: the clusters, then the movie filters, then the
    # series', then the limit
    assert "EXTRACT(YEAR FROM m.release_date) >= $3" in movies
    assert "g.movie_id = m.id AND g.genre_id = ANY($4))" in movies
    assert ("NOT EXISTS (SELECT 1 FROM tmdb_movie_genres_map g WHERE g.movie_id = m.id "
            "AND g.genre_id = ANY($5))") in movies
    assert "m.runtime <= $6" in movies
    assert "EXTRACT(YEAR FROM t.first_air_date) >= $7" in series
    assert "g.tv_id = t.id AND g.genre_id = ANY($8))" in series
    assert ("NOT EXISTS (SELECT 1 FROM tmdb_tv_genres_map g WHERE g.tv_id = t.id "
            "AND g.genre_id = ANY($9))") in series
    assert "runtime" not in series  # a series has no runtime
    assert sql.endswith("LIMIT $10\n")
    assert args == ([0.1, 0.2], [80], 1990, [18], [27], 100, 1990, [18], [27], 10)


async def test_the_discovery_row_refuses_rather_than_skip_the_filters(codec):
    class Lost:
        def acquire(self):
            return h._Acquire(self)

        async def fetch(self, *_args):
            raise ConnectionError("gone")

    for pool in (_Down(), Lost()):
        with pytest.raises(queries.FilterUnavailable) as e:
            await queries.generate_discovery_candidates(pool, [0.1], [80], filters=NO_HORROR)
        assert isinstance(e.value.__cause__, ConnectionError)
        assert await queries.generate_discovery_candidates(pool, [0.1], [80]) == []

    failures: list = []
    assert await queries.generate_discovery_candidates(Lost(), [0.1], [80], failures=failures) == []
    assert [type(e) for e in failures] == [ConnectionError]


async def test_a_discovery_over_a_missing_table_is_empty_and_no_failure(codec):
    class NoTable:
        def acquire(self):
            return h._Acquire(self)

        async def fetch(self, *_args):
            raise asyncpg.UndefinedTableError('relation "tmdb_movies" does not exist')

    failures: list = []
    found = await queries.generate_discovery_candidates(
        NoTable(), [0.1], [80], failures=failures)
    assert found == [] and failures == []
    # with filters too: an empty row holds nothing they leave out, and a
    # 503 would refuse the whole page for good on such an installation
    assert await queries.generate_discovery_candidates(
        NoTable(), [0.1], [80], filters=NO_HORROR) == []


# --- top_picks: the filters go through recommend_for_user -------------------


async def test_recommend_for_user_hands_the_filters_to_find_similar(monkeypatch):
    async def seeds(pool, user_id, limit=20):
        return [(27205, "movie", 1.0)]

    async def no_vector(*_args, **_kwargs):
        return None

    async def no_watchlist(pool, sql, *args):
        return []

    asked: list = []

    async def answer(svc, seeds_, **kwargs):
        asked.append(kwargs)
        return [], False

    monkeypatch.setattr(uv, "top_weighted_seeds", seeds)
    monkeypatch.setattr(uv, "ensure_user_vector", no_vector)
    monkeypatch.setattr(recommend.db, "fetch", no_watchlist)
    monkeypatch.setattr(service_mod, "similar_answer", answer)

    svc = pipeline_harness.Svc(None)
    await recommend.recommend_for_user(svc, 42, filters=NO_HORROR)
    assert asked[0]["filters"] is NO_HORROR
    await svc.recommend_for_user(42, filters=NO_HORROR)  # the service method threads it
    assert asked[1]["filters"] is NO_HORROR


async def test_top_picks_is_asked_with_the_filters_only_when_there_are_any(
        engine, monkeypatch):
    asked: list = []

    async def spy(user_id, **kwargs):  # set on the instance: not bound
        asked.append(kwargs)
        return {"results": [], "degraded": False}

    monkeypatch.setattr(engine, "recommend_for_user", spy)
    monkeypatch.setattr(engine, "_merged_exclusions", lambda *a: asyncio.sleep(0, result=set()))
    monkeypatch.setattr(uv, "ensure_user_vector", lambda *a, **k: asyncio.sleep(0, result=None))
    monkeypatch.setattr(queries, "top_user_genre_ids", lambda *a, **k: asyncio.sleep(0, result=[]))

    await compose_page(engine, user_id=42, rows="top_picks", filters=NO_HORROR)
    await compose_page(engine, user_id=42, rows="top_picks")
    assert asked[0]["filters"] is NO_HORROR
    assert "filters" not in asked[1]  # an engine without the parameter keeps working


async def test_the_discover_cache_key_follows_the_filters(engine, monkeypatch):
    async def vector(*_args, **_kwargs):
        return [0.1, 0.2]

    async def top_genres(_pool, _user_id, limit=3, failures=None):
        return [80]

    async def discovery(pool, uvec, exclude_ids, limit=60, emb_column=None,
                        filters=None, failures=None):
        return [{"tmdb_id": 777, "media_type": "movie", "title": "Far Out"}]

    monkeypatch.setattr(uv, "ensure_user_vector", vector)
    monkeypatch.setattr(queries, "top_user_genre_ids", top_genres)
    monkeypatch.setattr(queries, "generate_discovery_candidates", discovery)

    await compose_page(engine, user_id=42, rows="discover")
    await compose_page(engine, user_id=42, rows="discover", filters={"year_min": 1990})
    cache = cache_mod._fallback
    row = [{"tmdb_id": 777, "media_type": "movie", "title": "Far Out"}]
    assert await cache.get("page:row:discover:u=42:n=12:fl=none") == row
    assert await cache.get("page:row:discover:u=42:n=12:fl=ym=1990") == row
    assert await cache.get("page:row:discover:u=42:n=12") is None  # the key without them
