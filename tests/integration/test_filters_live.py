"""Session filters over the demo catalog: whatever brings a title, a title
the filters exclude is not in the answer."""

from __future__ import annotations

import pytest

from cine_rec_engine import find_similar as fs
from cine_rec_engine import queries
from cine_rec_engine.text_query import by_text

pytestmark = pytest.mark.integration

FILTERS = {"exclude_genre_ids": [18], "max_runtime": 130, "year_min": 1990}


@pytest.fixture()
async def env(integration_env, monkeypatch):
    async def no_cache():
        return None

    monkeypatch.setattr(fs, "_get_cache", no_cache)
    return integration_env


async def _excluded(pool, rows) -> list:
    """The rows that FILTERS should have kept out, by the tables."""
    movies = [r["tmdb_id"] for r in rows if r["media_type"] == "movie"]
    series = [r["tmdb_id"] for r in rows if r["media_type"] == "tv"]
    return [*await pool.fetch(
        "SELECT title FROM tmdb_movies m WHERE id = ANY($1::bigint[]) AND (runtime > 130"
        " OR release_date < '1990-01-01' OR EXISTS (SELECT 1 FROM tmdb_movie_genres_map g"
        " WHERE g.movie_id = m.id AND g.genre_id = 18))", movies),
        *await pool.fetch(
        "SELECT name FROM tmdb_tv t WHERE id = ANY($1::bigint[]) AND ("
        " first_air_date < '1990-01-01' OR EXISTS (SELECT 1 FROM tmdb_tv_genres_map g"
        " WHERE g.tv_id = t.id AND g.genre_id = 18))", series)]


async def test_by_text_answers_only_what_passes_the_filters(env):
    plain = await by_text(env["service"], "a heist in a city", limit=40)
    assert await _excluded(env["pool"], plain["results"])  # there is something to exclude

    answer = await by_text(env["service"], "a heist in a city", limit=40, filters=FILTERS)
    assert answer["results"]
    assert await _excluded(env["pool"], answer["results"]) == []


async def test_the_page_rows_read_the_genres_and_the_runtime(env):
    pool = env["pool"]
    for rows in (await queries.generate_hidden_gems(pool, 30, filters=FILTERS),
                 await queries.generate_popular_candidates(pool, 60, filters=FILTERS)):
        assert rows
        assert await _excluded(pool, rows) == []
