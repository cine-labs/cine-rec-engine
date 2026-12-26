"""Session filters over the demo catalog: whatever brings a title, a title
the filters exclude is not in the answer — the direct page rows, and
top_picks, which is recommend_for_user.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from cine_rec_engine import find_similar as fs
from cine_rec_engine import queries
from cine_rec_engine.page import compose_page
from cine_rec_engine.text_query import by_text
from cine_rec_engine.user_stats import record_event, refresh_user_stats

pytestmark = pytest.mark.integration

FILTERS = {"exclude_genre_ids": [18], "max_runtime": 130, "year_min": 1990}
HISTORY_USER = 990007  # inserted by the test below, forgotten after it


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


async def _give_history(pool, user_id: int) -> None:
    """Three watched titles: enough for a persona, so top_picks has seeds."""
    now = datetime.now(timezone.utc)
    for i, (tid, mt) in enumerate([(155, "movie"), (27205, "movie"), (1396, "tv")]):
        await record_event(pool, dict(
            user_id=user_id, tmdb_id=tid, media_type=mt,
            watched_at=now - timedelta(days=1 + i),
            watched_sec=8000, duration_sec=8000, completed=True))
    await refresh_user_stats(pool, user_id)  # the top genres, which discover leaves out


async def _forget(pool, user_id: int) -> None:
    for table in ("user_vectors", "user_title_stats", "user_stats",
                  "user_watch_events", "user_feedback", "user_genre_stats"):
        await pool.execute(f"DELETE FROM {table} WHERE user_id = $1", user_id)


async def test_the_users_page_rows_read_the_filters(env):
    """top_picks is not direct SQL: /v1/page hands its filters to
    recommend_for_user, which hands them to find_similar. discover reads
    them in its own statement."""
    pool = env["pool"]
    await _forget(pool, HISTORY_USER)
    await _give_history(pool, HISTORY_USER)
    try:
        plain = await compose_page(env["service"], user_id=HISTORY_USER,
                                   rows="top_picks", row_limit=30)
        plain_titles = [t for row in plain["rows"] for t in row["titles"]]
        assert await _excluded(pool, plain_titles)  # there is something to exclude

        page = await compose_page(env["service"], user_id=HISTORY_USER,
                                  rows="top_picks", row_limit=30, filters=FILTERS)
        titles = [t for row in page["rows"] for t in row["titles"]]
        assert [row["kind"] for row in page["rows"]] == ["top_picks"]
        assert titles, "top_picks came back empty"
        assert await _excluded(pool, titles) == []

        # discover: a whole row of titles, each with its id
        page = await compose_page(env["service"], user_id=HISTORY_USER,
                                  rows="discover", row_limit=12, filters=FILTERS)
        row, = page["rows"]
        assert len({(t["tmdb_id"], t["media_type"]) for t in row["titles"]}) == 12
        assert all(t["tmdb_id"] for t in row["titles"])
        assert await _excluded(pool, row["titles"]) == []

        # the same row through its own entry point
        out = await env["service"].recommend_for_user(HISTORY_USER, limit=30, filters=FILTERS)
        assert out["reason"] == "personalized" and out["results"]
        assert await _excluded(pool, out["results"]) == []
    finally:
        await _forget(pool, HISTORY_USER)


async def test_a_tags_table_that_lacks_a_column_costs_only_the_tags(env):
    """The optional table, half installed: answers, and not degraded ones."""
    pool = env["pool"]
    assert await pool.fetchval("SELECT to_regclass('tmdb_cinematic')") is None
    await pool.execute("CREATE TABLE tmdb_cinematic (media_id bigint, pacing text)")
    queries._CINEMATIC_KEYED.clear()
    try:
        answer = await env["service"].find_similar_detailed(27205, limit=10)
        assert answer.results and not answer.degraded
    finally:
        await pool.execute("DROP TABLE tmdb_cinematic")
        queries._CINEMATIC_KEYED.clear()
