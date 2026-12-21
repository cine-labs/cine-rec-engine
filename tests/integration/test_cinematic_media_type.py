"""The optional cinematic table, with and without a media_type column.

The shipped contract keys `tmdb_cinematic` by media_id alone. An install
that adds media_type gets (id, media_type) matching — TMDB ids collide
across media, so a series must not inherit a movie's tags.
"""

from __future__ import annotations

import asyncpg
import pytest

from cine_rec_engine import queries

pytestmark = pytest.mark.integration


@pytest.fixture()
async def cinematic_sandbox(integration_env):
    """The demo database ships without tmdb_cinematic. A test builds the
    table it needs; whatever it built is dropped afterwards, and the
    column probe is forgotten."""
    pool = integration_env["pool"]
    if await pool.fetchval("SELECT to_regclass('tmdb_cinematic') IS NOT NULL"):
        pytest.skip("this database has a tmdb_cinematic table of its own")
    queries._CINEMATIC_KEYED.clear()
    try:
        yield pool
    finally:
        await pool.execute("DROP TABLE IF EXISTS tmdb_cinematic")
        queries._CINEMATIC_KEYED.clear()


async def _create(pool, *, with_media_type: bool) -> None:
    medium = "media_type text, " if with_media_type else ""
    await pool.execute(
        "CREATE TABLE tmdb_cinematic ("
        "media_id bigint, " + medium +
        "narrative_complexity text, pacing text, emotional_arc text[])"
    )


async def _tag(pool, media_id: int, narrative: str, media_type=None) -> None:
    if media_type is None:
        await pool.execute(
            "INSERT INTO tmdb_cinematic "
            "(media_id, narrative_complexity, pacing, emotional_arc) "
            "VALUES ($1, $2, 'propulsive', '{tense}')", media_id, narrative)
    else:
        await pool.execute(
            "INSERT INTO tmdb_cinematic "
            "(media_id, media_type, narrative_complexity, pacing, emotional_arc) "
            "VALUES ($1, $2, $3, 'propulsive', '{tense}')", media_id, media_type,
            narrative)


async def test_with_the_column_the_match_is_on_id_and_medium(cinematic_sandbox):
    pool = cinematic_sandbox
    await _create(pool, with_media_type=True)
    await _tag(pool, 155, "nonlinear", media_type="movie")   # the movie
    await _tag(pool, 155, "anthology", media_type="tv")     # the series: same id

    async with pool.acquire() as conn:
        movie = await queries.fetch_cinematic_tags(conn, [155], ["movie"])
        series = await queries.fetch_cinematic_tags(conn, [155], ["tv"])
        both = await queries.fetch_cinematic_tags(conn, [155, 155], ["movie", "tv"])
        no_medium = await queries.fetch_cinematic_tags(conn, [155])

    assert [r["narrative_complexity"] for r in movie] == ["nonlinear"]
    assert [r["narrative_complexity"] for r in series] == ["anthology"]
    assert sorted(r["narrative_complexity"] for r in both) == ["anthology", "nonlinear"]
    # the caller does not know the medium: the shipped, id-only contract
    assert len(no_medium) == 2
    assert queries._CINEMATIC_KEYED == {"tmdb_cinematic": True}


async def test_without_the_column_the_lookup_is_id_only(cinematic_sandbox):
    pool = cinematic_sandbox
    await _create(pool, with_media_type=False)
    await _tag(pool, 155, "nonlinear")

    async with pool.acquire() as conn:
        rows = await queries.fetch_cinematic_tags(conn, [155], ["movie"])

    assert [r["narrative_complexity"] for r in rows] == ["nonlinear"]
    assert queries._CINEMATIC_KEYED == {"tmdb_cinematic": False}


async def test_a_missing_table_keeps_the_lookup_raising_and_latches_the_id_only_form(
        cinematic_sandbox):
    """The engine catches the error and switches the narrative features
    off; the probe must not ask the catalog again on every request."""
    pool = cinematic_sandbox

    async with pool.acquire() as conn:
        with pytest.raises(asyncpg.UndefinedTableError):
            await queries.fetch_cinematic_tags(conn, [155], ["movie"])

    assert queries._CINEMATIC_KEYED == {"tmdb_cinematic": False}
