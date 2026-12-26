"""A movie and a series that share a TMDB id, on a real database: each
keeps its own people, keywords, companies, language and similarity —
whether one of them is a candidate or both are."""

from __future__ import annotations

import pytest

import shared_id_titles as titles
from cine_rec_engine import cache as cache_mod
from cine_rec_engine import find_similar as fs
from cine_rec_engine import queries

pytestmark = pytest.mark.integration

MOVIE, SERIES = (titles.SHARED, "movie"), (titles.SHARED, "tv")


@pytest.fixture()
async def shared(integration_env, monkeypatch):
    pool = integration_env["pool"]

    async def no_cache():
        return None

    monkeypatch.setattr(fs, "_get_cache", no_cache)
    monkeypatch.setattr(cache_mod, "_fallback", None, raising=False)
    await titles.remove(pool)
    await titles.add(pool)
    try:
        yield integration_env
    finally:
        await titles.remove(pool)


async def _scores(env, **kwargs) -> dict:
    rows = await env["service"].find_similar([(titles.SEED, "movie")], limit=None, **kwargs)
    return {(r["tmdb_id"], r["media_type"]): r["score"] for r in rows}


async def test_one_of_the_two_is_enriched_with_its_own_data_only(shared):
    pool = shared["pool"]
    movie = (await queries.enrich_candidates_batch(pool, [titles.SHARED], ["movie"]))[titles.SHARED]
    series = (await queries.enrich_candidates_batch(pool, [titles.SHARED], ["tv"]))[titles.SHARED]

    assert movie["cast_ids"] == [990_001, 990_002]
    assert (movie["composer_ids"], movie["dp_ids"]) == ([990_003], [990_004])
    assert (movie["director_ids"], movie["writer_ids"]) == ([990_005], [990_011])
    assert movie["keywords"] == ["shared id desert"]
    assert (movie["companies"], movie["networks"]) == (["Shared Id Movie Co"], [])
    assert (movie["collection_id"], movie["original_language"]) == (990_700, "en")

    assert series["cast_ids"] == [990_006, 990_007]
    assert (series["composer_ids"], series["dp_ids"]) == ([990_008], [990_009])
    assert (series["director_ids"], series["writer_ids"]) == ([990_012], [])
    assert sorted(series["keywords"]) == ["shared id clockwork", "shared id harbor"]
    assert (series["companies"], series["networks"]) == (
        ["Shared Id Series Co"], ["Shared Id Network"])
    assert (series["collection_id"], series["original_language"]) == (None, "ja")


async def test_the_movies_score_does_not_depend_on_the_series_with_its_id(shared):
    """Alone in the catalog, next to the series, and with both of them
    candidates: the movie is the same movie."""
    pool = shared["pool"]
    next_to_it = await _scores(shared)
    both = await _scores(shared, allow_cross_media=True)
    assert MOVIE in next_to_it and SERIES not in next_to_it
    assert MOVIE in both

    await titles.remove(pool)
    await titles.add(pool, only={("movie", titles.SEED), ("movie", titles.SHARED)})
    alone = await _scores(shared)

    assert next_to_it[MOVIE] == both[MOVIE] == alone[MOVIE]


async def test_both_as_candidates_keep_their_own_directors(shared):
    rows = await shared["service"].find_similar(
        [(titles.SEED, "movie"), (1396, "tv")], limit=None, allow_cross_media=True)
    found = {(r["tmdb_id"], r["media_type"]): r["director_ids"] for r in rows}
    assert found[MOVIE] == [990_005]
    assert found[SERIES] == [990_012]
