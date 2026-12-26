"""find_similar for movie 155 and series 155 given together: two seeds,
on the compute and on the cache hit."""

from __future__ import annotations

import pytest

import pipeline_harness
from cine_rec_engine import cache as cache_mod

MOVIE, SERIES = (155, "movie"), (155, "tv")


@pytest.fixture()
async def call(monkeypatch):
    return pipeline_harness.caller(monkeypatch)


class _Kept(cache_mod._TTLCache):
    def __init__(self) -> None:
        super().__init__()
        self.payloads: list = []

    async def set(self, key, value, ttl=None):
        self.payloads.append(value)
        await super().set(key, value, ttl=ttl)


def _scores(rows) -> dict:
    return {(r["tmdb_id"], r["media_type"]): r["score"] for r in rows}


async def test_both_seeds_score_and_the_list_holds_both_media(call):
    cache = _Kept()
    rows = await call(cache, [MOVIE, SERIES])

    assert {r["media_type"] for r in rows} == {"movie", "tv"}
    payload, = cache.payloads
    assert payload["seed_ids"] == ["155:movie", "155:tv"]
    assert payload["movie_ratio"] == 0.5
    # some candidate was scored by both, each with its own score
    both = [s for s in payload["raw_per_seed"].values() if len(s) == 2]
    assert any(s["155:movie"] != s["155:tv"] for s in both)


async def test_neither_seed_comes_back_as_a_result(call):
    rows = await call(pipeline_harness.NoCache(), [MOVIE, SERIES], allow_cross_media=True)
    assert not {MOVIE, SERIES} & set(_scores(rows))


async def test_a_weight_by_id_applies_to_both_titles_and_a_hit_agrees(call):
    """One weight for the two seeds is no weight at all between them, and
    against a third seed both move."""
    seeds = [MOVIE, SERIES, (27205, "movie")]
    cache = cache_mod._TTLCache()
    weights = {155: 4.0}

    plain = _scores(await call(pipeline_harness.NoCache(), seeds))
    computed = _scores(await call(cache, seeds, seed_weights=weights))
    hit = _scores(await call(cache, seeds, seed_weights=weights))

    assert computed != plain
    assert hit.keys() == computed.keys()
    for key, score in computed.items():
        assert hit[key] == pytest.approx(score, abs=1e-3)
    pair = await call(pipeline_harness.NoCache(), [MOVIE, SERIES], seed_weights=weights)
    assert _scores(pair) == _scores(await call(pipeline_harness.NoCache(), [MOVIE, SERIES]))
