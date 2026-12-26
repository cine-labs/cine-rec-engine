"""The cache side of the pipeline: the read — with the re-weight a hit
may need — and the write. A cache that fails must cost a log line, never
a request."""

from __future__ import annotations

import pytest

from cine_rec_engine import find_similar as fs
from cine_rec_engine import metrics
from cine_rec_engine.similar import cache_io as stage
from cine_rec_engine.similar.resolve import resolve_request
from cine_rec_engine.similar.state import SimilarState


class _Cache:
    def __init__(self, stored=None, fail=()) -> None:
        self.stored = dict(stored or {})
        self.fail = set(fail)
        self.reads: list = []
        self.writes: list = []

    async def get(self, key):
        self.reads.append(key)
        if "get" in self.fail:
            raise ConnectionError("cache down")
        return self.stored.get(key)

    async def set(self, key, value, ttl=None):
        if "set" in self.fail:
            raise ConnectionError("cache down")
        self.writes.append((key, value, ttl))


class _Svc:
    CACHE_TTL = 3600


def _state(req, **fields) -> SimilarState:
    return SimilarState(
        req=req, seed_infos=[{"id": 155, "media_type": "movie"}], movie_ratio=1.0,
        results=[{"tmdb_id": 1, "score": 9.0}], raw_per_seed={(1, "movie"): {(155, "movie"): 9.0}},
        **fields)


@pytest.fixture(autouse=True)
def _fresh_counters():
    metrics.reset()
    yield


async def test_a_miss_counts_as_one_and_returns_nothing():
    cache = _Cache()

    assert await stage.cache_lookup(cache, "k", resolve_request(155)) is None

    assert cache.reads == ["k"]
    assert metrics.snapshot()["cache"] == {"hit": 0, "miss": 1, "store": 0, "hit_rate": 0.0}


@pytest.mark.parametrize("empty", [{}, []])
async def test_an_empty_entry_is_a_miss(empty):
    assert await stage.cache_lookup(_Cache({"k": empty}), "k", resolve_request(155)) is None


async def test_a_hit_returns_the_stored_list_and_its_ratio():
    stored = {"movie_ratio": 0.5, "results": [{"tmdb_id": 1}], "seed_ids": [155],
              "raw_per_seed": {"1": {"155": 9.0}}}

    hit = await stage.cache_lookup(_Cache({"k": stored}), "k", resolve_request([155, 27205]))

    assert hit == stage.CacheHit([{"tmdb_id": 1}], 0.5)
    assert hit.results is stored["results"]  # the pass works on this call's copy
    assert metrics.snapshot()["cache"]["hit"] == 1


async def test_a_legacy_entry_is_a_bare_list():
    rows = [{"tmdb_id": 1, "media_type": "movie"}, {"tmdb_id": 2, "media_type": "tv"},
            {"tmdb_id": 3, "media_type": "tv"}]

    hit = await stage.cache_lookup(_Cache({"k": rows}), "k", resolve_request(155))

    assert hit.results == rows and hit.movie_ratio == pytest.approx(1 / 3)


async def test_the_list_is_reweighted_only_when_the_request_brings_weights():
    stored = {"movie_ratio": 1.0, "results": [{"tmdb_id": 1, "media_type": "movie",
                                               "score": 6.0}],
              "seed_ids": [155, 27205], "raw_per_seed": {"1": {"155": 9.0, "27205": 3.0}}}
    seeds = [155, 27205]

    plain = await stage.cache_lookup(_Cache({"k": stored}), "k", resolve_request(seeds))
    tilted = await stage.cache_lookup(
        _Cache({"k": stored}), "k",
        resolve_request(seeds, seed_weights={155: 1.0, 27205: 3.0}))

    assert plain.results[0]["score"] == 6.0
    # (9.0 * 1 + 3.0 * 1/3) / (1 + 1/3)
    assert tilted.results[0]["score"] == pytest.approx(7.5)
    assert stored["results"][0]["score"] == 6.0  # the stored list is left alone


async def test_a_reweight_keeps_a_movie_and_a_series_sharing_an_id_apart():
    stored = {"movie_ratio": 0.5,
              "results": [{"tmdb_id": 42, "media_type": "movie", "score": 6.0},
                          {"tmdb_id": 42, "media_type": "tv", "score": 2.0}],
              "seed_ids": [155, 27205],
              "raw_per_seed": {"42:movie": {"155": 9.0, "27205": 3.0},
                               "42:tv": {"155": 1.0, "27205": 5.0}}}

    hit = await stage.cache_lookup(
        _Cache({"k": stored}), "k",
        resolve_request([155, 27205], seed_weights={155: 1.0, 27205: 3.0}))

    # (9 + 3/3) / (4/3) and (1 + 5/3) / (4/3), each on its own row
    assert [(r["tmdb_id"], r["media_type"], r["score"]) for r in hit.results] == [
        (42, "movie", pytest.approx(7.5)), (42, "tv", pytest.approx(2.0))]


def test_the_stored_per_seed_scores_survive_a_json_round_trip():
    import json

    raw = {(42, "movie"): {(155, "movie"): 9.0, (155, "tv"): 3.0},
           (42, "tv"): {(155, "movie"): 1.0, (155, "tv"): 5.0}}
    restored = json.loads(json.dumps(stage.encode_raw_per_seed(raw)))
    rows = [{"tmdb_id": 42, "media_type": "movie", "score": 0.0},
            {"tmdb_id": 42, "media_type": "tv", "score": 0.0}]

    out = stage.reweight_from_raw(["155:movie", "155:tv"], restored, rows, {155: 2.0})

    # one weight for the id: both seeds have it, so each counts the same
    assert [(r["media_type"], r["score"]) for r in out] == [("movie", 6.0), ("tv", 3.0)]


async def test_without_per_seed_scores_there_is_nothing_to_reweight():
    stored = {"movie_ratio": 1.0, "results": [{"tmdb_id": 1, "score": 6.0}]}

    hit = await stage.cache_lookup(
        _Cache({"k": stored}), "k", resolve_request(155, seed_weights={155: 2.0}))

    assert hit.results[0]["score"] == 6.0


async def test_a_failing_read_propagates_for_the_caller_to_decide():
    """The orchestrator answers it with a compute; the stage does not
    hide it, and a failed read is neither a hit nor a miss."""
    with pytest.raises(ConnectionError):
        await stage.cache_lookup(_Cache(fail={"get"}), "k", resolve_request(155))
    assert metrics.snapshot()["cache"]["hit_rate"] is None


async def test_the_store_holds_the_user_agnostic_payload():
    cache = _Cache()

    await stage.cache_store(_Svc(), cache, "k", _state(resolve_request(155)))

    assert cache.writes == [(
        "k",
        {"movie_ratio": 1.0, "results": [{"tmdb_id": 1, "score": 9.0}],
         "seed_ids": ["155:movie"], "raw_per_seed": {"1:movie": {"155:movie": 9.0}},
         "degraded": False},
        3600,
    )]
    assert metrics.snapshot()["cache"]["store"] == 1


async def test_a_failing_store_is_forgotten_and_no_cache_is_no_write():
    req = resolve_request(155)

    await stage.cache_store(_Svc(), _Cache(fail={"set"}), "k", _state(req))
    assert await stage.cache_store(_Svc(), None, "k", _state(req)) is None

    assert metrics.snapshot()["cache"]["store"] == 0


def test_the_old_name_still_reaches_the_function():
    assert fs._reweight_from_raw is stage.reweight_from_raw
