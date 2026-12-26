"""Full-output snapshot of find_similar — the safety net for its split
into stage functions.

The scoring core is pinned by golden vectors, but nothing offline
locked what surrounds it: the channel merge and its dedup winners, the
via tags, the prefilter, the per-user pass on the cache-hit path and on
the compute path. Each case below runs the REAL function against the
fake catalog (tests/snapshot_harness.py), real query functions included,
and compares three things with a stored file:

- the result rows — order exact, scores within 1e-9 (`sum()` over floats
  changed in Python 3.12, and CI runs 3.10–3.13, once with the Rust
  extension active);
- the per-user call log — which pass ran, with what;
- the query log — which statement ran with which arguments.

Every case runs twice: the second run is a cache hit, so the hit path
is under the same lock as the compute path.

Regenerate deliberately, in a commit that says so:
    CINE_REC_SNAPSHOT_REGEN=1 pytest tests/test_find_similar_snapshot.py

One guard rail rides along, below the matrix: the cache entry of a
caller-supplied seed (/by-text) is keyed on the query.
"""

from __future__ import annotations

import copy
import json
import os
import random
import sys
from pathlib import Path

import pytest

import snapshot_harness as h
from cine_rec_engine import cache as cache_mod
from cine_rec_engine import find_similar as fs
from cine_rec_engine import queries
from cine_rec_engine.service import RecommendationService
from cine_rec_engine.text_query import VIRTUAL_SEED_ID, build_virtual_seed

FIXTURES = Path(__file__).parent / "fixtures" / "find_similar_snapshot"
ROW_KEYS = ("tmdb_id", "media_type", "title", "title_en", "rating", "genres",
            "poster_path", "collection_id", "release_year", "director_ids")
SCORE_TOLERANCE = 1e-9
REGEN = os.environ.get("CINE_REC_SNAPSHOT_REGEN") == "1"


def _patch_everywhere(monkeypatch, name, replacement):
    """Replace a function under its name in every engine module that
    holds it: the stage code resolves it as a module global."""
    for mod_name, mod in list(sys.modules.items()):
        if mod_name.startswith("cine_rec_engine") and hasattr(mod, name):
            monkeypatch.setattr(mod, name, replacement)


class _Svc(RecommendationService):
    """The real service with the five per-user passes replaced by
    deterministic fakes. Those passes have their own tests; what the
    snapshot locks is that find_similar calls them, with what, and uses
    what they return."""

    WATCHED = {(680, "movie"), (490132, "movie")}
    AFFINITIES = {157336: 0.9, 603: 0.6, 999003: 0.2}

    def __init__(self, pool):
        self.pool = pool
        self.calls: list = []

    async def _merged_exclusions(self, exclude, user_id):
        merged = set(exclude or ()) | (self.WATCHED if user_id is not None else set())
        self.calls.append(["merged", sorted(exclude or ()), user_id, sorted(merged)])
        return merged

    async def _seed_saga_blocked(self, seed_ids):
        self.calls.append(["blocked", sorted(seed_ids)])
        return set()

    async def _apply_user_filters(self, results, exclude, seed_ids=None, blocked=None):
        drop = set(exclude or ())
        self.calls.append(["filters", [r["tmdb_id"] for r in results], sorted(drop),
                           sorted(seed_ids or ()), sorted(blocked or ())])
        return [r for r in results if (r["tmdb_id"], r["media_type"]) not in drop]

    async def _apply_user_tilt(self, results, user_id, model_key, context=None):
        self.calls.append(["tilt", user_id, model_key, len(results),
                           context is not None])
        if context is not None:
            context["affinities"] = dict(self.AFFINITIES)
        out = []
        for r in results:
            affinity = self.AFFINITIES.get(r["tmdb_id"])
            if affinity is None:
                out.append(r)
            else:
                out.append({**r, "score": r["score"] * (1.0 + 0.1 * affinity)})
        return sorted(out, key=lambda r: r["score"], reverse=True)

    async def _apply_exploration(self, results, user_id, movie_ratio, limit, share,
                                 tilt_ctx):
        picks = sorted(tilt_ctx.get("affinities") or {})
        self.calls.append(["explore", len(results), user_id, round(movie_ratio, 6),
                           limit, share, picks])
        return results[: max(0, limit - 2)]


def _extra_rows() -> list[dict]:
    """Rows as a caller's ANN would hand them over: `via` to bypass the
    genre gate, `knn_similarity` in the row. One is already recalled by
    a core channel and one is not in the catalog at all."""
    catalog = h.FakeCatalog()
    rows = []
    for key, sim in (((693134, "movie"), 0.80), ((463638, "tv"), 0.50),
                     ((680, "movie"), 0.45)):
        row = catalog._row(key)
        row.update({"via": "uvec", "knn_similarity": sim})
        rows.append(row)
    rows.append({
        "id": 999006, "title": "Not In Catalog", "title_en": "Not In Catalog",
        "media_type": "movie", "overview": "", "overview_en": "", "vote_average": 7.5,
        "vote_count": 3000, "popularity": 20.0, "poster_path": None, "collection_id": None,
        "release_year": 2020, "genres": ["Crime", "Drama"], "via": "uvec",
        "knn_similarity": 0.30,
    })
    return rows


async def _extra_factory() -> list[dict]:
    return _extra_rows()


VIRTUAL_QUERY = "dream heist within a heist"

# 27205 (movie) and 133 (movie) are the working seeds. 155 is both a movie
# and a series; the series is in the catalog only where a case is about
# the shared id (SHARED_ID_CASES), so that every other case says what the
# engine answers without one.
SERIES_155 = (155, "tv")
SHARED_ID_CASES = {"cross_media_keys", "id_collision_bare", "id_collision_key",
                   "cinematic_by_media_type"}

CASES: dict[str, dict] = {
    "single_seed": dict(args=(27205,), kwargs=dict(limit=20)),
    "single_seed_all": dict(args=(27205,)),
    "five_seeds": dict(args=([27205, 133, 1485, 157336, 680],), kwargs=dict(limit=30)),
    "cross_media_keys": dict(
        args=([(27205, "movie"), (1396, "tv")],), kwargs=dict(limit=30)),
    "cross_media_flag": dict(args=(27205,), kwargs=dict(limit=25,
                                                        allow_cross_media=True)),
    "seed_weights": dict(
        args=([27205, 133],), kwargs=dict(limit=30, seed_weights={27205: 3.0, 133: 1.0})),
    "filters_years": dict(
        args=(27205,), kwargs=dict(limit=20, filters={"year_min": 1990, "year_max": 2015}),
        filters={"year_min": 1990, "year_max": 2015}),
    "filters_genres": dict(
        args=(27205,), kwargs=dict(limit=20, filters={"exclude_genre_ids": [878]}),
        filters={"exclude_genre_ids": [878]}),
    "solo_model": dict(args=(27205,), kwargs=dict(limit=20, rec_model="minilm")),
    "extra_candidates": dict(args=(27205,), kwargs=dict(limit=20,
                                                        extra_candidates=_extra_rows())),
    "extra_factory": dict(args=([27205, 133],), kwargs=dict(limit=20,
                                                           extra_factory=_extra_factory,
                                                           extra_limit=4)),
    "mmr_limit": dict(args=([27205, 133],), kwargs=dict(limit=12)),
    "user_exclude": dict(args=(27205,), kwargs=dict(limit=20, user_id=7, exclude=set())),
    "user_context": dict(
        args=([27205, 133],),
        kwargs=dict(limit=30, user_id=7, exclude=set(), user_context={})),
    "user_explore": dict(
        args=([27205, 133],),
        kwargs=dict(limit=30, user_id=7, exclude=set(), user_context={}, explore=0.2)),
    "randomness": dict(args=(27205,), kwargs=dict(limit=20, randomness=0.3)),
    # a user context without an exclusion set: neither path runs the
    # exploration (until the paths were unified, a cache hit did)
    "user_context_without_exclude": dict(
        args=(27205,),
        kwargs=dict(limit=30, user_id=7, user_context={"affinities": {157336: 0.9}},
                    explore=0.2)),
    # a bare id that is both a movie and a series: the seed lookup keeps the
    # last row per id, so the series is the seed
    "id_collision_bare": dict(args=(155,), kwargs=dict(limit=20)),
    "id_collision_key": dict(args=([(155, "movie")],), kwargs=dict(limit=20)),
    # the virtual seed of /by-text: the query stands in for the seed, the
    # recall arrives as extras. It has no stored vector, so the KNN channel
    # hands over rows it never ranked (tests/snapshot_harness.py)
    "virtual_seed": dict(
        args=([VIRTUAL_SEED_ID],),
        kwargs=dict(limit=20, seed_info_override=build_virtual_seed(VIRTUAL_QUERY),
                    seed_vectors={VIRTUAL_SEED_ID: {"embedding": [0.1, 0.2, 0.3]}},
                    extra_candidates=_extra_rows())),
    # a catalog seed whose embedding is missing: same KNN behaviour, the
    # other three channels unaffected
    "seed_without_embedding": dict(
        args=(133,), kwargs=dict(limit=20), no_embedding=[(133, "movie")]),
    "channel_failures": dict(args=(27205,), kwargs=dict(limit=20),
                             fail={"knn", "tmdb_batch"}),
    "seed_missing": dict(args=(424242,), kwargs=dict(limit=20)),
    # the private cinematic table carries media_type: a series seed no
    # longer inherits the tags of the movie that shares its id
    "cinematic_by_media_type": dict(
        args=([(155, "tv")],), kwargs=dict(limit=20), cinematic_media_type=True),
}


for _name, _spec in CASES.items():
    _spec["without"] = () if _name in SHARED_ID_CASES else (SERIES_155,)


async def _run_once(monkeypatch, spec: dict, ttl_cache) -> dict:
    catalog = h.FakeCatalog(without=spec.get("without", ()))
    catalog.filters = spec.get("filters", {})
    catalog.fail = set(spec.get("fail", ()))
    catalog.no_embedding = {tuple(k) for k in spec.get("no_embedding", ())}
    catalog.cinematic_media_type = spec.get("cinematic_media_type", False)
    pool = h.FakePool(catalog)
    semantic_calls: list = []
    sync_calls: list = []
    factory_calls: list = []

    async def semantic(_pool, seed_ids, candidate_ids, columns=None, weights=None,
                       seed_vectors=None):
        semantic_calls.append({"seeds": list(seed_ids), "cands": list(candidate_ids),
                               "columns": columns, "weights": weights})
        out: dict = {}
        for sid in seed_ids:
            sims = h.SEMANTIC.get(sid, {})
            picked = {cid: sims[cid] for cid in candidate_ids if cid in sims}
            if picked:
                out[sid] = picked
        return out

    async def semantic_by_key(pool, seeds, candidates, given_seeds=None, **kwargs):
        # the same canned answers, for the statement that knows the medium
        by_id = await semantic(pool, [sid for sid, _ in seeds],
                               list(dict.fromkeys(cid for cid, _ in candidates)), **kwargs)
        return {seed: {cand: by_id[seed[0]][cand[0]] for cand in candidates
                       if cand[0] in by_id[seed[0]]}
                for seed in seeds if seed[0] in by_id}

    async def synced(_pool, seeds):
        sync_calls.append(sorted(seeds))

    async def register_vector(_conn):
        return None

    # by bare id: what 1.3.1 called, and what its values are recorded with
    _patch_everywhere(monkeypatch, "semantic_overview_similarity_batch", semantic)
    _patch_everywhere(monkeypatch, "semantic_similarity_by_key", semantic_by_key)
    _patch_everywhere(monkeypatch, "ensure_seeds_synced", synced)
    _patch_everywhere(monkeypatch, "start_background_sync",
                      lambda *_a, **_k: sync_calls.append("background"))
    monkeypatch.setattr("pgvector.asyncpg.register_vector", register_vector)
    # the case's own in-process cache (both runs share it), whatever the
    # shell says about Redis
    monkeypatch.setattr(cache_mod, "_client", None)
    monkeypatch.setattr(cache_mod, "_redis_cache", None, raising=False)
    monkeypatch.setattr(cache_mod, "_client_checked", True)
    monkeypatch.setattr(cache_mod, "_fallback", ttl_cache)
    monkeypatch.delenv("ENABLE_KNN_FINETUNED", raising=False)

    kwargs = copy.deepcopy(spec.get("kwargs", {}))
    if "extra_factory" in kwargs:
        inner = kwargs["extra_factory"]

        async def counted_factory():
            factory_calls.append(1)
            return await inner()

        kwargs["extra_factory"] = counted_factory

    random.seed(20261220)
    queries._KNN_DISABLED.clear()
    getattr(queries, "_CINEMATIC_KEYED", set()).clear()  # absent before 1.4.0
    svc = _Svc(pool)
    result = await fs.find_similar(svc, *spec["args"], **kwargs)
    return {
        "results": [{**{k: r.get(k) for k in ROW_KEYS}, "score": r["score"]}
                    for r in result],
        "user_calls": svc.calls,
        "queries": sorted(
            f"{kind} {json.dumps(args, default=list)}" for kind, args in catalog.log),
        "semantic_calls": semantic_calls,
        "sync_calls": sync_calls,
        "factory_calls": len(factory_calls),
    }


def _assert_same(case: str, stored: dict, got: dict) -> None:
    assert len(stored["results"]) == len(got["results"]), (case, "row count")
    for s, g in zip(stored["results"], got["results"]):
        assert (s["tmdb_id"], s["media_type"]) == (g["tmdb_id"], g["media_type"]), (
            case, "order", s, g)
        assert abs(s["score"] - g["score"]) <= SCORE_TOLERANCE, (case, "score", s, g)
        strip = lambda row: {k: v for k, v in row.items() if k != "score"}  # noqa: E731
        assert strip(s) == strip(g), (case, "fields", s, g)
    for key in ("user_calls", "queries", "semantic_calls", "sync_calls",
                "factory_calls"):
        assert stored[key] == got[key], (case, key, stored[key], got[key])


@pytest.mark.parametrize("case", sorted(CASES))
async def test_find_similar_snapshot(case, monkeypatch):
    # one cache for both runs: the second run is the hit
    ttl_cache = cache_mod._TTLCache()
    runs = [await _run_once(monkeypatch, CASES[case], ttl_cache) for _ in range(2)]
    # what the cache hands back is JSON; compare in that shape
    runs = json.loads(json.dumps(runs))

    path = FIXTURES / f"{case}.json"
    if REGEN:
        FIXTURES.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"case": CASES[case]["args"], "runs": runs},
                                   indent=1, sort_keys=True) + "\n", encoding="utf-8")
    assert path.exists(), (
        f"{path.name} is missing — record it with CINE_REC_SNAPSHOT_REGEN=1")

    stored = json.loads(path.read_text(encoding="utf-8"))["runs"]
    assert len(stored) == len(runs) == 2
    for i, (s, g) in enumerate(zip(stored, runs)):
        _assert_same(f"{case} (run {i + 1})", s, g)


@pytest.mark.parametrize("case", sorted(set(CASES) - SHARED_ID_CASES))
async def test_a_series_with_a_movies_id_changes_nothing_about_the_movie(case, monkeypatch):
    """The same request over the catalog with the series 155 in it: the
    same rows with the same scores. It may only add itself, where the
    request takes series."""
    def rows(run):
        return [r for r in run["results"] if (r["tmdb_id"], r["media_type"]) != SERIES_155]

    apart = await _run_once(monkeypatch, CASES[case], cache_mod._TTLCache())
    shared = await _run_once(monkeypatch, {**CASES[case], "without": ()}, cache_mod._TTLCache())
    assert rows(shared) == rows(apart)


class _KeyedCache(cache_mod._TTLCache):
    """The real in-process cache, noting every read and its key."""

    def __init__(self) -> None:
        super().__init__()
        self.reads: list[tuple[str, bool]] = []

    async def get(self, key: str):
        value = await super().get(key)
        self.reads.append((key, value is not None))
        return value


async def test_each_text_query_gets_its_own_cache_entry(monkeypatch):
    """/by-text's seed is the query itself, under the same id every time
    (VIRTUAL_SEED_ID): the key has to carry the query, or the second one
    is answered from the first one's entry."""
    base = CASES["virtual_seed"]["kwargs"]
    cache = _KeyedCache()

    def request(**override) -> dict:
        return dict(args=[VIRTUAL_SEED_ID], kwargs={**base, **override})

    first = request(seed_info_override=build_virtual_seed(VIRTUAL_QUERY))
    second = request(seed_info_override=build_virtual_seed("a slow film about a composer"))
    await _run_once(monkeypatch, first, cache)
    await _run_once(monkeypatch, second, cache)
    await _run_once(monkeypatch, first, cache)

    (first_key, _), (second_key, _), again = cache.reads
    assert first_key != second_key
    assert [hit for _, hit in cache.reads] == [False, False, True]
    assert again[0] == first_key

    # the query's embedding is part of its identity too
    cache.reads.clear()
    await _run_once(monkeypatch, request(
        seed_vectors={VIRTUAL_SEED_ID: {"embedding": [0.9, 0.8, 0.7]}}), cache)
    (other_key, hit), = cache.reads
    assert other_key != first_key and not hit
