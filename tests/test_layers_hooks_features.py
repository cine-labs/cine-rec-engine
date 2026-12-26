"""The FeatureProviders in the pipeline (cine_rec_engine/layers/hooks.py,
stage 7): one call per provider over the whole matrix, what it may return,
and what each pair's score gains.

The state objects are built by hand; the pipeline-level tests at the end
run the snapshot harness's catalog."""

from __future__ import annotations

import asyncio
import math
import threading
import time
from types import SimpleNamespace

import pytest

import pipeline_harness
from cine_rec_engine import metrics, service
from cine_rec_engine.layers import FeatureSpec, PairwiseFeature, hooks
from cine_rec_engine.layers import registry as reg
from cine_rec_engine.layers.api import Entity
from cine_rec_engine.similar.resolve import resolve_request
from cine_rec_engine.similar.state import SimilarState
from layer_stubs import Enrich, Features, NoopLayer, StubLayer
from test_similar_pipeline import COMPUTE, _NoCache, _Svc

NO_POOL = SimpleNamespace(pool=None)
LAYER = "mood_layer"


def spec(name, weight=0.0, lo=-1.0, hi=1.0, **kw):
    return FeatureSpec(name, f"label of {name}", weight, lo=lo, hi=hi, **kw)


def provider(weight, value, name="f", requires=(), hook=None, **more):
    """A FeatureProvider with one feature; `more` sets extra attributes
    (offload, needs_core_vector)."""
    return Features(spec(name, weight, **more.pop("spec_kw", {})), requires=requires, value=value,
                    hook=hook, **more)


def returning(value):
    def hook(seeds, cands, pair):
        return value

    return hook


def rows(n, genre="Crime", via=None, first_id=1):
    return [{"id": first_id + i, "media_type": "movie", "genres": [genre], "via": via}
            for i in range(n)]


async def state_with(*layers, seeds=(101, 102), cands=None):
    cands = cands if cands is not None else rows(3)
    st = SimilarState(
        req=resolve_request([s for s in seeds]),
        seed_infos=[{"id": i, "media_type": "movie", "genres": ["Crime"]} for i in seeds],
        candidates=list(cands),
        enriched={},
    )
    st.layers = await reg.build_registry(None, list(layers))
    return st


def stats(layer=LAYER):
    return metrics.snapshot()["layers"][layer]["features"]


@pytest.fixture(autouse=True)
def fresh_metrics():
    metrics.reset()
    yield
    metrics.reset()


# --- what runs ----------------------------------------------------------------


async def test_no_layer_feature_leaves_nothing():
    st = await state_with(StubLayer(LAYER))
    await hooks.compute_features(NO_POOL, st)
    assert st.ext_scores is None
    assert metrics.snapshot()["layers"] == {}


async def test_when_every_weight_is_zero_nothing_is_computed():
    spy = Features(spec("f", 0.0), value=0.7)
    st = await state_with(StubLayer(LAYER, features=(spy,)))
    await hooks.compute_features(NO_POOL, st)
    assert st.ext_scores is None and spy.calls == 0  # the sum is 0 whatever it would return
    assert metrics.snapshot()["layers"] == {}


async def test_a_layer_at_zero_weight_is_not_computed_next_to_one_that_counts():
    """One layer is being fitted and still at 0; the other counts. The
    first's provider does not run: its sum is 0, and a failure of its
    would mark answers degraded for nothing."""
    idle = Features(spec("idle", 0.0), value=1.0)
    live = Features(spec("live", 1.0), value=0.5)
    st = await state_with(
        StubLayer("being_fitted", features=(idle,)), StubLayer("counting", features=(live,)))
    await hooks.compute_features(NO_POOL, st)

    assert idle.calls == 0 and live.calls == 1
    assert st.ext_scores == [[0.5] * 3] * 2
    assert set(metrics.snapshot()["layers"]) == {"counting"}


async def test_one_provider_over_the_whole_matrix_once():
    seen = []

    def watch(seeds, cands, pair):
        seen.append((seeds, cands, pair))
        return [[[0.5] for _ in cands] for _ in seeds]

    cands = [rows(1, first_id=1)[0],                                  # Crime: shares a genre
             rows(1, genre="Comedy", first_id=2)[0],         # Comedy, no via: the gate says no
             rows(1, genre="Comedy", via="tmdb", first_id=3)[0]]      # Comedy, exempt
    st = await state_with(StubLayer(LAYER, features=(provider(2.0, 0.0, hook=watch),)), cands=cands)
    st.seed_sim_by_seed = {(101, "movie"): {(1, "movie"): 0.25}}
    await hooks.compute_features(NO_POOL, st)

    assert st.ext_scores == [[1.0, 0.0, 1.0], [1.0, 0.0, 1.0]]
    assert len(seen) == 1  # one call for every pair, never one per pair
    seeds, cands_seen, pair = seen[0]
    assert [e.key for e in seeds] == [(101, "movie"), (102, "movie")]
    assert [e.key for e in cands_seen] == [(1, "movie"), (2, "movie"), (3, "movie")]
    assert cands_seen[2].via == "tmdb" and cands_seen[0].via is None
    assert seeds[0].info is st.seed_infos[0] and cands_seen[0].info is st.candidates[0]
    assert pair.overview_sim == [[0.25, 0.0, 0.0], [0.0, 0.0, 0.0]]
    assert pair.core_vectors is None  # not asked for, not built
    assert stats()["ok"] == 1


async def test_providers_sum_in_the_order_of_the_space():
    st = await state_with(StubLayer(LAYER, features=(
        provider(1.0, 1.0, name="a"),
        Features(spec("b", 10.0), spec("c", 0.5), value=0.1, hook=lambda s, c, p: [
            [[0.1, 1.0] for _ in c] for _ in s]),
    )), cands=rows(2))
    await hooks.compute_features(NO_POOL, st)
    assert st.ext_scores == [[1.0 + 1.0 + 0.5] * 2] * 2


async def test_a_provider_whose_inputs_no_entity_carries_is_not_called():
    gives_vec = Enrich("e", provides=("vec",), payload={"vec": [1]})
    needs = Features(spec("f", 1.0), requires=(f"{LAYER}.vec",), value=1.0)
    st = await state_with(StubLayer(LAYER, enrichers=(gives_vec,), features=(needs,)))
    await hooks.compute_features(NO_POOL, st)
    assert st.ext_scores is None and needs.calls == 0  # the Enricher wrote nothing here
    assert metrics.snapshot()["layers"] == {}  # and that is no fault of the provider

    # with the keys there, it runs
    st = await state_with(StubLayer(LAYER, enrichers=(gives_vec,), features=(needs,)))
    await hooks.enrich_seeds(NO_POOL, st)
    await hooks.enrich_candidates(NO_POOL, st)
    await hooks.compute_features(NO_POOL, st)
    assert needs.calls == 1 and st.ext_scores == [[1.0] * 3] * 2


async def test_an_offloaded_provider_runs_in_a_worker_thread():
    class Threaded:
        specs = (spec("f", 1.0),)
        requires = frozenset()
        needs_core_vector = False
        offload = True
        thread = None

        def compute_batch(self, seeds, cands, pair=None):
            Threaded.thread = threading.get_ident()
            return [[[1.0] for _ in cands] for _ in seeds]

    st = await state_with(StubLayer(LAYER, features=(Threaded(),)), cands=rows(2))
    await hooks.compute_features(NO_POOL, st)
    assert Threaded.thread != threading.main_thread().ident
    assert st.ext_scores == [[1.0, 1.0]] * 2


async def test_a_provider_that_overruns_is_abandoned():
    def slow(seeds, cands, pair):
        time.sleep(0.5)  # compute_batch has 10 ms
        return [[[1.0] for _ in cands] for _ in seeds]

    st = await state_with(StubLayer(LAYER, features=(
        Features(spec("f", 1.0), offload=True, hook=slow),)), cands=rows(1), seeds=(101,))
    await hooks.compute_features(NO_POOL, st)
    assert st.ext_scores is None
    assert stats()["timeout"] == 1
    await asyncio.sleep(0.6)  # let the abandoned thread finish before the loop closes


# --- what a provider may return -------------------------------------------------


async def test_values_are_brought_into_the_declared_range():
    st = await state_with(StubLayer(LAYER, features=(
        Features(spec("nan", 1.0), spec("big", 1.0), spec("low", 1.0), spec("inf", 1.0),
                 hook=returning([[[math.nan, 5.0, -7.0, math.inf]]])),)), cands=rows(1),
        seeds=(101,))
    await hooks.compute_features(NO_POOL, st)
    assert st.ext_scores == [[1.0]]  # 0.0 (nan) + 1.0 (clipped) − 1.0 (clipped) + 1.0 (inf)


async def test_an_ndarray_like_output_is_accepted():
    class Array:
        def tolist(self):
            return [[[0.25]]]

    class WithArray:
        specs = (spec("f", 4.0),)
        requires = frozenset()
        needs_core_vector = False
        offload = False

        def compute_batch(self, seeds, cands, pair=None):
            return Array()

    st = await state_with(StubLayer(LAYER, features=(WithArray(),)), cands=rows(1), seeds=(101,))
    await hooks.compute_features(NO_POOL, st)
    assert st.ext_scores == [[1.0]]


@pytest.mark.parametrize("answer", [
    7,                                                     # not a matrix
    [[]],                                                  # one row for two seeds
    [[[]], [[0.5], [0.5]]],                                # one cell for two candidates
    [[[0.5], [0.5]], [["0.5"]]],                           # a list where a cell belongs
    [[[0.5, 0.5], [0.5, 0.5]], [[0.5, 0.5], [0.5, 0.5]]],   # two values; the spec says one
    [[["0.5"], ["0.5"]], [["0.5"], ["0.5"]]],              # a string where a number belongs
    [[[0.5], [None]], [[0.5], [0.5]]],                     # a None where a number belongs
])
async def test_a_wrong_shape_is_a_shape_failure_and_scores_zero(answer):
    st = await state_with(StubLayer(LAYER, features=(
        Features(spec("f", 1.0), hook=returning(answer)),)))
    await hooks.compute_features(NO_POOL, st)
    assert st.ext_scores is None
    assert stats()["shape"] == 1 and stats()["ok"] == 0


async def test_a_provider_that_raises_scores_zero_and_the_others_still_count():
    def boom(seeds, cands, pair):
        raise RuntimeError("model not loaded")

    st = await state_with(StubLayer(LAYER, features=(
        Features(spec("bad", 1.0), hook=boom),
        Features(spec("good", 3.0), value=0.5),
    )), cands=rows(1), seeds=(101,))
    await hooks.compute_features(NO_POOL, st)
    assert st.ext_scores == [[1.5]]  # only the good one
    assert stats()["error"] == 1 and stats()["ok"] == 1


async def test_a_failing_enricher_means_zero_for_the_features_that_needed_it():
    async def refuse(ctx, keys):
        raise RuntimeError("relation does not exist")

    needs = Features(spec("f", 1.0), requires=(f"{LAYER}.vec",), value=1.0)
    st = await state_with(StubLayer(LAYER, enrichers=(Enrich("e", provides=("vec",), hook=refuse),),
                                    features=(needs,)))
    await hooks.enrich_candidates(NO_POOL, st)
    await hooks.compute_features(NO_POOL, st)
    assert needs.calls == 0 and st.ext_scores is None
    assert st.layer_run.degraded and "mood_layer/enricher:e: error" in st.layer_run.failures


async def test_the_core_vectors_are_built_only_for_a_provider_that_asks(monkeypatch):
    built = []

    def feature_vector(cand, cand_data, cand_genres, seed, overview_sim):
        built.append((seed["id"], cand["id"]))
        return list(range(28))

    monkeypatch.setattr(service, "feature_vector", feature_vector)
    plain = Features(spec("p", 1.0), value=1.0)
    hungry = Features(spec("h", 1.0), value=1.0, needs_core_vector=True)
    st = await state_with(StubLayer(LAYER, features=(plain, hungry)), cands=rows(2))
    await hooks.compute_features(NO_POOL, st)
    assert len(built) == 4  # (2 seeds × 2 candidates) once, not once per provider
    assert st.ext_scores == [[2.0, 2.0]] * 2


async def test_what_a_provider_is_handed_when_it_asks_for_the_core_vectors(monkeypatch):
    monkeypatch.setattr(service, "feature_vector",
                        lambda cand, cand_data, cand_genres, seed, overview_sim: [seed["id"]] * 28)
    seen = {}

    class Hungry:
        specs = (spec("h", 1.0),)
        requires = frozenset()
        needs_core_vector = True
        offload = False

        def compute_batch(self, seeds, cands, pair=None):
            seen["core"] = pair.core_vectors
            seen["sim"] = pair.overview_sim
            return [[[1.0] for _ in cands] for _ in seeds]

    st = await state_with(StubLayer(LAYER, features=(Hungry(),)), cands=rows(2))
    st.seed_sim_by_seed = {(102, "movie"): {(1, "movie"): 0.5}}
    await hooks.compute_features(NO_POOL, st)
    assert [len(row) for row in seen["core"]] == [2, 2]  # (seeds, candidates, 28)
    assert all(len(cell) == 28 for row in seen["core"] for cell in row)
    assert seen["core"][0][0][0] == 101 and seen["core"][1][1][0] == 102
    assert seen["sim"] == [[0.0, 0.0], [0.5, 0.0]]


# --- PairwiseFeature ------------------------------------------------------------


def test_a_pairwise_feature_builds_the_matrix_from_one_function_per_pair():
    same = PairwiseFeature(lambda seed, cand: [1.0 if seed.key == cand.key else 0.0],
                           [spec("same_title", lo=0.0, hi=1.0)])
    seeds = [Entity((1, "movie")), Entity((2, "movie"))]
    cands = [Entity((2, "movie")), Entity((3, "movie")), Entity((1, "movie"))]
    # (seeds, candidates, specs): one list of one value per pair
    assert same.compute_batch(seeds, cands) == [
        [[0.0], [0.0], [1.0]],
        [[1.0], [0.0], [0.0]],
    ]
    assert same.requires == frozenset() and same.offload is False


# --- through the pipeline ---------------------------------------------------------


async def enable(monkeypatch, *layers):
    registry = await reg.build_registry(None, list(layers))
    monkeypatch.setattr(_Svc, "layers", registry)
    return registry


@pytest.fixture()
async def pipeline_run(monkeypatch):
    return pipeline_harness.caller(monkeypatch)


async def test_a_layer_feature_moves_every_score_by_exactly_its_weight(pipeline_run, monkeypatch):
    plain = await pipeline_run(_NoCache())
    await enable(monkeypatch, StubLayer(LAYER, features=(provider(1.0, 1.0),)))
    shifted = await pipeline_run(_NoCache())

    by_id = {row["tmdb_id"]: row["score"] for row in shifted}
    common = [row for row in plain if row["tmdb_id"] in by_id]
    assert common
    for row in common:  # + 1.0 per seed, so + 1.0 on the weighted average
        assert by_id[row["tmdb_id"]] == pytest.approx(row["score"] + 1.0, rel=1e-9)
    assert stats()["ok"] == 1
    assert [s for s in metrics.snapshot()["stages"]] == COMPUTE  # inside the score stage


async def test_the_zero_layer_changes_nothing(pipeline_run, monkeypatch):
    plain = await pipeline_run(_NoCache())
    await enable(monkeypatch, NoopLayer())
    same = await pipeline_run(_NoCache())
    assert [(r["tmdb_id"], r["score"]) for r in same] == [(r["tmdb_id"], r["score"])
                                                         for r in plain]
    ran = metrics.snapshot()["layers"]["noop"]
    assert "features" not in ran  # a zero weight is not even computed
    assert ran["channel:none"]["ok"] == 1  # the empty channel did run, and found nothing


async def test_a_broken_provider_changes_nothing(pipeline_run, monkeypatch):
    plain = await pipeline_run(_NoCache())

    def boom(seeds, cands, pair):
        raise RuntimeError("model not loaded")

    await enable(monkeypatch, StubLayer(LAYER, features=(Features(spec("f", 1.0), hook=boom),)))
    same = await pipeline_run(_NoCache())
    assert [(r["tmdb_id"], r["score"]) for r in same] == [(r["tmdb_id"], r["score"])
                                                         for r in plain]
    assert stats()["error"] == 1
