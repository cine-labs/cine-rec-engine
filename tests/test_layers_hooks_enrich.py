"""The Enrichers in the pipeline (cine_rec_engine/layers/hooks.py): stage 3
for the seeds, stage 6 over the final pool, and what reaches the rows.

The catalog is the snapshot harness's; the layers are stubs, so nothing
here needs a database."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import pipeline_harness

from cine_rec_engine import cache as cache_mod, metrics
from cine_rec_engine.layers import hooks
from cine_rec_engine.layers import registry as reg
from cine_rec_engine.layers.runtime import LayerValueError, ReadOnlyPool
from cine_rec_engine.similar.resolve import resolve_request
from cine_rec_engine.similar.state import SimilarState
from layer_stubs import Enrich, Features, StubLayer
from test_find_similar_snapshot import _extra_rows
from test_similar_pipeline import COMPUTE, HIT, _NoCache, _Svc

LAYER = "facts_layer"


@pytest.fixture()
async def pipeline_run(monkeypatch):
    return pipeline_harness.caller(monkeypatch)



async def enable(monkeypatch, *layers):
    """Give every service the pipeline fixture builds these layers."""
    registry = await reg.build_registry(None, list(layers))
    monkeypatch.setattr(_Svc, "layers", registry)
    return registry


def exts(rows):
    return [row.get("ext") for row in rows]


def quiet_user_passes(monkeypatch):
    """The per-user passes as no-ops: this file is about the layers."""
    async def merged(_self, exclude, user_id):
        return set(exclude or ())

    async def none(_self, *args, **kwargs):
        return set()

    async def same(_self, results, *args, **kwargs):
        return results

    for name, fn in (("_merged_exclusions", merged), ("_seed_saga_blocked", none),
                     ("_apply_user_filters", same), ("_apply_user_tilt", same),
                     ("_apply_exploration", same), ("_user_top_genres", none)):
        monkeypatch.setattr(_Svc, name, fn)


# --- through the pipeline ---------------------------------------------------


async def test_a_both_scope_enricher_runs_for_the_seeds_and_then_the_final_pool(
        pipeline_run, monkeypatch):
    seen = []

    async def spy(ctx, keys):
        seen.append((tuple(keys), ctx.request.tmdb_ids))
        return {}

    facts = Enrich("facts", scope="both", provides=("k",), hook=spy)
    await enable(monkeypatch, StubLayer(LAYER, enrichers=(facts,)))

    rows = await pipeline_run(_NoCache(), extra_candidates=_extra_rows())

    assert len(seen) == 2, seen  # one call per side, never one per row
    assert seen[0][0] == ((27205, "movie"),)  # the seed
    pool = seen[1][0]
    assert len(pool) == len(set(pool))  # every key once
    assert (680, "movie") in pool and (693134, "movie") in pool  # the late arrivals too
    assert len(pool) >= len(rows)  # the whole final pool, before the limit cut
    assert [s for s in metrics.snapshot()["stages"]] == COMPUTE  # no stage of its own


@pytest.mark.parametrize("scope, calls, rows_have_ext", [
    ("both", 2, True), ("seed", 1, False), ("candidate", 1, True),
])
async def test_the_scope_decides_which_side_an_enricher_sees(pipeline_run, monkeypatch, scope,
                                                             calls, rows_have_ext):
    seen = []

    async def answer(ctx, keys):
        seen.append(keys)
        return {key: {"k": 1} for key in keys}

    await enable(monkeypatch, StubLayer(
        LAYER, enrichers=(Enrich("facts", scope=scope, hook=answer),)))
    rows = await pipeline_run(_NoCache())
    assert len(seen) == calls
    assert all(bool(e) == rows_have_ext for e in exts(rows))


async def test_rows_carry_what_the_layer_wrote(pipeline_run, monkeypatch):
    payload = {"lead_ids": [7], "mood": "dark", "vec": [0.1, 0.2]}
    await enable(monkeypatch, StubLayer(LAYER, enrichers=(
        Enrich("facts", provides=tuple(payload), payload=payload),)))
    rows = await pipeline_run(_NoCache())
    assert rows and all(row["ext"] == {LAYER: payload} for row in rows)


async def test_what_a_feature_provider_reads_stays_off_the_rows(pipeline_run, monkeypatch):
    payload = {"lead_ids": [7], "mood": "dark", "vec": [0.1, 0.2]}
    reads_vectors = Features(requires=(f"{LAYER}.vec",))
    await enable(monkeypatch, StubLayer(LAYER, enrichers=(
        Enrich("facts", provides=tuple(payload), payload=payload),), features=(reads_vectors,)))
    assert _Svc.layers.provider_inputs == {(LAYER, "vec")}
    rows = await pipeline_run(_NoCache())
    # `vec` is scoring input: not in the result list, not in the cache.
    assert all(row["ext"] == {LAYER: {"lead_ids": [7], "mood": "dark"}} for row in rows)


async def test_a_layer_whose_everything_is_scoring_input_adds_nothing_to_the_rows(
        pipeline_run, monkeypatch):
    reads_all = Features(requires=(f"{LAYER}.vec", f"{LAYER}.lead_ids"))
    await enable(monkeypatch, StubLayer(LAYER, enrichers=(
        Enrich("facts", provides=("vec", "lead_ids"), payload={"vec": [0.1], "lead_ids": [7]}),),
        features=(reads_all,)))
    rows = await pipeline_run(_NoCache())
    assert rows and all("ext" not in row for row in rows)


async def test_without_layers_no_row_carries_ext(pipeline_run, monkeypatch):
    rows = await pipeline_run(_NoCache())
    assert rows and all("ext" not in row for row in rows)


async def test_a_failing_enricher_costs_only_that_layer(pipeline_run, monkeypatch):
    plain = await pipeline_run(_NoCache())
    calls = []

    async def refuse(ctx, keys):
        calls.append(keys)
        raise RuntimeError("relation does not exist")

    async def fine(ctx, keys):
        return {key: {"k": 1} for key in keys}

    await enable(monkeypatch,
                 StubLayer("broken", enrichers=(Enrich("e", hook=refuse),)),
                 StubLayer(LAYER, enrichers=(Enrich("ok", hook=fine),)))
    rows = await pipeline_run(_NoCache())

    assert len(calls) == 2  # it was tried, once per side
    assert [(r["tmdb_id"], r["score"]) for r in rows] == [(r["tmdb_id"], r["score"])
                                                         for r in plain]
    assert all(row["ext"] == {LAYER: {"k": 1}} for row in rows)  # the other layer is whole
    stats = metrics.snapshot()["layers"]
    assert stats["broken"]["enricher:e"]["error"] == 2
    assert stats[LAYER]["enricher:ok"]["ok"] == 2


@pytest.mark.parametrize("answer", [
    [],                                # not a mapping
    {5: {"k": 1}},                     # a key that is not a pair
    {(1, "movie"): 7},                 # a payload that is not a mapping
    {(1, "movie"): {"k": {1, 2}}},     # a value the cache could not hold
    {"ext": object()},                 # an object
])
async def test_a_bad_shape_is_counted_and_changes_nothing(pipeline_run, monkeypatch, answer):
    def answering(value):
        async def hook(ctx, keys):
            return value

        return hook

    plain = await pipeline_run(_NoCache())
    await enable(monkeypatch, StubLayer(LAYER, enrichers=(Enrich("e", hook=answering(answer)),)))
    rows = await pipeline_run(_NoCache())
    assert [(r["tmdb_id"], r["score"]) for r in rows] == [(r["tmdb_id"], r["score"])
                                                         for r in plain]
    assert all("ext" not in row for row in rows)
    assert metrics.snapshot()["layers"][LAYER]["enricher:e"]["shape"] == 2


async def test_a_hit_runs_no_enricher_and_the_rows_keep_their_ext(pipeline_run, monkeypatch):
    calls = []

    async def spy(ctx, keys):
        calls.append(keys)
        return {key: {"k": 1} for key in keys}

    await enable(monkeypatch, StubLayer(LAYER, enrichers=(Enrich("e", hook=spy),)))
    cache = cache_mod._TTLCache()
    first = await pipeline_run(cache)
    metrics.reset()
    second = await pipeline_run(cache)

    assert [s for s in metrics.snapshot()["stages"]] == HIT
    assert len(calls) == 2  # only the compute ran them
    assert exts(second) == exts(first) and all(row["ext"] == {LAYER: {"k": 1}} for row in second)


async def test_a_layer_that_did_not_ask_sees_no_user(pipeline_run, monkeypatch):
    quiet_user_passes(monkeypatch)
    seen = []

    async def spy(ctx, keys):
        seen.append(ctx)
        return {}

    await enable(monkeypatch, StubLayer(LAYER, enrichers=(Enrich("e", hook=spy),)))
    # exclusions are given, so the per-user prefetch has nothing to query
    await pipeline_run(_NoCache(), user_id=42, exclude=set(),
                       user_context={"exclusions": set()})
    ctx = seen[0]
    assert isinstance(ctx.pool, ReadOnlyPool)
    assert ctx.request.user_id is None and ctx.request.exclude is None
    assert ctx.request.user_context is None
    assert ctx.config == {} and ctx.request.tmdb_ids == [27205]


# --- the pieces on their own -------------------------------------------------


async def state_with(*layers, seeds=((1, "movie"), (2, "tv")), candidates=()):
    st = SimilarState(
        req=resolve_request([seed[0] for seed in seeds]),
        seed_infos=[{"id": i, "media_type": m} for i, m in seeds],
        candidates=[{"id": i, "media_type": m} for i, m in candidates],
    )
    st.layers = await reg.build_registry(None, list(layers))
    return st


NO_POOL = SimpleNamespace(pool=None)


async def test_the_seeds_get_their_ext_in_stage_3():
    payload = {"k": 1}
    st = await state_with(StubLayer(LAYER, enrichers=(
        Enrich("e", scope="seed", provides=("k",), payload=payload),)))
    await hooks.enrich_seeds(NO_POOL, st)
    assert [s["ext"] for s in st.seed_infos] == [{LAYER: payload}, {LAYER: payload}]
    assert st.layer_run is not None and not st.layer_run.degraded


async def test_a_candidate_enricher_leaves_the_seeds_alone_and_vice_versa():
    st = await state_with(StubLayer(LAYER, enrichers=(
        Enrich("seed_only", scope="seed", payload={"k": 1}),
        Enrich("cand_only", scope="candidate", payload={"k": 2}),
    )), candidates=((3, "movie"),))
    await hooks.enrich_seeds(NO_POOL, st)
    await hooks.enrich_candidates(NO_POOL, st)
    assert [s["ext"] for s in st.seed_infos] == [{LAYER: {"k": 1}}] * 2
    assert [c["ext"] for c in st.candidates] == [{LAYER: {"k": 2}}]


async def test_two_layers_write_side_by_side():
    one = StubLayer("one", enrichers=(Enrich("a", scope="seed", payload={"k": 1}),))
    two = StubLayer("two", enrichers=(Enrich("b", scope="seed", payload={"k": 2}),))
    st = await state_with(one, two)
    await hooks.enrich_seeds(NO_POOL, st)
    assert st.seed_infos[0]["ext"] == {"one": {"k": 1}, "two": {"k": 2}}


async def test_a_key_the_engine_did_not_ask_for_is_ignored():
    async def odd(ctx, keys):
        return {(999, "movie"): {"k": 1}, keys[0]: {"k": 2}}

    st = await state_with(StubLayer(LAYER, enrichers=(Enrich("e", scope="seed", hook=odd),)))
    await hooks.enrich_seeds(NO_POOL, st)
    assert st.seed_infos[0]["ext"] == {LAYER: {"k": 2}}
    assert "ext" not in st.seed_infos[1]  # nothing came back for it


def test_as_enriched_names_what_is_wrong():
    with pytest.raises(LayerValueError, match="must return a mapping keyed by"):
        hooks.as_enriched([("x", {})])
    with pytest.raises(LayerValueError, match="key 5, which is not"):
        hooks.as_enriched({5: {}})
    with pytest.raises(LayerValueError, match=r"returned int for \(1, 'movie'\), not a mapping"):
        hooks.as_enriched({(1, "movie"): 7})
    with pytest.raises(LayerValueError, match=r"ext\[1/movie\].k: set is not JSON"):
        hooks.as_enriched({(1, "movie"): {"k": {1}}})


def test_as_enriched_takes_the_forms_a_layer_might_reasonably_use():
    # A tuple becomes a list (the cache's own type); None is "nothing for this one";
    # an id that arrives as text is still an id.
    assert hooks.as_enriched({(1, "movie"): {"k": (1, 2)}, (2, "tv"): None}) == {
        (1, "movie"): {"k": [1, 2]}}
    assert hooks.as_enriched({("7", "movie"): {}}) == {(7, "movie"): {}}
