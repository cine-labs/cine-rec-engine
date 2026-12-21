"""The Rerankers in the pipeline (cine_rec_engine/layers/hooks.py): in
stage 8 among the engine's own four steps by `order`, in stage 9 before
the limit — on a cache hit as on a fresh compute.

The state objects are built by hand, as in test_similar_rerank; the
pipeline-level tests at the end run the snapshot harness's catalog."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
import math
import time
from types import SimpleNamespace

import pytest

import pipeline_harness
from cine_rec_engine import metrics
from cine_rec_engine.layers import hooks
from cine_rec_engine.layers import registry as reg
from cine_rec_engine.layers.runtime import LayerValueError, ReadOnlyPool
from cine_rec_engine.similar import seam
from cine_rec_engine.similar.personalize import personalize
from cine_rec_engine.similar import rerank as stage
from cine_rec_engine.similar.resolve import resolve_request
from cine_rec_engine.similar.state import SimilarState
from layer_stubs import NoopLayer, Rerank, StubLayer
from test_similar_pipeline import COMPUTE, HIT, _NoCache

LAYER = "order_layer"
CORE = ("dedup_same_story", "auteur_decay", "genre_mismatch_auteur", "mmr_select")


def row(i, score, **extra) -> dict:
    return {"tmdb_id": i, "score": score, "media_type": "movie", "genres": ["Crime"],
            "director_ids": [], "collection_id": None, "title_en": f"Title {i}",
            "release_year": 2000 + i, **extra}


def rows_of(*scores) -> list:
    return [row(i + 1, score) for i, score in enumerate(scores)]


PLAIN = [(1, 3.0), (2, 2.0), (3, 1.0)]  # what every state below starts from


def still() -> float:
    """A clock that never moves: no budget runs out and no deadline
    passes, whatever the runner is doing between two calls."""
    return 0.0


async def state_with(*layers, limit=None, clock=still) -> SimilarState:
    """The state stage 8 sees. Its layers run on a clock that stands
    still, so a pause on a loaded runner cannot skip a hook for lack of
    budget; the tests about real limits pass `clock=time.monotonic`."""
    st = SimilarState(
        req=resolve_request([155], limit=limit),
        seed_infos=[{"id": 155, "media_type": "movie", "genres": ["Crime"],
                     "director_ids": []}],
        enriched={},
    )
    st.results = rows_of(3.0, 2.0, 1.0)
    st.layers = await reg.build_registry(None, list(layers))
    st.layers.runtime.clock = clock
    return st


def layer(*rerankers, **more) -> StubLayer:
    return StubLayer(LAYER, rerankers=rerankers, **more)


def as_list(st) -> list:
    return [(r["tmdb_id"], r["score"]) for r in st.results]


def ids(st) -> list:
    return [r["tmdb_id"] for r in st.results]


def stats(layer_name=LAYER) -> dict:
    return metrics.snapshot()["layers"][layer_name]


def recording(name, trail):
    """A reranker hook that notes `name` and changes nothing."""
    def hook(ctx, rows):
        trail.append(name)
        return rows
    return hook


def spy_the_core(monkeypatch, trail) -> None:
    """The engine's four steps as no-ops that note their names."""
    for name in CORE:
        monkeypatch.setattr(stage, name, lambda st, *args, _name=name: trail.append(_name))


@pytest.fixture(autouse=True)
def fresh_metrics():
    metrics.reset()
    yield
    metrics.reset()


# --- stage 8: among the engine's steps ---------------------------------------


async def test_without_a_layer_reranker_the_core_runs_untouched(monkeypatch):
    trail = []
    spy_the_core(monkeypatch, trail)
    st = await state_with(layer())  # a layer, but no reranker of its own
    await hooks.rerank(SimpleNamespace(pool=None), st)
    assert trail == list(CORE)
    assert as_list(st) == PLAIN and metrics.snapshot()["layers"] == {}


async def test_a_post_cache_reranker_leaves_stage_8_to_the_core(monkeypatch):
    trail = []
    spy_the_core(monkeypatch, trail)
    st = await state_with(layer(Rerank("mine", stage="post_cache")))
    await hooks.rerank(SimpleNamespace(pool=None), st)
    assert trail == list(CORE) and metrics.snapshot()["layers"] == {}


async def test_order_places_a_reranker_among_the_engine_steps(monkeypatch):
    trail = []
    spy_the_core(monkeypatch, trail)
    st = await state_with(layer(
        Rerank("last", order=400, hook=recording("last:400", trail)),
        Rerank("first", order=50, hook=recording("first:50", trail)),
        Rerank("same", order=400, hook=recording("same:400", trail)),
        Rerank("mid", order=250, hook=recording("mid:250", trail)),
    ))
    await hooks.rerank(SimpleNamespace(pool=None), st)
    assert trail == ["first:50", "dedup_same_story", "auteur_decay", "mid:250",
                     "genre_mismatch_auteur", "mmr_select", "last:400", "same:400"]


async def test_what_a_reranker_returns_replaces_the_rows_and_the_later_steps_see_it(
        monkeypatch):
    seen = {}

    def demote(ctx, rows):
        seen["handed"] = [(r["tmdb_id"], r["score"]) for r in rows]
        for r in rows:  # in place, and the same list back — person_dna's form
            r["score"] *= 0.1
        rows.reverse()
        return rows

    cut = []
    monkeypatch.setattr(stage.seam, "mmr_order",
                        lambda rows, lam, limit: cut.append([r["tmdb_id"] for r in rows])
                        or rows[:limit])
    st = await state_with(layer(Rerank("demote", order=250, hook=demote)), limit=2)
    originals = list(st.results)
    await hooks.rerank(SimpleNamespace(pool=None), st)

    assert seen["handed"] == PLAIN
    assert ids(st) == [3, 2] and cut == [[3, 2, 1]]  # MMR ranked the list it left
    assert [r["score"] for r in originals] == [3.0, 2.0, 1.0]  # the rows were copies
    assert set(map(id, st.results)).isdisjoint(map(id, originals))


async def test_a_reranker_may_return_another_list_with_rows_moved_and_dropped():
    def top_two(ctx, rows):
        return sorted(rows, key=lambda r: -r["score"])[:2]

    st = await state_with(layer(Rerank("cut", order=400, hook=top_two)))
    await hooks.rerank(SimpleNamespace(pool=None), st)
    assert as_list(st) == [(1, 3.0), (2, 2.0)]


async def test_returning_none_counts_as_the_rows_as_it_left_them():
    def in_place(ctx, rows):
        for r in rows:
            r["score"] = 1.0

    st = await state_with(layer(Rerank("flat", order=250, hook=in_place)))
    await hooks.rerank(SimpleNamespace(pool=None), st)
    assert as_list(st) == [(1, 1.0), (2, 1.0), (3, 1.0)]
    assert stats()["reranker:flat"]["ok"] == 1


async def test_a_reranker_is_handed_a_context():
    seen = {}

    def spy(ctx, rows):
        seen["ctx"] = ctx
        return rows

    st = await state_with(layer(Rerank("spy", hook=spy)))
    await hooks.rerank(SimpleNamespace(pool=None), st)
    assert isinstance(seen["ctx"].pool, ReadOnlyPool)
    assert seen["ctx"].request.tmdb_ids == [155] and seen["ctx"].config == {}


# --- replacing an engine step --------------------------------------------------


async def test_a_reranker_that_replaces_an_engine_step_runs_in_its_place(monkeypatch):
    trail = []
    monkeypatch.setattr(stage.seam, "mmr_order",
                        lambda rows, lam, limit: trail.append("mmr_order") or rows[:limit])

    def instead(ctx, rows):
        trail.append("instead")
        return rows[:2]

    plain = await state_with(layer(), limit=2)
    await hooks.rerank(SimpleNamespace(pool=None), plain)
    assert trail == ["mmr_order"]  # the engine's MMR would have run

    trail.clear()
    st = await state_with(layer(Rerank("instead", order=10, replaces="core.mmr",
                                       hook=instead)), limit=2)
    await hooks.rerank(SimpleNamespace(pool=None), st)
    assert trail == ["instead"]  # at 400, whatever its own order says, and no MMR
    assert ids(st) == [1, 2]


async def test_a_replaced_step_leaves_nothing_of_its_own_behind(monkeypatch):
    trail = []
    spy_the_core(monkeypatch, trail)
    st = await state_with(layer(Rerank("instead", replaces="core.auteur_decay",
                                       hook=recording("instead", trail))))
    await hooks.rerank(SimpleNamespace(pool=None), st)
    assert trail == ["dedup_same_story", "instead", "genre_mismatch_auteur", "mmr_select"]


# --- what may not come back ----------------------------------------------------


def editing(answer):
    """A hook that edits every row in place before it answers: none of the
    answers below may let those edits reach the list."""
    def hook(ctx, rows):
        for r in rows:
            r["score"] = 0.5
            r["touched"] = True
        return answer(rows)
    return hook


def no_score(rows):
    """The first row back without its score."""
    return [{k: v for k, v in rows[0].items() if k != "score"}] + rows[1:]


@pytest.mark.parametrize("answer", [
    lambda rows: rows + [row(99, 9.0)],                   # a row that was never handed
    lambda rows: rows + [rows[0]],                        # a row twice over
    lambda rows: [dict(rows[0], score=math.nan)] + rows[1:],
    lambda rows: [dict(rows[0], score=math.inf)] + rows[1:],
    lambda rows: [dict(rows[0], score="9")] + rows[1:],
    lambda rows: [dict(rows[0], score=True)] + rows[1:],
    no_score,                                            # a row with no score at all
    lambda rows: {"rows": rows},                          # not a list
    lambda rows: 7,
    lambda rows: [7] + rows[1:],                          # something that is not a row
])
async def test_an_answer_outside_the_rows_it_was_handed_is_a_failure_of_shape(answer):
    st = await state_with(layer(Rerank("odd", order=50, hook=editing(answer))))
    await hooks.rerank(SimpleNamespace(pool=None), st)
    assert as_list(st) == PLAIN and "touched" not in st.results[0]
    assert stats()["reranker:odd"]["shape"] == 1 and st.layer_run.degraded


def test_a_movie_and_a_series_sharing_an_id_are_two_rows_to_a_reranker():
    handed = [row(42, 3.0), row(42, 2.0, media_type="tv")]

    assert hooks.as_reranked(handed[::-1], handed) == handed[::-1]
    assert hooks.as_reranked(handed[1:], handed) == handed[1:]  # dropping one is fine


def test_as_reranked_names_what_is_wrong():
    handed = rows_of(3.0, 2.0)
    with pytest.raises(LayerValueError, match="which is not a row it was handed"):
        hooks.as_reranked(handed + [row(9, 9.0)], handed)
    with pytest.raises(LayerValueError, match=r"tmdb_id 1 \(movie\) twice"):
        hooks.as_reranked(handed + [handed[0]], handed)
    with pytest.raises(LayerValueError, match=r"tmdb_id 1 \(tv\), which is not a row"):
        hooks.as_reranked([dict(handed[0], media_type="tv"), handed[1]], handed)
    with pytest.raises(LayerValueError, match=r"left tmdb_id 1 with the score nan"):
        hooks.as_reranked([dict(handed[0], score=math.nan), handed[1]], handed)
    with pytest.raises(LayerValueError, match="got dict"):
        hooks.as_reranked({"a": 1}, handed)
    with pytest.raises(LayerValueError, match="returned 7: not a row"):
        hooks.as_reranked([7, handed[1]], handed)
    assert hooks.as_reranked(None, handed) == handed      # edited in place
    assert hooks.as_reranked(tuple(handed), handed) == handed  # a tuple is a list here


async def test_a_reranker_that_raises_costs_only_its_layer():
    def boom(ctx, rows):
        raise RuntimeError("model not loaded")

    def fine(ctx, rows):
        return rows[:2]

    st = await state_with(
        StubLayer("broken", rerankers=(Rerank("bad", hook=boom),)),
        layer(Rerank("good", order=400, hook=fine)),
    )
    await hooks.rerank(SimpleNamespace(pool=None), st)
    assert ids(st) == [1, 2]
    assert metrics.snapshot()["layers"]["broken"]["reranker:bad"]["error"] == 1
    assert stats()["reranker:good"]["ok"] == 1


@pytest.mark.parametrize("offload, outcome", [(False, "overrun"), (True, "timeout")])
async def test_a_reranker_that_overruns_is_abandoned(offload, outcome):
    def slow(ctx, rows):
        time.sleep(0.05 if offload else 0.02)  # compute has 5 ms
        return rows[:1]

    reranker = Rerank("slow", order=250, hook=slow)
    reranker.offload = offload
    st = await state_with(layer(reranker), clock=time.monotonic)
    await hooks.rerank(SimpleNamespace(pool=None), st)
    assert as_list(st) == PLAIN and stats()["reranker:slow"][outcome] == 1
    if offload:
        await asyncio.sleep(0.1)  # let the abandoned thread finish before the loop closes


# --- stage 9: after the cache, before the limit ----------------------------------


class Nine(SimpleNamespace):
    """A service as `personalize` needs it: the layers, and a per-user
    pass that drops what the user watched."""


async def nine_with(*rerankers, limit=None, **more):
    async def filters(rows, merged, seed_ids, blocked=None):
        return [r for r in rows if r["tmdb_id"] not in (merged or ())]

    async def tilt(rows, user_id, model_key, context=None):
        return rows

    registry = await reg.build_registry(None, [layer(*rerankers, **more)])
    svc = Nine(pool=None, layers=registry, _apply_user_filters=filters, _apply_user_tilt=tilt)
    return svc, resolve_request([155], limit=limit), registry


def reversing(trail=None):
    """A reranker hook that notes the ids it was handed and reverses them."""
    def hook(ctx, rows):
        if trail is not None:
            trail.append([r["tmdb_id"] for r in rows])
        return rows[::-1]
    return hook


async def test_a_post_cache_reranker_runs_before_the_limit(monkeypatch):
    cut = []
    monkeypatch.setattr(seam, "balance_by_media_type",
                        lambda rows, ratio, limit: cut.append([r["tmdb_id"] for r in rows])
                        or rows[:limit])
    seen = []
    svc, req, _ = await nine_with(Rerank("flip", stage="post_cache", hook=reversing(seen)),
                                  limit=2)
    out = await personalize(svc, req, {}, rows_of(3.0, 2.0, 1.0), 1.0)
    assert seen == [[1, 2, 3]]  # the whole list, not the cut one
    assert cut == [[3, 2, 1]] and [r["tmdb_id"] for r in out] == [3, 2]


async def test_it_runs_after_the_users_own_pass():
    seen = []

    async def filters(rows, merged, seed_ids, blocked=None):
        return [r for r in rows if r["tmdb_id"] != 9]

    svc, req, _ = await nine_with(Rerank("flip", stage="post_cache", hook=reversing(seen)))
    svc._apply_user_filters = filters
    rows = rows_of(3.0, 2.0, 1.0) + [row(9, 9.0)]
    out = await personalize(svc, replace(req, exclude={9}, user_id=42), {}, rows, 1.0)
    assert seen == [[1, 2, 3]] and [r["tmdb_id"] for r in out] == [3, 2, 1]


async def test_post_cache_rerankers_run_in_order_and_only_there():
    trail = []
    svc, req, registry = await nine_with(
        Rerank("late", stage="post_cache", order=900, hook=recording("late", trail)),
        Rerank("soon", stage="post_cache", order=5, hook=recording("soon", trail)),
        Rerank("early", order=5, hook=recording("early", trail)),  # pre_cache
    )
    assert [r.name for _, r in registry.rerankers_post] == ["soon", "late"]
    await personalize(svc, req, {}, rows_of(3.0, 2.0, 1.0), 1.0)
    assert trail == ["soon", "late"]
    core = await state_with(layer(
        Rerank("early", order=5, hook=recording("early", trail)),
        Rerank("soon", stage="post_cache", order=5, hook=recording("soon", trail)),
        Rerank("late", stage="post_cache", order=900, hook=recording("late", trail)),
    ))
    trail.clear()
    await hooks.rerank(SimpleNamespace(pool=None), core)
    assert trail == ["early"]  # stage 8 never runs a post_cache reranker


async def test_a_post_cache_reranker_sees_the_user_only_when_the_layer_asked():
    seen = []

    def who(ctx, rows):
        seen.append(ctx.request.user_id)
        return rows

    asked, req, _ = await nine_with(Rerank("mine", stage="post_cache", hook=who),
                                    reads_user_data=True)
    quiet, _, _ = await nine_with(Rerank("theirs", stage="post_cache", hook=who))
    req = replace(req, exclude=set(), user_id=42)
    await personalize(asked, req, {}, rows_of(3.0), 1.0)
    await personalize(quiet, req, {}, rows_of(3.0), 1.0)
    assert seen == [42, None]


async def test_a_failing_post_cache_reranker_leaves_the_list_and_marks_the_answer():
    def boom(ctx, rows):
        raise RuntimeError("profile service down")

    svc, req, _ = await nine_with(Rerank("bad", stage="post_cache", hook=boom))
    rows = rows_of(3.0, 2.0, 1.0)
    out = await personalize(svc, req, {}, rows, 1.0)
    assert out is rows and stats()["reranker:bad"]["error"] == 1


async def test_nothing_to_rank_means_no_call():
    spy = Rerank("flip", stage="post_cache", hook=reversing())
    svc, req, _ = await nine_with(spy)
    assert await personalize(svc, req, {}, [], 1.0) == []
    assert spy.calls == 0 and metrics.snapshot()["layers"] == {}


# --- what the registry accepts ---------------------------------------------------


def test_the_registry_names_the_step_a_reranker_may_replace():
    bogus = layer(Rerank("r", replaces="core.nothing"))
    assert reg.layer_problems(bogus) == [
        "rerankers()['r']: replaces 'core.nothing' must be None or one of core.dedup,"
        " core.auteur_decay, core.genre_auteur, core.mmr"]
    late = layer(Rerank("r", stage="post_cache", replaces="core.mmr"))
    assert reg.layer_problems(late) == [
        "rerankers()['r']: replaces 'core.mmr', but only a pre_cache reranker can —"
        " the engine's steps run before the cache"]
    assert reg.layer_problems(layer(Rerank("r", replaces="core.mmr"))) == []


async def test_the_registry_sorts_each_stage_by_order():
    registry = await reg.build_registry(None, [layer(
        Rerank("d", stage="post_cache", order=9),
        Rerank("b", order=300),
        Rerank("a", order=50),
        Rerank("c", order=300),
    )])
    names = lambda kind: [r.name for _, r in kind]  # noqa: E731
    assert names(registry.rerankers_pre) == ["a", "b", "c"]  # ties keep the registry's order
    assert names(registry.rerankers_post) == ["d"]
    assert reg.LayerRegistry.EMPTY.rerankers_pre == ()
    assert reg.LayerRegistry.EMPTY.rerankers_post == ()


# --- through the pipeline ---------------------------------------------------------


@pytest.fixture()
async def pipeline_run(monkeypatch):
    return pipeline_harness.caller(monkeypatch)


class JsonCache:
    """One entry, stored and read back as JSON — the shape of the real ones."""

    def __init__(self) -> None:
        self.stored = None
        self.ttl = None

    async def get(self, key):
        return json.loads(self.stored) if self.stored else None

    async def set(self, key, value, ttl=None):
        self.stored, self.ttl = json.dumps(value), ttl


async def test_the_zero_layer_changes_nothing(pipeline_run, monkeypatch):
    plain = await pipeline_run(_NoCache())
    await pipeline_harness.enable_layers(monkeypatch, NoopLayer())
    same = await pipeline_run(_NoCache())
    assert [(r["tmdb_id"], r["score"]) for r in same] == [(r["tmdb_id"], r["score"])
                                                         for r in plain]
    ran = metrics.snapshot()["layers"]["noop"]
    assert ran["reranker:same"]["ok"] == 1  # it ran, between the engine's steps
    assert [s for s in metrics.snapshot()["stages"]] == COMPUTE  # no stage of its own


async def test_a_pre_cache_reranker_decides_what_reaches_the_list_and_the_cache(
        pipeline_run, monkeypatch):
    plain = await pipeline_run(_NoCache())
    plain_ids = [r["tmdb_id"] for r in plain]
    plain_scores = {r["tmdb_id"]: r["score"] for r in plain}
    handed = set()  # the (tmdb_id, media_type) it was handed

    def odds_only(ctx, rows):
        handed.update((r["tmdb_id"], r["media_type"]) for r in rows)
        return [r for r in rows if r["tmdb_id"] % 2]

    cache = JsonCache()
    # 250: where person_dna's own reranker runs — after the engine's decays
    await pipeline_harness.enable_layers(monkeypatch, layer(Rerank("odds", order=250,
                                                                  hook=odds_only)))
    rows = await pipeline_run(cache)

    # A movie seed: the balance in stage 9 drops the tv rows, reranker or not
    assert {i for i, _ in handed} - set(plain_ids) == {i for i, m in handed if m != "movie"}
    assert [r["tmdb_id"] for r in rows] == [i for i in plain_ids if i % 2]
    assert all(r["score"] == plain_scores[r["tmdb_id"]] for r in rows)  # it moved no score
    stored = [r["tmdb_id"] for r in json.loads(cache.stored)["results"]]
    assert stored == [r["tmdb_id"] for r in rows]  # the list as it left stage 8
    assert stats()["reranker:odds"]["ok"] == 1


async def test_a_post_cache_reranker_runs_on_a_hit_and_never_reaches_the_cache(
        pipeline_run, monkeypatch):
    drop_top = Rerank("drop_top", stage="post_cache", hook=lambda ctx, rows: rows[1:])
    await pipeline_harness.enable_layers(monkeypatch, layer(drop_top))
    cache = JsonCache()

    fresh = [r["tmdb_id"] for r in await pipeline_run(cache)]
    metrics.reset()
    hit = [r["tmdb_id"] for r in await pipeline_run(cache)]

    stored = [r["tmdb_id"] for r in json.loads(cache.stored)["results"]]
    assert stored[0] not in fresh  # the first row was dropped for the user
    assert hit == fresh and drop_top.calls == 2  # once per request, the cached one included
    assert [s for s in metrics.snapshot()["stages"]] == HIT
    await pipeline_harness.enable_layers(monkeypatch)  # and without the reranker it is back
    assert (await pipeline_run(_NoCache()))[0]["tmdb_id"] == stored[0]


async def test_a_broken_reranker_changes_nothing(pipeline_run, monkeypatch):
    plain = await pipeline_run(_NoCache())

    def corrupt(ctx, rows):
        return rows + [{"tmdb_id": 999, "score": 99.0}]

    for staged in ("pre_cache", "post_cache"):
        metrics.reset()
        await pipeline_harness.enable_layers(monkeypatch, layer(
            Rerank("odd", stage=staged, hook=corrupt)))
        same = await pipeline_run(_NoCache())
        assert [(r["tmdb_id"], r["score"]) for r in same] == [(r["tmdb_id"], r["score"])
                                                             for r in plain]
        assert metrics.snapshot()["layers"][LAYER]["reranker:odd"]["shape"] == 1
