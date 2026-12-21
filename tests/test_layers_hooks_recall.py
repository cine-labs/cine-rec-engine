"""The recall channels in the pipeline (cine_rec_engine/layers/hooks.py,
stage 4): what a channel may return, the one query that completes its
rows, where they land in the merge, and the seats the prefilter reserves
for them.

The core's recall is stubbed in the unit tests; the pipeline-level tests
at the end run the snapshot harness's catalog."""

from __future__ import annotations

import re
from types import SimpleNamespace

import pytest

import pipeline_harness
import snapshot_harness as h
from cine_rec_engine import metrics, queries
from cine_rec_engine.layers import hooks
from cine_rec_engine.layers import registry as reg
from cine_rec_engine.layers.api import Recalled
from cine_rec_engine.similar.resolve import resolve_request
from cine_rec_engine.similar.state import SimilarState
from layer_stubs import Channel, NoopLayer, StubLayer
from test_similar_pipeline import COMPUTE, _NoCache

NO_POOL = SimpleNamespace(pool=None)
LAYER = "kindred_layer"
CHANNEL = f"{LAYER}.kindred"


def trow(i, media_type="movie", rating=7.0, genres=("Crime",), **more) -> dict:
    return {"id": i, "media_type": media_type, "title": f"Title {i}", "title_en": f"Title {i}",
            "overview": "a story", "overview_en": "a story", "genres": list(genres),
            "vote_average": rating, "vote_count": 1000, "popularity": 10.0,
            "poster_path": None, "collection_id": None, "release_year": 2001, **more}


CATALOG = {
    (201, "movie"): trow(201), (202, "movie"): trow(202, rating=4.0),
    (203, "tv"): trow(203, "tv"), (204, "movie"): trow(204),
    (205, "movie"): trow(205),
}


def hydrating(monkeypatch, catalog=CATALOG):
    """The engine's hydration query over a dict, and the keys it was asked."""
    asked = []

    async def hydrate(pool, keys):
        asked.append(list(keys))
        return [dict(catalog[key]) for key in keys if key in catalog]

    monkeypatch.setattr(queries, "hydrate_candidates", hydrate)
    return asked


def core_recall(monkeypatch, rows_by_seed, names=("genre",)):
    """The core's four channels, replaced by one channel that returns, for
    each seed, the rows given — a list of lists, one per seed."""

    async def recall_pool(svc, st):
        st.channel_rows = [list(rows_by_seed) for _ in names]
        st.channel_names = tuple(names)

    monkeypatch.setattr(hooks, "recall_pool", recall_pool)


async def state_with(*layers, seeds=((101, "movie"),)):
    st = SimilarState(
        req=resolve_request([seed[0] for seed in seeds]),
        seed_infos=[{"id": i, "media_type": m, "genres": ["Crime"]} for i, m in seeds],
        candidates=[],
    )
    st.layers = await reg.build_registry(None, list(layers))
    return st


def layer(*channels, **parts):
    return StubLayer(LAYER, channels=channels, **parts)


def keys(rows):
    return [(row["id"], row["media_type"]) for row in rows]


@pytest.fixture(autouse=True)
def fresh_metrics():
    metrics.reset()
    yield
    metrics.reset()


# --- what a channel may return -------------------------------------------------


def test_as_recalled_takes_the_three_forms_a_layer_might_use():
    got = hooks.as_recalled(
        [[Recalled((1, "movie"), 0.9), ((2, "movie"), 0.5), (3, "tv")],
         [Recalled((4, "movie"), None)]],
        n_seeds=2)
    assert got == [[((1, "movie"), 0.9), ((2, "movie"), 0.5), ((3, "tv"), None)],
                   [((4, "movie"), None)]]


@pytest.mark.parametrize("answer, fragment", [
    ([[Recalled((1, "movie"), 1.0)]], "one list per seed (2), got 1 lists"),
    (Recalled((1, "movie"), 1.0), "one list per seed (2), got Recalled"),
    (["x", []], "list for seed 0 is str, not a list"),
    ([["x"], []], "returned 'x': not a (tmdb_id, media_type) key"),
    ([[5], []], "returned 5: not a (tmdb_id, media_type) key"),
    ([[Recalled((1, "movie"), "high")], []], "the score 'high'"),
    ([[Recalled((1, "movie"), float("inf"))], []], "is not finite"),
])
def test_as_recalled_names_what_is_wrong(answer, fragment):
    with pytest.raises(hooks.LayerValueError, match=re.escape(fragment)):
        hooks.as_recalled(answer, n_seeds=2)


# --- the unit: recall + merge ---------------------------------------------------


async def test_without_a_layer_channel_the_core_recall_runs_untouched(monkeypatch):
    asked = []

    async def recall_pool(svc, st):
        asked.append(1)
        st.channel_rows, st.channel_names = [], ()

    monkeypatch.setattr(hooks, "recall_pool", recall_pool)
    st = await state_with(layer())
    await hooks.recall(NO_POOL, st)
    assert asked == [1]
    assert (st.candidates, st.layer_channel_names, st.layer_intake) == ([], (), {})


async def test_a_channel_becomes_a_column_after_the_cores(monkeypatch):
    hydrating(monkeypatch)
    core_recall(monkeypatch, [[CATALOG[(201, "movie")]]])
    st = await state_with(layer(Channel("kindred", rows=[(204, "movie")])))
    await hooks.recall(NO_POOL, st)

    assert st.channel_names == ("genre", CHANNEL)
    assert keys(st.candidates) == [(201, "movie"), (204, "movie")]  # the core's row first
    row = st.candidates[1]
    assert row["via"] == f"ext:{CHANNEL}"  # gate_exempt is the stub's default
    assert row["ext"] == {LAYER: {"recall_score": 1.0}}
    assert keys(st.layer_intake[CHANNEL]) == [(204, "movie")]
    assert st.seen_keys == {(201, "movie"), (204, "movie")}
    assert metrics.snapshot()["channels"][CHANNEL] == {
        "coverage": 1.0, "contributed": 1, "total": 1}


async def test_a_channel_that_is_not_gate_exempt_adds_no_via(monkeypatch):
    hydrating(monkeypatch)
    core_recall(monkeypatch, [[]])
    st = await state_with(layer(Channel("classic", gate_exempt=False, rows=[(204, "movie")])))
    await hooks.recall(NO_POOL, st)
    assert "via" not in st.candidates[0]
    assert st.candidates[0]["ext"] == {LAYER: {"recall_score": 1.0}}


async def test_every_channel_and_seed_is_completed_with_one_query(monkeypatch):
    asked = hydrating(monkeypatch)
    core_recall(monkeypatch, [[], []])
    st = await state_with(layer(
        Channel("a", rows=[(201, "movie"), (202, "movie")]),
        Channel("b", rows=[(202, "movie"), (203, "tv")]),
    ), seeds=((101, "movie"), (102, "movie")))
    await hooks.recall(NO_POOL, st)
    assert len(asked) == 1
    assert sorted(asked[0]) == [(201, "movie"), (202, "movie"), (203, "tv")]  # each key once


async def test_keys_outside_the_catalog_and_the_seeds_themselves_are_dropped(monkeypatch):
    hydrating(monkeypatch)
    core_recall(monkeypatch, [[]])
    st = await state_with(layer(
        Channel("c", rows=[(999, "movie"), (101, "movie"), (205, "movie")])))
    await hooks.recall(NO_POOL, st)
    assert keys(st.candidates) == [(205, "movie")]


async def test_no_more_than_max_per_seed(monkeypatch):
    hydrating(monkeypatch)
    core_recall(monkeypatch, [[]])
    rows = [(i, "movie") for i in (201, 202, 203, 204, 205)]
    st = await state_with(layer(Channel("c", rows=rows, max_per_seed=2)))
    await hooks.recall(NO_POOL, st)
    assert keys(st.candidates) == rows[:2]


async def test_a_key_recalled_for_two_seeds_is_one_row_with_its_best_score(monkeypatch):
    hydrating(monkeypatch)
    core_recall(monkeypatch, [[], []])

    async def scores(ctx, seeds):
        return [[Recalled((204, "movie"), 0.4 + 0.3 * i)] for i, _ in enumerate(seeds)]

    st = await state_with(layer(Channel("c", hook=scores)),
                          seeds=((101, "movie"), (102, "movie")))
    await hooks.recall(NO_POOL, st)
    assert keys(st.candidates) == [(204, "movie")]
    assert st.candidates[0]["ext"] == {LAYER: {"recall_score": 0.7}}
    assert [len(rows) for rows in st.channel_rows[1]] == [1, 1]  # listed under both seeds


async def test_the_merge_order_is_the_channel_order_then_the_registry_order(monkeypatch):
    hydrating(monkeypatch)
    core_recall(monkeypatch, [[]])
    late = Channel("late", order=300, rows=[(203, "tv"), (204, "movie")])
    early = Channel("early", order=200, rows=[(205, "movie"), (204, "movie")])
    st = await state_with(layer(late, early))  # declared the other way round
    await hooks.recall(NO_POOL, st)
    assert st.channel_names[1:] == (f"{LAYER}.early", f"{LAYER}.late")
    # 204 is in both: the earlier channel's row is the one that survives
    assert keys(st.candidates) == [(205, "movie"), (204, "movie"), (203, "tv")]
    assert st.candidates[1]["via"] == f"ext:{LAYER}.early"


async def test_the_core_wins_an_id_that_both_recalled(monkeypatch):
    hydrating(monkeypatch)
    core_row = dict(CATALOG[(201, "movie")], via="tmdb")
    core_recall(monkeypatch, [[core_row]])
    st = await state_with(layer(Channel("c", rows=[(201, "movie"), (204, "movie")])))
    await hooks.recall(NO_POOL, st)
    assert st.candidates[0] is core_row  # the core's row, with the core's via
    assert keys(st.layer_intake[f"{LAYER}.c"]) == [(204, "movie")]  # and no seat claimed


async def test_a_channel_that_fails_or_misshapes_adds_nothing(monkeypatch):
    hydrating(monkeypatch)
    core_recall(monkeypatch, [[CATALOG[(201, "movie")]]])

    async def boom(ctx, seeds):
        raise RuntimeError("relation does not exist")

    async def odd(ctx, seeds):
        return [[], []]  # two lists for one seed

    st = await state_with(layer(
        Channel("down", hook=boom),
        Channel("odd", hook=odd),
    ))
    await hooks.recall(NO_POOL, st)
    assert keys(st.candidates) == [(201, "movie")]
    stats = metrics.snapshot()["layers"][LAYER]
    assert stats["channel:down"]["error"] == 1 and stats["channel:odd"]["shape"] == 1
    assert st.layer_run.degraded


async def test_when_the_engine_cannot_complete_the_rows_nothing_is_added(monkeypatch):
    async def broken(pool, keys):
        raise RuntimeError("connection refused")

    monkeypatch.setattr(queries, "hydrate_candidates", broken)
    core_recall(monkeypatch, [[]])
    st = await state_with(layer(Channel("c", rows=[(204, "movie")])))
    await hooks.recall(NO_POOL, st)
    assert st.candidates == [] and st.channel_names == ("genre",)
    assert not st.layer_run.degraded  # the engine's own failure, not the layer's


# --- the seats the prefilter reserves ----------------------------------------------


async def test_reserve_intake_gives_each_channel_up_to_thirty_seats_past_the_floor(monkeypatch):
    many = {(300 + i, "movie"): trow(300 + i) for i in range(40)}
    catalog = {**CATALOG, **many, (333, "movie"): trow(333, rating=4.0)}  # under the floor
    hydrating(monkeypatch, catalog)
    core_recall(monkeypatch, [[]])
    rows = [key for key in sorted(many)]
    st = await state_with(layer(Channel("c", rows=rows, max_per_seed=100)))
    await hooks.recall(NO_POOL, st)
    assert len(st.candidates) == 40

    pool = list(st.candidates)
    st.candidates = []  # the core's own selection kept nothing of the core rows
    hooks.reserve_intake(st, pool)
    assert len(st.candidates) == hooks.RECALL_RESERVE == 30
    assert keys(st.candidates) == rows[:30]  # in the channel's own order


async def test_reserve_intake_skips_what_is_kept_filtered_out_or_under_the_floor(monkeypatch):
    hydrating(monkeypatch)
    core_recall(monkeypatch, [[]])
    st = await state_with(layer(
        Channel("c", rows=[(201, "movie"), (202, "movie"), (204, "movie")])))
    await hooks.recall(NO_POOL, st)
    by_id = {row["id"]: row for row in st.layer_intake[f"{LAYER}.c"]}

    st.candidates = [CATALOG[(205, "movie")], by_id[201]]  # 201 already kept by the selection
    survivors = [CATALOG[(205, "movie")], by_id[201], by_id[202]]  # 204 was filtered out
    hooks.reserve_intake(st, survivors)
    assert keys(st.candidates) == [(205, "movie"), (201, "movie")]  # 202: under the floor


async def test_a_channel_that_is_not_gate_exempt_seats_only_what_the_genre_gate_lets_through(
        monkeypatch):
    catalog = {**CATALOG,
               (206, "movie"): trow(206, genres=("Comedy",)),            # nothing in common
               (207, "movie"): trow(207, genres=("Crime", "Comedy"))}
    hydrating(monkeypatch, catalog)
    core_recall(monkeypatch, [[]])
    st = await state_with(layer(Channel("c", gate_exempt=False,
                                        rows=[(206, "movie"), (207, "movie"), (204, "movie")])))
    await hooks.recall(NO_POOL, st)
    assert all("via" not in row for row in st.candidates)
    pool = list(st.candidates)
    st.candidates = []  # the core's selection keeps nothing: every row is the layer's
    hooks.reserve_intake(st, pool)
    assert keys(st.candidates) == [(207, "movie"), (204, "movie")]  # 206 would score 0


async def test_reserve_intake_is_nothing_without_layer_channels():
    st = SimilarState(req=resolve_request([1]), candidates=[])
    hooks.reserve_intake(st, [CATALOG[(201, "movie")]])
    assert st.candidates == []


# --- through the pipeline ---------------------------------------------------------


@pytest.fixture()
async def pipeline_run(monkeypatch):
    return pipeline_harness.caller(monkeypatch)


async def twins_of(pipeline_run, n):
    """`n` catalog rows the seed loves, copied under ids no core channel
    knows and under titles of their own (so the same-story dedup keeps them)."""
    catalog = h.FakeCatalog()
    out = {}
    for row in await pipeline_run(_NoCache()):
        twin = dict(catalog._row((row["tmdb_id"], row["media_type"])))
        twin_id = 1_000_000 + len(out)
        twin.update(id=twin_id, title=f"Twin {twin_id}", title_en=f"Twin {twin_id}",
                    collection_id=None)
        out[(twin_id, twin["media_type"])] = twin
        if len(out) >= n:
            break
    return out


def hydrating_twins(monkeypatch, twins):
    async def hydrate(pool, keys):
        return [dict(twins[key]) for key in keys if key in twins]

    monkeypatch.setattr(queries, "hydrate_candidates", hydrate)


async def test_a_channel_brings_titles_the_core_never_recalled(pipeline_run, monkeypatch):
    plain = await pipeline_run(_NoCache())
    twins = await twins_of(pipeline_run, 5)
    hydrating_twins(monkeypatch, twins)
    await pipeline_harness.enable_layers(monkeypatch, layer(
        Channel("kindred", rows=list(twins))))
    rows = await pipeline_run(_NoCache())

    brought = [row for row in rows if row["tmdb_id"] in {key[0] for key in twins}]
    assert len(brought) == 5  # they scored against the seed, and they are on the list
    assert all(row["ext"] == {LAYER: {"recall_score": 1.0}} for row in brought)
    # the core's own rows that are still on the list keep their scores
    plain_scores = {row["tmdb_id"]: row["score"] for row in plain}
    for row in rows:
        if row["tmdb_id"] in plain_scores:
            assert row["score"] == plain_scores[row["tmdb_id"]]
    assert metrics.snapshot()["channels"][CHANNEL] == {
        "coverage": 1.0, "contributed": 1, "total": 1}
    assert [s for s in metrics.snapshot()["stages"]] == COMPUTE


@pytest.mark.parametrize("recalled, seated", [(10, 10), (60, 30)])
async def test_the_reserved_intake_is_capped_at_thirty_per_channel(
        pipeline_run, monkeypatch, recalled, seated):
    twins = await twins_of(pipeline_run, 5)
    extra = {(2_000_000 + i, "movie"): dict(next(iter(twins.values())), id=2_000_000 + i,
                                             title=f"Extra {i}", title_en=f"Extra {i}")
             for i in range(recalled)}
    wanted = list(extra)[:recalled]
    hydrating_twins(monkeypatch, extra)
    counting, seen = counting_provider()
    await pipeline_harness.enable_layers(monkeypatch, StubLayer(
        LAYER, channels=(Channel("kindred", rows=wanted, max_per_seed=100),),
        features=(counting,)))
    await pipeline_run(_NoCache())
    assert seen["layer_rows"] == seated  # RECALL_RESERVE seats, never more


def counting_provider():
    """A FeatureProvider whose value is 1 everywhere and which counts what
    it was handed: how many candidates came from a layer channel."""
    from test_layers_hooks_features import spec

    seen = {}

    class Counting:
        specs = (spec("count", 1.0),)
        requires = frozenset()
        needs_core_vector = False
        offload = False

        def compute_batch(self, seeds, cands, pair=None):
            seen["layer_rows"] = sum(1 for c in cands if (c.via or "").startswith("ext:"))
            return [[[1.0] for _ in cands] for _ in seeds]

    return Counting(), seen


async def test_a_failing_channel_changes_nothing(pipeline_run, monkeypatch):
    plain = await pipeline_run(_NoCache())

    async def boom(ctx, seeds):
        raise RuntimeError("relation does not exist")

    await pipeline_harness.enable_layers(monkeypatch, layer(Channel("down", hook=boom)))
    same = await pipeline_run(_NoCache())
    assert [(r["tmdb_id"], r["score"]) for r in same] == [(r["tmdb_id"], r["score"])
                                                         for r in plain]
    assert metrics.snapshot()["layers"][LAYER]["channel:down"]["error"] == 1


async def test_the_channel_sees_the_seeds_as_entities(pipeline_run, monkeypatch):
    seen = []

    async def spy(ctx, seeds):
        seen.append(([entity.key for entity in seeds], [entity.info["genres"] for entity in seeds]))
        return [[] for _ in seeds]

    await pipeline_harness.enable_layers(monkeypatch, layer(Channel("c", hook=spy)))
    await pipeline_run(_NoCache())
    seed_keys, genres = seen[0]
    assert seed_keys == [(27205, "movie")] and genres  # the seeds, as the engine loaded them


async def test_the_zero_layer_changes_nothing(pipeline_run, monkeypatch):
    plain = await pipeline_run(_NoCache())
    await pipeline_harness.enable_layers(monkeypatch, NoopLayer())
    same = await pipeline_run(_NoCache())
    assert [(r["tmdb_id"], r["score"]) for r in same] == [(r["tmdb_id"], r["score"])
                                                         for r in plain]
