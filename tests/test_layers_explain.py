"""The why with layers (`cine_rec_engine/explain.py`, RFC §6): the
feature space behind the labels, the layers' share of a result list's
why, one pair as `cine-rec layers explain` shows it, and the command.

The result rows are the snapshot harness's: its catalog answers the
enrichment and the title lookups, and the core vector is the real one."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

import pipeline_harness
import snapshot_harness
from cine_rec_engine import cli, explain, metrics, service
from cine_rec_engine.layers import FeatureSpec, LayerBase, LayerError
from cine_rec_engine.layers import registry as reg
from layer_stubs import Enrich, Features, StubLayer
from test_similar_pipeline import _NoCache

SEED = (27205, "movie")
NOWHERE = (424242, "movie")


def a_layer(provider, name="alpha", enrichers=(), **more) -> StubLayer:
    return StubLayer(name, enrichers=tuple(enrichers), features=(provider,), **more)


#: A weight that puts the layer's feature first among the picks: the why
#: keeps the three features that add most, the core's and the layers'
#: together, and the core's own add more than half a point.
HEAVY = 50.0


def the_provider(weight=HEAVY, value=0.8, name="f", requires=("alpha.vec",)) -> Features:
    return Features(FeatureSpec(name, "a feature", weight), requires=requires, value=value)


def the_enricher(hook=None) -> Enrich:
    return Enrich("data", provides=("vec",), payload={"vec": [1.0]}, hook=hook)


def feeds(layer: StubLayer) -> StubLayer:
    """The layer with the Enricher its provider reads from, in place."""
    layer._parts["enrichers"] = (the_enricher(),)
    return layer


@pytest.fixture()
async def catalog(monkeypatch):
    """find_similar over the snapshot harness's catalog, the pool that
    answered it, and the rows it returned."""
    call = pipeline_harness.caller(monkeypatch)
    pool = snapshot_harness.FakePool(snapshot_harness.FakeCatalog())
    results = await call(_NoCache())
    metrics.reset()
    return SimpleNamespace(pool=pool, results=results, first=results[0],
                           cand=(results[0]["tmdb_id"], results[0]["media_type"]))


# --- the labels, with and without a space ------------------------------------------


def test_without_a_space_the_picks_are_what_they_always_were():
    names = list(service.FEATURE_NAMES)
    vec = [0.0] * len(names)
    vec[names.index("keyword_sim")] = 0.5
    vec[names.index("cosine_sim")] = 0.25
    vec[names.index("audience_compatibility")] = 5.0  # fires on everything: hidden
    weights = {"keyword_sim": 2.0, "cosine_sim": 1.0, "audience_compatibility": 9.0}

    assert explain.explain_features(vec, weights) == ["shared keywords", "plot similarity"]
    assert explain.explain_features(vec, weights, top=1) == ["shared keywords"]
    assert explain.explain_contributions(vec, weights) == {"keyword_sim": 1.0, "cosine_sim": 0.25}
    assert explain.weights_of() == dict(service.ACTIVE_WEIGHTS)


async def test_a_registry_space_follows_the_cores_features_with_the_layers():
    registry = await reg.build_registry(None, [feeds(a_layer(the_provider()))])
    space = registry.feature_space
    vec = [0.0] * len(space.core_names) + [0.8]
    weights = explain.weights_of(space)

    assert weights["alpha.f"] == HEAVY
    assert weights["cosine_sim"] == service.ACTIVE_WEIGHTS["cosine_sim"]
    assert explain.explain_features(vec, weights, space=space) == ["a feature"]
    assert explain.explain_features(vec, weights, space=space, with_weights=True) == [
        ("a feature", HEAVY * 0.8)]
    assert explain.explain_contributions(vec, weights, space=space) == {"alpha.f": HEAVY * 0.8}


async def test_the_labels_and_the_boring_list_come_from_the_space():
    chatty = StubLayer("beta", features=(
        Features(FeatureSpec("noise", "fires on everything", 3.0, boring=True), value=1.0),))
    space = (await reg.build_registry(None, [chatty])).feature_space
    vec = [0.0] * len(space.core_names) + [1.0]

    assert space.labels["cosine_sim"] == "plot similarity"
    assert explain.explain_features(vec, {"beta.noise": 3.0}, space=space) == []
    assert explain.explain_features(vec, {}, space=space) == []


# --- a result list's why -----------------------------------------------------------


async def test_without_layers_the_names_are_the_cores_alone(catalog):
    out = await explain.explain_results(catalog.pool, catalog.results, SEED)

    assert set(out["why_scores"]) == {str(r["tmdb_id"]) for r in catalog.results}
    core = set(service.FEATURE_NAMES)
    assert all(set(scores) <= core for scores in out["why_scores"].values())
    bare = await explain.explain_results(
        catalog.pool, catalog.results, SEED, layers=reg.LayerRegistry.EMPTY)
    assert bare == out


async def test_a_layer_feature_is_among_the_reasons_under_its_full_name(catalog):
    spy = the_provider()
    registry = await reg.build_registry(None, [feeds(a_layer(spy))])

    out = await explain.explain_results(catalog.pool, catalog.results, SEED, layers=registry)

    first = str(catalog.first["tmdb_id"])
    assert out["why_scores"][first]["alpha.f"] == HEAVY * 0.8
    assert out["why"][first][0] == "a feature"  # the largest single reason
    assert spy.calls == 1  # one call over the whole list, as in the pipeline
    assert set().union(*map(set, out["why_scores"].values())) - set(service.FEATURE_NAMES) == {
        "alpha.f"}


async def test_a_layer_at_zero_weight_is_not_run_for_a_result_list(catalog):
    """A zero is never among the picks, so there is nothing to compute."""
    spy = the_provider(weight=0.0, requires=())
    registry = await reg.build_registry(None, [a_layer(spy)])

    out = await explain.explain_results(catalog.pool, catalog.results, SEED, layers=registry)

    assert spy.calls == 0
    assert all("alpha.f" not in scores for scores in out["why_scores"].values())


async def test_a_layer_that_fails_leaves_the_cores_reasons_and_raises_nothing(catalog):
    async def refuse(ctx, keys):
        raise RuntimeError("relation does not exist")

    spy = the_provider()
    registry = await reg.build_registry(
        None, [a_layer(spy, enrichers=(the_enricher(refuse),))])
    plain = await explain.explain_results(catalog.pool, catalog.results, SEED)

    out = await explain.explain_results(catalog.pool, catalog.results, SEED, layers=registry)

    assert out == plain and spy.calls == 0  # no input, so the provider is not even asked
    # asked for the seeds and for the candidates: refused both times
    assert metrics.snapshot()["layers"]["alpha"]["enricher:data"]["error"] == 2


async def test_a_pair_the_genre_gate_refuses_gets_nothing_from_the_layers(catalog):
    registry = await reg.build_registry(None, [feeds(a_layer(the_provider()))])
    stranger = {"tmdb_id": NOWHERE[0], "media_type": "movie", "score": 1.0, "title": "Nowhere",
                "genres": ["Western"], "rating": 6.0}

    out = await explain.explain_results(catalog.pool, [stranger], SEED, layers=registry)

    assert out == {"why": {str(NOWHERE[0]): []}, "why_scores": {str(NOWHERE[0]): {}}}


async def test_a_layer_may_write_the_line_the_why_shows(catalog):
    asked = []

    def describe(seed, cand, feature):
        asked.append((seed, cand, feature))
        return f"  themes shared with {cand.key[0]}: revenge, heist  "

    registry = await reg.build_registry(
        None, [feeds(a_layer(the_provider(), describe=describe))])

    out = await explain.explain_results(catalog.pool, catalog.results[:1], SEED, layers=registry)

    first = str(catalog.first["tmdb_id"])
    assert f"themes shared with {first}: revenge, heist" in out["why"][first]  # trimmed
    assert out["why_scores"][first]["alpha.f"] == HEAVY * 0.8  # named by the feature
    (seed, cand, spec), = asked
    assert seed.key == SEED and cand.key == catalog.cand and spec.name == "f"
    assert metrics.snapshot()["layers"]["alpha"]["describe:f"]["ok"] == 1


@pytest.mark.parametrize("talks, outcome", [
    (lambda s, c, f: (_ for _ in ()).throw(RuntimeError("no terms")), "error"),
    (lambda s, c, f: 42, "shape"),
    (lambda s, c, f: "   ", None),
])
async def test_a_describe_that_fails_or_says_nothing_leaves_the_label(
        catalog, talks, outcome):
    def describe(seed, cand, feature):
        return talks(seed, cand, feature)

    registry = await reg.build_registry(None, [feeds(a_layer(the_provider(), describe=describe))])

    out = await explain.explain_results(catalog.pool, catalog.results[:1], SEED, layers=registry)

    assert "a feature" in out["why"][str(catalog.first["tmdb_id"])]
    counted = metrics.snapshot()["layers"]["alpha"].get("describe:f", {})
    assert (counted or {}).get(outcome or "ok", 0) >= 1


async def test_a_layer_that_wrote_no_describe_is_not_asked(catalog):
    class Plain(LayerBase):
        name = "plain"
        version = "1.0.0"

        def features(self):
            return (Features(FeatureSpec("f", "a feature", HEAVY), value=0.8),)

    registry = await reg.build_registry(None, [Plain()])

    out = await explain.explain_results(catalog.pool, catalog.results[:1], SEED, layers=registry)

    assert "a feature" in out["why"][str(catalog.first["tmdb_id"])]
    assert "describe:f" not in metrics.snapshot()["layers"]["plain"]


async def test_the_service_hands_its_registry_to_the_explainer(monkeypatch):
    registry = await reg.build_registry(None, [StubLayer("alpha")])
    svc = service.RecommendationService()
    svc.pool = object()
    svc.layers = registry
    seen = {}

    async def explain_results(pool, results, seed, layers=None):
        seen.update(pool=pool, results=results, seed=seed, layers=layers)
        return {"why": {}, "why_scores": {}}

    monkeypatch.setattr(explain, "explain_results", explain_results)

    assert await svc.explain_results([{"tmdb_id": 1}], SEED) == {"why": {}, "why_scores": {}}
    assert seen == {"pool": svc.pool, "results": [{"tmdb_id": 1}], "seed": SEED,
                    "layers": registry}


# --- one pair, as cine-rec layers explain shows it ---------------------------------


async def test_one_pair_shows_every_feature_and_what_it_adds(catalog):
    spy = the_provider(requires=())
    registry = await reg.build_registry(None, [a_layer(spy)])

    report = await explain.explain_pair(catalog.pool, SEED, catalog.cand, layers=registry)

    assert report["seed"]["id"] == SEED[0] and report["candidate"]["id"] == catalog.cand[0]
    assert report["layers"] == {"alpha": "1.0.0"} and spy.calls == 1
    assert report["genre_gate"] == "pass"
    core = [f for f in report["features"] if f["layer"] is None]
    (mine,) = [f for f in report["features"] if f["layer"] == "alpha"]
    assert len(core) == 28 and all("text" not in f for f in core)
    assert mine == {"name": "alpha.f", "layer": "alpha", "label": "a feature", "value": 0.8,
                    "weight": HEAVY, "contribution": HEAVY * 0.8, "text": None, "gated": False}
    assert report["score"] == {
        "core": round(sum(f["contribution"] for f in core), 6), "extension": HEAVY * 0.8}
    # the largest first; among equals, the core's then the layer's own order
    assert report["features"] == sorted(report["features"], key=lambda f: -f["contribution"])


async def test_a_layer_at_zero_weight_is_computed_for_a_pair(catalog):
    """Where a result list skips it, a pair is looked at: this is the
    layer being fitted."""
    spy = the_provider(weight=0.0, requires=())
    registry = await reg.build_registry(None, [a_layer(spy)])

    report = await explain.explain_pair(catalog.pool, SEED, catalog.cand, layers=registry)

    (mine,) = [f for f in report["features"] if f["name"] == "alpha.f"]
    assert spy.calls == 1
    assert (mine["value"], mine["weight"], mine["contribution"]) == (0.8, 0.0, 0.0)
    assert report["score"]["extension"] == 0.0


async def test_a_pair_the_genre_gate_refuses_is_shown_as_such(catalog, monkeypatch):
    registry = await reg.build_registry(None, [a_layer(the_provider(requires=()))])
    looked_up = explain.get_movie_info_batch

    async def western_only(pool, ids, media_type=None):
        rows = await looked_up(pool, ids, media_type)
        return {key: {**row, "genres": ["Western"]} for key, row in rows.items()} \
            if ids == [SEED[0]] else rows

    monkeypatch.setattr(explain, "get_movie_info_batch", western_only)

    report = await explain.explain_pair(catalog.pool, SEED, catalog.cand, layers=registry)

    (mine,) = [f for f in report["features"] if f["name"] == "alpha.f"]
    assert report["genre_gate"] == "fail"
    assert (mine["value"], mine["contribution"], mine["gated"]) == (0.8, 0.0, True)
    assert report["score"]["extension"] == 0.0
    assert "(computed, and the genre gate refused the pair: adds 0)" in explain.format_pair(report)


async def test_a_title_the_catalog_lacks_is_no_pair(catalog):
    assert await explain.explain_pair(catalog.pool, SEED, NOWHERE) is None
    assert await explain.explain_pair(catalog.pool, NOWHERE, SEED) is None


async def test_without_layers_a_pair_is_the_core_alone(catalog):
    report = await explain.explain_pair(catalog.pool, SEED, catalog.cand)

    assert report["layers"] == {} and report["genre_gate"] is None
    assert sorted(f["name"] for f in report["features"]) == sorted(service.FEATURE_NAMES)
    assert report["score"]["extension"] == 0.0


# --- the table ----------------------------------------------------------------------

REPORT = {
    "seed": {"id": 27205, "media_type": "movie", "title": "Inception"},
    "candidate": {"id": 155, "media_type": "movie", "title": "The Dark Knight"},
    "genre_gate": "pass",
    "score": {"core": 61.2, "extension": 0.4},
    "features": [
        {"name": "cosine_sim", "layer": None, "label": "plot similarity", "value": 0.5,
         "weight": 2.0, "contribution": 1.0},
        {"name": "person_dna.director_style", "layer": "person_dna",
         "label": "similar directing style", "value": 0.8, "weight": 0.5, "contribution": 0.4,
         "text": "same directing themes: revenge, heist", "gated": False},
        {"name": "person_dna.lead_actor", "layer": "person_dna", "label": "lead actor",
         "value": 0.0, "weight": 0.5, "contribution": 0.0, "text": None, "gated": True},
        {"name": "writer_match", "layer": None, "label": "same writer", "value": 0.0,
         "weight": 1.0, "contribution": 0.0},
    ],
    "layers": {"person_dna": "0.1.0"},
}


def test_the_table_shows_what_adds_something_and_what_the_layer_said():
    lines = explain.format_pair(REPORT).splitlines()

    assert lines[:5] == [
        "seed        27205 (movie): Inception",
        "candidate   155 (movie): The Dark Knight",
        "genre gate  pass",
        "score       core 61.200000 + extension 0.400000",
        "layers      person_dna 0.1.0",
    ]
    assert lines[6].startswith("feature") and "adds" in lines[6]
    assert lines[7].startswith("cosine_sim ") and lines[7].endswith("0.5000   2.0000    1.0000")
    assert lines[8].startswith("person_dna.director_style ")
    assert lines[9] == "  same directing themes: revenge, heist"
    assert lines[10].startswith("person_dna.lead_actor ")
    assert lines[11] == "  (computed, and the genre gate refused the pair: adds 0)"
    assert len(lines) == 12  # the core's writer_match adds nothing: left out
    assert any(line.startswith("writer_match ") for line in
               explain.format_pair(REPORT, everything=True).splitlines())


# --- the command --------------------------------------------------------------------


class Pool:
    def __init__(self) -> None:
        self.closed = 0

    async def close(self) -> None:
        self.closed += 1


async def run_cli(*argv: str) -> int:
    return await asyncio.to_thread(cli.main, list(argv))


async def _answer(report):
    return report


@pytest.fixture()
async def command(monkeypatch):
    """`cine-rec layers explain` over a pool that is never opened, the
    layers a registry double, and `explain_pair` the test's to replace."""
    from cine_rec_engine.layers import registry

    pool = Pool()
    loaded = SimpleNamespace(layers=(), problems=(
        SimpleNamespace(name="broken", source="broken", message="its table is missing"),))

    async def a_pool(args):
        return pool

    async def build_registry(a_pool_, *args, **kwargs):
        return loaded

    monkeypatch.setattr(cli, "_pool", a_pool)
    monkeypatch.setattr(registry, "build_registry", build_registry)
    return SimpleNamespace(pool=pool, loaded=loaded)


async def test_the_command_prints_one_pair_and_hands_it_over_as_json(command, monkeypatch,
                                                                     capsys):
    asked = {}

    async def pair(pool, seed, cand, layers=None):
        asked.update(pool=pool, seed=seed, cand=cand, layers=layers)
        return REPORT

    monkeypatch.setattr(explain, "explain_pair", pair)

    assert await run_cli("layers", "explain", "27205", "155:tv") == 0

    out, err = capsys.readouterr()
    assert out.startswith("seed        27205 (movie): Inception\n")
    assert err.startswith("skipped broken: its table is missing")  # a layer that did not load
    assert asked == {"pool": command.pool, "seed": SEED, "cand": (155, "tv"),
                     "layers": command.loaded}
    assert command.pool.closed == 1

    assert await run_cli("layers", "explain", "27205", "155", "--json") == 0
    assert json.loads(capsys.readouterr().out) == REPORT


async def test_the_command_passes_all_on_to_the_table(command, monkeypatch, capsys):
    seen = {}
    monkeypatch.setattr(explain, "explain_pair", lambda *a, **k: _answer(REPORT))
    monkeypatch.setattr(explain, "format_pair", lambda report, everything=False: seen.update(
        everything=everything) or "the table")

    assert await run_cli("layers", "explain", "27205", "155", "--all") == 0

    assert seen == {"everything": True} and capsys.readouterr().out == "the table\n"


async def test_the_command_says_when_a_title_is_not_there(command, monkeypatch, capsys):
    monkeypatch.setattr(explain, "explain_pair", lambda *a, **k: _answer(None))

    assert await run_cli("layers", "explain", "27205", "424242:tv") == 1

    assert capsys.readouterr().err.splitlines()[-1] == (
        "error: not in the catalog: seed 27205 or candidate 424242:tv")
    assert command.pool.closed == 1


async def test_a_lookup_that_raises_is_said(command, monkeypatch, capsys):
    async def pair(pool, seed, cand, layers=None):
        raise RuntimeError("relation does not exist")

    monkeypatch.setattr(explain, "explain_pair", pair)

    assert await run_cli("layers", "explain", "27205", "155") == 1
    assert capsys.readouterr().err.splitlines()[-1] == "error: relation does not exist"


async def test_a_layer_that_cannot_load_stops_the_command(command, monkeypatch, capsys):
    from cine_rec_engine.layers import registry

    async def refusing(*args, **kwargs):
        raise LayerError("layers config: cannot be read")

    monkeypatch.setattr(registry, "build_registry", refusing)

    assert await run_cli("layers", "explain", "27205", "155") == 2
    assert capsys.readouterr().err == "error: layers config: cannot be read\n"
    assert command.pool.closed == 1


@pytest.mark.parametrize("arg", ["abc", "155:series", "-3", "tv:155", ""])
async def test_a_malformed_title_is_a_usage_error(command, capsys, arg):
    assert await run_cli("layers", "explain", arg, "155") == 2
    assert capsys.readouterr().err.startswith("error: ")
    assert command.pool.closed == 0  # refused before anything was opened


def test_a_title_is_an_id_and_its_media_type():
    assert cli._title("155") == (155, "movie")
    assert cli._title("1399:tv") == (1399, "tv")
