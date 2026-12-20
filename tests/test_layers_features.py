"""The feature space and the scoring join (cine_rec_engine/layers/features.py,
the extension part of similar/score.py).

The core's own scorer is replaced by a constant, as in test_similar_score:
what is checked here is the arithmetic around it — core + Σ w_ext·f_ext —
and everything that must NOT change when there is no layer."""

from __future__ import annotations

import json

import pytest
from loguru import logger

from cine_rec_engine import explain, service
from cine_rec_engine.layers import FeatureSpace, FeatureSpec, LayerRegistry
from cine_rec_engine.layers import registry as reg
from cine_rec_engine.layers.features import learned_extension
from cine_rec_engine.similar import score as stage
from cine_rec_engine.similar.resolve import resolve_request
from cine_rec_engine.similar.state import SimilarState
from layer_stubs import Features, StubLayer

ENVS = (reg.ENV_LAYERS, reg.ENV_STRICT, reg.ENV_PATHS, "CINE_REC_LAYERS_CONFIG",
        "CINE_REC_SCORER", "REC_SCORER", "CINE_REC_WEIGHTS")


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    for var in ENVS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(reg, "_entry_points", lambda: [])
    yield


@pytest.fixture
def logs():
    messages = []
    handler = logger.add(messages.append, level="WARNING", format="{message}")
    yield messages
    logger.remove(handler)


def spec(name, weight=0.0, **kw):
    return FeatureSpec(name, f"label of {name}", weight, **kw)


async def space_of(*layers, config=None, weights=None, monkeypatch=None, tmp_path=None):
    if config is not None:
        path = tmp_path / "layers.json"
        path.write_text(json.dumps(config))
        monkeypatch.setenv("CINE_REC_LAYERS_CONFIG", str(path))
    if weights is not None:
        path = tmp_path / "fitted.json"
        path.write_text(weights if isinstance(weights, str) else json.dumps(weights))
        monkeypatch.setenv("CINE_REC_SCORER", "learned")
        monkeypatch.setenv("CINE_REC_WEIGHTS", str(path))
    return (await reg.build_registry(None, list(layers))).feature_space


ALPHA = StubLayer("alpha", features=(
    Features(spec("a1", 1.0), spec("a2", 2.0, boring=True)),
    Features(spec("a3", 0.5)),
))
BETA = StubLayer("beta", features=(Features(spec("b1", 0.0)),))


# --- the space -------------------------------------------------------------


def test_the_core_space_is_the_core_alone():
    space = FeatureSpace.core()
    assert space.core_names == tuple(service.FEATURE_NAMES) and len(space.core_names) == 28
    assert space.core_weights == tuple(service.HEURISTIC_ACTIVE_LIST)
    assert (space.ext_names, space.ext_weights, space.providers) == ((), (), ())
    assert space.empty and space.names == tuple(service.FEATURE_NAMES)
    assert space.labels == explain.FEATURE_LABELS
    assert space.boring == explain._BORING_FEATURES


def test_the_core_space_is_one_object_while_the_active_weights_are_the_same(monkeypatch):
    assert FeatureSpace.core() is FeatureSpace.core()
    monkeypatch.setattr(service, "HEURISTIC_ACTIVE_LIST", [0.5] * 28)
    other = FeatureSpace.core()
    assert other.core_weights == (0.5,) * 28
    assert other is FeatureSpace.core()  # and again one object, for that list


def test_the_empty_registry_has_the_core_space():
    assert LayerRegistry.EMPTY.feature_space.empty
    assert LayerRegistry.EMPTY.feature_space.ext_weights == ()


async def test_names_follow_the_layer_order_then_the_spec_order():
    space = await space_of(ALPHA, BETA)
    assert space.ext_names == ("alpha.a1", "alpha.a2", "alpha.a3", "beta.b1")
    assert space.ext_weights == (1.0, 2.0, 0.5, 0.0)
    assert space.core_names == tuple(service.FEATURE_NAMES)
    assert not space.empty
    assert space.names == tuple(service.FEATURE_NAMES) + space.ext_names


async def test_providers_know_their_slice_of_the_vector():
    space = await space_of(ALPHA, BETA)
    assert [(p.bound.name, p.offset, p.width) for p in space.providers] == [
        ("alpha", 0, 2), ("alpha", 2, 1), ("beta", 3, 1)]
    assert space.providers[1].provider is ALPHA.features()[1]


async def test_labels_and_boring_come_from_the_specs_next_to_the_cores():
    space = await space_of(ALPHA)
    assert space.labels["alpha.a1"] == "label of a1"
    assert space.labels["cosine_sim"] == explain.FEATURE_LABELS["cosine_sim"]
    assert space.boring == explain._BORING_FEATURES | {"alpha.a2"}


async def test_index_finds_core_and_layer_features_and_nothing_else():
    space = await space_of(ALPHA, BETA)
    assert space.index("cosine_sim") == 0
    assert space.index("heuristic_score") == 27
    assert space.index("alpha.a1") == 28
    assert space.index("beta.b1") == 31
    for name in ("a1", "alpha.nope", "gamma.g1", ""):
        with pytest.raises(KeyError):
            space.index(name)


# --- weight precedence -------------------------------------------------------


async def test_the_config_file_beats_the_default(tmp_path, monkeypatch):
    space = await space_of(ALPHA, config={"alpha": {"weights": {"a1": 5.0, "alpha.a3": 7.0}}},
                           monkeypatch=monkeypatch, tmp_path=tmp_path)
    assert space.ext_weights == (5.0, 2.0, 7.0)


async def test_the_weights_file_beats_the_config_and_the_default(tmp_path, monkeypatch):
    space = await space_of(
        ALPHA, config={"alpha": {"weights": {"a1": 5.0, "a3": 7.0}}},
        weights={"weights": {"cosine_sim": 99.0, "alpha.a1": 9.0}},
        monkeypatch=monkeypatch, tmp_path=tmp_path)
    assert space.ext_weights == (9.0, 2.0, 7.0)  # a1: file; a2: default; a3: config


async def test_nothing_is_read_unless_the_scorer_is_learned(tmp_path, monkeypatch, logs):
    monkeypatch.setenv("CINE_REC_WEIGHTS", str(tmp_path / "no_such_file.json"))
    space = await space_of(ALPHA)
    assert space.ext_weights == (1.0, 2.0, 0.5)
    assert learned_extension(["alpha.a1"]) == ({}, {})
    monkeypatch.setenv("REC_SCORER", "learned")  # the legacy spelling counts too
    assert learned_extension(["alpha.a1"]) == ({}, {})


async def test_names_no_enabled_layer_provides_are_dropped_with_a_warning(
        tmp_path, monkeypatch, logs):
    space = await space_of(
        ALPHA, config={"alpha": {"weights": {"nope": 4.0}}},
        weights={"weights": {"alpha.a1": 3.0, "gamma.g1": 1.0, "later.a1": 2.0}},
        monkeypatch=monkeypatch, tmp_path=tmp_path)
    assert space.ext_weights == (3.0, 2.0, 0.5)
    text = "\n".join(m.strip() for m in logs)
    assert "the weights file sets gamma.g1, later.a1: no enabled layer provides them" in text
    assert "layers config: alpha.weights names alpha.nope, which the layer does not provide" in text


async def test_a_version_that_does_not_match_warns_and_the_weights_still_apply(
        tmp_path, monkeypatch, logs):
    space = await space_of(ALPHA, BETA, weights={
        "weights": {"alpha.a1": 3.0}, "layers": {"alpha": "0.9.0", "beta": "1.0.0"}},
        monkeypatch=monkeypatch, tmp_path=tmp_path)
    assert space.ext_weights[0] == 3.0
    text = "\n".join(m.strip() for m in logs)
    assert ("the weights file was fitted against alpha 0.9.0; 1.0.0 is running"
            " — the weights are applied anyway") in text
    assert "beta" not in text  # the same version: nothing to say


async def test_a_file_without_a_layers_field_says_nothing(tmp_path, monkeypatch, logs):
    await space_of(ALPHA, weights={"weights": {"alpha.a1": 3.0}},
                   monkeypatch=monkeypatch, tmp_path=tmp_path)
    assert logs == []


async def test_a_broken_weights_file_leaves_the_config_and_the_defaults(
        tmp_path, monkeypatch, logs):
    space = await space_of(ALPHA, config={"alpha": {"weights": {"a1": 5.0}}},
                           weights="{not json", monkeypatch=monkeypatch, tmp_path=tmp_path)
    assert space.ext_weights == (5.0, 2.0, 0.5)
    assert any("learned weights unavailable for the layers" in m for m in logs)


async def test_a_weight_that_is_not_a_finite_number_is_ignored(tmp_path, monkeypatch, logs):
    space = await space_of(ALPHA, weights={"weights": {"alpha.a1": "high", "alpha.a2": None}},
                           monkeypatch=monkeypatch, tmp_path=tmp_path)
    assert space.ext_weights == (1.0, 2.0, 0.5)
    assert sum("is not a finite number" in m for m in logs) == 2


async def test_the_registry_builds_its_space_at_startup():
    registry = await reg.build_registry(None, [ALPHA])
    assert registry.feature_space is registry.feature_space
    assert registry.feature_space.ext_names == ("alpha.a1", "alpha.a2", "alpha.a3")


# --- the scoring join --------------------------------------------------------


def _cand(i, **extra) -> dict:
    return {"id": i, "media_type": "movie", "title": f"Title {i}", "title_en": f"Title {i}",
            "genres": ["Crime"], "vote_average": 7.5, "poster_path": None,
            "collection_id": None, "release_year": 2001, **extra}


def _scorer(monkeypatch, core):
    def profile(entity, data, genres_override=None):
        return entity

    def score(sp, cp, cand, cand_data, cand_genres_set, overview_sim, w_list):
        return core(seed_id=sp["id"], cand=cand)

    monkeypatch.setattr(service, "_entity_profile", profile)
    monkeypatch.setattr(service, "_score_pair_fast", score)


def _state(registry, candidates, seeds=(155,), matrix=None, **kwargs) -> SimilarState:
    return SimilarState(
        req=resolve_request(list(seeds), **kwargs),
        seed_infos=[{"id": i, "media_type": "movie", "genres": ["Crime"]} for i in seeds],
        candidates=list(candidates),
        enriched={},
        layers=registry,
        ext_matrix=matrix,
    )


async def ext_registry(*weights):
    specs = tuple(spec(f"f{i}", w) for i, w in enumerate(weights))
    return await reg.build_registry(None, [StubLayer("ext", features=(Features(*specs),))])


async def test_the_extension_is_added_to_the_core_score_pair_by_pair(monkeypatch):
    _scorer(monkeypatch, lambda seed_id, cand: 1.0)
    registry = await ext_registry(2.0, -1.0)  # weights of f0 and f1
    #            candidate 0          candidate 1
    matrix = [[[0.5, 0.0], [0.0, 1.0]],     # seed 155
              [[0.0, 0.0], [0.25, 0.5]]]    # seed 27205
    st = _state(registry, [_cand(1), _cand(2)], seeds=(155, 27205), matrix=matrix)

    stage.score_candidates(st)

    # cand 1: seed 155 gives 1 + 2·0.5 = 2; seed 27205 gives 1 → average 1.5
    # cand 2: seed 155 gives 1 − 1 = 0 (not kept for that seed); seed 27205 gives
    #         1 + 0.5 − 0.5 = 1 → the average still divides by both seeds: 0.5
    assert [(r["tmdb_id"], r["score"]) for r in st.results] == [(1, 1.5), (2, 0.5)]
    assert st.raw_per_seed == {1: {155: 2.0, 27205: 1.0}, 2: {27205: 1.0}}


async def test_seed_weights_apply_to_the_whole_score(monkeypatch):
    _scorer(monkeypatch, lambda seed_id, cand: 0.0)
    registry = await ext_registry(1.0)
    st = _state(registry, [_cand(1)], seeds=(155, 27205), matrix=[[[2.0]], [[6.0]]],
                seed_weights={155: 1.0, 27205: 3.0})

    stage.score_candidates(st)

    # the influence weights are inverted: (2/1 + 6/3) / (1/1 + 1/3)
    assert st.results[0]["score"] == pytest.approx(3.0)


async def test_a_pair_the_genre_gate_rejects_gets_no_extension(monkeypatch):
    _scorer(monkeypatch, lambda seed_id, cand: 1.0)  # a core score even through the gate
    registry = await ext_registry(5.0)
    matrix = [[[1.0], [1.0]]]
    cands = [_cand(1, genres=["Comedy"]),                  # shares no genre with the seed
             _cand(2, genres=["Comedy"], via="tmdb")]      # the same, but exempt
    st = _state(registry, cands, matrix=matrix)

    stage.score_candidates(st)

    assert [(r["tmdb_id"], r["score"]) for r in st.results] == [(1, 1.0), (2, 6.0)]


async def test_above_zero_is_judged_on_the_whole_score(monkeypatch):
    _scorer(monkeypatch, lambda seed_id, cand: 0.0 if cand["id"] == 1 else 1.0)
    registry = await ext_registry(1.0, -4.0)
    # cand 1: core 0 + 0.3 (exempt, so the gate lets the extension through)
    # cand 2: core 1 − 2 = −1 → not kept
    matrix = [[[0.3, 0.0], [0.0, 0.5]]]  # one seed, two candidates, two features
    st = _state(registry, [_cand(1, via="knn"), _cand(2, via="knn")], matrix=matrix)

    stage.score_candidates(st)

    assert [(r["tmdb_id"], r["score"]) for r in st.results] == [(1, pytest.approx(0.3))]


async def test_zero_weights_leave_the_core_score_bit_for_bit(monkeypatch):
    _scorer(monkeypatch, lambda seed_id, cand: 0.1 + 0.2 if cand["id"] == 1 else 2.0 / 3)
    cands = [_cand(1), _cand(2), _cand(3, via="tmdb")]
    plain = _state(LayerRegistry.EMPTY, cands, seeds=(155, 27205))
    stage.score_candidates(plain)

    zeroed = _state(await ext_registry(0.0, 0.0), cands, seeds=(155, 27205),
                    matrix=[[[7.5, -0.25]] * 3, [[-1.0, 0.0]] * 3])
    stage.score_candidates(zeroed)
    assert [r["score"] for r in zeroed.results] == [r["score"] for r in plain.results]
    assert zeroed.raw_per_seed == plain.raw_per_seed


async def test_without_a_matrix_nothing_is_added(monkeypatch):
    _scorer(monkeypatch, lambda seed_id, cand: 0.1 + 0.2 if cand["id"] == 1 else 2.0 / 3)
    cands = [_cand(1), _cand(2)]
    plain = _state(LayerRegistry.EMPTY, cands, seeds=(155, 27205))
    stage.score_candidates(plain)
    # a registry WITH layer features, but nothing computed for this pool
    loaded = _state(await ext_registry(9.0, -9.0), cands, seeds=(155, 27205))
    stage.score_candidates(loaded)
    assert [r["score"] for r in loaded.results] == [r["score"] for r in plain.results]
