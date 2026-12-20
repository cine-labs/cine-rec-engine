"""The registry on the service (RecommendationService.layers, initialize)."""

from __future__ import annotations

import pytest

from cine_rec_engine import RecommendationService
from cine_rec_engine import layers
from cine_rec_engine.layers import LayerError, LayerRegistry
from cine_rec_engine.layers import registry as reg
from layer_stubs import StubLayer

ENVS = (reg.ENV_LAYERS, reg.ENV_STRICT, reg.ENV_PATHS, "CINE_REC_LAYERS_CONFIG")


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    for var in ENVS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(reg, "_entry_points", lambda: [])
    layers.reset_registered()
    yield
    layers.reset_registered()


async def test_without_layers_the_registry_stays_the_shared_empty_one():
    svc = RecommendationService()
    assert svc.layers is LayerRegistry.EMPTY
    await svc.initialize(object())
    assert svc.layers is LayerRegistry.EMPTY


async def test_initialize_builds_the_registry_and_runs_setup_once():
    mood = StubLayer("mood")
    pool = object()
    svc = RecommendationService(layers=[mood])
    assert svc.layers.empty and mood.setup_calls == []  # nothing before initialize
    await svc.initialize(pool)
    await svc.initialize(pool)  # the second call is a no-op
    assert svc.layers.names == ("mood",)
    assert mood.setup_calls == [(pool, {})]


async def test_a_failing_layer_leaves_the_service_uninitialized(monkeypatch):
    monkeypatch.setenv(reg.ENV_LAYERS, "nope")
    pool = object()
    svc = RecommendationService(layers=[StubLayer("mood")])
    with pytest.raises(LayerError, match="'nope'"):
        await svc.initialize(pool)
    assert svc.pool is None
    assert svc.layers is LayerRegistry.EMPTY
    monkeypatch.delenv(reg.ENV_LAYERS)
    await svc.initialize(pool)  # fixed configuration: the same instance starts
    assert svc.pool is pool
    assert svc.layers.names == ("mood",)


async def test_a_subclass_can_set_its_layers_at_class_level():
    class WithLayer(RecommendationService):
        DEFAULT_LAYERS = (StubLayer("mood"),)

    class Plain(RecommendationService):
        pass

    assert Plain.DEFAULT_LAYERS is None
    assert WithLayer().layers.empty
    svc = WithLayer()
    await svc.initialize(object())
    assert svc.layers.names == ("mood",)
    assert Plain().layers is LayerRegistry.EMPTY


async def test_layers_given_to_the_constructor_replace_the_class_default():
    class WithLayer(RecommendationService):
        DEFAULT_LAYERS = (StubLayer("mood"),)

    svc = WithLayer(layers=[StubLayer("lang")])
    await svc.initialize(object())
    assert svc.layers.names == ("lang",)


async def test_a_registered_layer_joins_every_service_built_afterwards():
    mood = StubLayer("mood")
    layers.register(mood)
    first, second = RecommendationService(), RecommendationService()
    await first.initialize(object())
    await second.initialize(object())
    assert first.layers.names == second.layers.names == ("mood",)
    assert len(mood.setup_calls) == 2  # once per service
