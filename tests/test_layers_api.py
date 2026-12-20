"""The layer API types (cine_rec_engine/layers/api.py)."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from cine_rec_engine.layers import api
from cine_rec_engine.layers.api import (
    API_VERSION,
    EmbeddingSpace,
    Entity,
    FeatureSpec,
    Job,
    Layer,
    LayerBase,
    LayerContext,
    Migration,
    Recalled,
)
from layer_stubs import KINDS, NoopLayer, StubLayer


async def test_layer_base_has_every_hook_empty():
    base = LayerBase()
    for kind in KINDS:
        assert getattr(base, kind)() == ()
    assert base.name == ""
    assert base.version == "0.0.0"
    assert base.api_version == API_VERSION == 1
    assert base.reads_user_data is False
    assert await base.setup(None, {"any": "config"}) is None
    assert await base.cache_token(None) == ""


def test_the_types_are_frozen():
    cases = [
        (Entity((1, "movie")), "key", (2, "movie")),
        (FeatureSpec("f", "label", 1.0), "default_weight", 2.0),
        (Recalled((1, "movie"), 0.5), "score", 0.9),
        (EmbeddingSpace("crew", "embedding_crew"), "dim", 3),
        (Migration("0001_init", "SELECT 1"), "sql", "SELECT 2"),
        (Job("build", lambda pool, since, config: None), "name", "other"),
        (LayerContext(None, None, {}, None, 0.0, str, None), "deadline", 1.0),
    ]
    for obj, attr, value in cases:
        with pytest.raises(FrozenInstanceError):
            setattr(obj, attr, value)


def test_the_defaults_are_the_ones_in_the_rfc():
    assert Entity((7, "tv")) == Entity((7, "tv"), info={}, ext={}, via=None)
    assert Recalled((7, "tv")).score is None
    spec = FeatureSpec("f", "label", 0.5)
    assert (spec.boring, spec.lo, spec.hi) == (False, -1.0, 1.0)
    space = EmbeddingSpace("crew", "embedding_crew")
    assert (space.table, space.key_columns, space.cosine_weight, space.dim) == (
        "tmdb_media", ("id", "media_type"), 10.0, None)
    assert Job("build", lambda pool, since, config: None).depends_on == ()


def test_a_layer_does_not_have_to_inherit_anything():
    layer = StubLayer("mood")
    assert not isinstance(layer, LayerBase)
    assert isinstance(layer, Layer)
    assert isinstance(NoopLayer(), Layer)
    assert not isinstance(object(), Layer)


async def test_a_job_is_called_with_pool_since_config():
    seen = []

    async def run(pool, since=None, config=None):
        seen.append((pool, since, config))
        return {"rows": 3}

    await Job("build", run).run("pool", "yesterday", {"k": 1})
    assert seen == [("pool", "yesterday", {"k": 1})]


@pytest.mark.parametrize("name", ["person_dna", "a", "same_language"])
def test_layer_names_are_lower_case_letters_and_underscores(name):
    assert api.LAYER_NAME.fullmatch(name)


@pytest.mark.parametrize("name", [
    "person-dna", "PersonDna", "person_dna2", "2fast", "", "a.b", "a_b\n", "a b",
])
def test_a_layer_name_admits_no_digits_or_marks(name):
    assert not api.LAYER_NAME.fullmatch(name)


@pytest.mark.parametrize("name", ["kindred_directors", "axe9", "lead_actor_decay", "x_1"])
def test_component_names_may_have_digits(name):
    assert api.COMPONENT_NAME.fullmatch(name)


@pytest.mark.parametrize("name", ["a.b", "A", "", "director vec"])
def test_component_names_are_one_identifier(name):
    assert not api.COMPONENT_NAME.fullmatch(name)
