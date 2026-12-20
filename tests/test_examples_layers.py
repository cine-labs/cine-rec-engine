"""`examples/layers/same_language`, the layer the repository ships as its
example: the smallest one that changes a score. It keeps the engine's
contract — the kit runs on it here, as its own `pytest` would — its
package says what it is, and its README names the feature as the engine
does. On the demo catalog, through the commands and a server, it is in
the integration suite."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from cine_rec_engine.layers import Entity
from cine_rec_engine.layers import registry as reg
from cine_rec_engine.layers.config import LayerSettings
from cine_rec_engine.layers.testing import LayerContract, check_providers, key_of, synthetic

EXAMPLE = Path(__file__).resolve().parent.parent / "examples" / "layers" / "same_language"
#: A layer's feature is named under its layer: in a weights file, in the why.
FEATURE = "same_language.same_language"


def _load(path: Path):
    """Import one of the example's modules by its file — as the engine does
    for a layer in CINE_REC_LAYER_PATHS. Nothing of it is installed."""
    spec = importlib.util.spec_from_file_location("the_example_layer", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


LAYER = _load(EXAMPLE / "same_language" / "layer.py").LAYER


def bound_of(layer):
    return reg._bind(layer, "example", LayerSettings())


def entities(rows):
    return [Entity(key=key_of(row), info=row, ext={}) for row in rows]


class TestTheExampleKeepsTheContract(LayerContract):
    """The contract kit, on the example as it sits in the repository."""

    layer = LAYER

    def test_it_is_the_smallest_layer_that_changes_a_score(self, bound):
        assert (bound.name, bound.version) == ("same_language", "0.1.0")
        # nothing but the feature: no data to fetch, no table, nothing to build
        assert [part for part in ("enrichers", "channels", "rerankers", "spaces",
                                  "migrations", "jobs") if getattr(bound, part)] == []
        (provider,) = bound.features
        assert [(spec.name, spec.label, spec.default_weight) for spec in provider.specs] == [
            ("same_language", "made in the same language", 0.0)]


def test_the_feature_is_one_when_both_titles_share_a_language():
    seeds, cands = synthetic(3, 4)
    for row in seeds[:2] + [cands[0], cands[3]]:
        row["original_language"] = "en"
    seeds[2]["original_language"] = cands[1]["original_language"] = "he"
    del cands[2]["original_language"]           # a title the language is not known of

    vectors = check_providers(bound_of(LAYER()), entities(seeds), entities(cands))

    assert vectors == {"same_language": [
        [[1.0], [0.0], [0.0], [1.0]],            # an English seed
        [[1.0], [0.0], [0.0], [1.0]],
        [[0.0], [1.0], [0.0], [0.0]],            # a Hebrew one
    ]}


def test_its_package_declares_what_the_engine_finds_it_by():
    text = (EXAMPLE / "pyproject.toml").read_text()

    assert '[project.entry-points."cine_rec_engine.layers"]\n' \
        'same_language = "same_language.layer:LAYER"' in text
    assert '[tool.setuptools.packages.find]\ninclude = ["same_language*"]' in text


def test_its_own_tests_are_the_contract_kit():
    text = (EXAMPLE / "tests" / "test_contract.py").read_text()

    assert "from cine_rec_engine.layers.testing import LayerContract" in text
    assert "from same_language.layer import LAYER" in text and "layer = LAYER" in text


def test_the_readme_names_the_feature_as_the_engine_does():
    text = (EXAMPLE / "README.md").read_text()

    assert FEATURE in text
    assert '"weights": {"same_language": 1.5}' in text     # by its short name, under its layer
    assert "cine-rec layers explain" in text and "CINE_REC_LAYERS=same_language" in text
