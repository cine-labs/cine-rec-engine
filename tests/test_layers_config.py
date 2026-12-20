"""The layer config file (cine_rec_engine/layers/config.py)."""

from __future__ import annotations

import json

import pytest

from cine_rec_engine.layers import LayerError
from cine_rec_engine.layers.config import (
    ENV_CONFIG,
    RESERVED_KEYS,
    LayerSettings,
    from_env,
    load_settings,
    parse_section,
)

FULL = {
    "person_dna": {
        "timeout_ms": 40,
        "weights": {"director_style": 2.5, "person_dna.cast_persona": 1.0},
        "config": {"min_credits": 3},
        "db_role": "cine_rec_layer_person_dna",
    },
    "same_language": {},  # a section may be empty
}


def _write(tmp_path, data) -> str:
    path = tmp_path / "layers.json"
    path.write_text(data if isinstance(data, str) else json.dumps(data))
    return str(path)


def test_no_path_means_no_settings():
    assert load_settings(None) == {}
    assert load_settings("") == {}


def test_a_full_section_parses():
    settings = parse_section("person_dna", FULL["person_dna"])
    assert settings.timeout_ms == 40.0
    # A local name and a full name come out the same way: by full name.
    assert settings.weights == {
        "person_dna.director_style": 2.5,
        "person_dna.cast_persona": 1.0,
    }
    assert settings.config == {"min_credits": 3}
    assert settings.db_role == "cine_rec_layer_person_dna"


def test_an_empty_section_is_all_defaults():
    assert parse_section("same_language", {}) == LayerSettings()


def test_the_file_is_keyed_by_layer_name(tmp_path):
    got = load_settings(_write(tmp_path, FULL))
    assert set(got) == {"person_dna", "same_language"}
    assert got["same_language"] == LayerSettings()


def test_unknown_keys_are_refused_and_the_valid_ones_listed():
    with pytest.raises(LayerError) as e:
        parse_section("person_dna", {"timeout_ms": 40, "budget": 5})
    assert "budget" in str(e.value)
    for key in RESERVED_KEYS:
        assert key in str(e.value)


def test_weights_must_be_this_layers_features():
    with pytest.raises(LayerError, match="other_layer.style"):
        parse_section("person_dna", {"weights": {"other_layer.style": 1.0}})
    with pytest.raises(LayerError, match="Not-A-Name"):
        parse_section("person_dna", {"weights": {"Not-A-Name": 1.0}})
    with pytest.raises(LayerError, match=r"weights\['style'\]"):
        parse_section("person_dna", {"weights": {"style": float("nan")}})


@pytest.mark.parametrize("value", [0, -5, "40", True, float("nan")])
def test_timeout_must_be_a_positive_finite_number(value):
    with pytest.raises(LayerError, match="timeout_ms"):
        parse_section("person_dna", {"timeout_ms": value})


@pytest.mark.parametrize("value", ["2", None, True, float("inf")])
def test_weight_values_must_be_finite_numbers(value):
    with pytest.raises(LayerError, match=r"weights\['style'\]"):
        parse_section("person_dna", {"weights": {"style": value}})


def test_config_must_be_an_object():
    with pytest.raises(LayerError, match="config"):
        parse_section("person_dna", {"config": [1, 2]})


def test_db_role_must_be_a_lower_case_role_name():
    assert parse_section("person_dna", {"db_role": "reader_1"}).db_role == "reader_1"
    with pytest.raises(LayerError, match="db_role"):
        parse_section("person_dna", {"db_role": "Role; DROP TABLE x"})


@pytest.mark.parametrize("data,fragment", [
    ("{not json", "layers.json"),   # invalid JSON: the file is named
    ("[1, 2]", "JSON object"),       # not an object
    ('{"bad-name": {}}', "bad-name"),  # a section key that is not a layer name
    ('{"person_dna": 5}', "person_dna"),  # a section that is not an object
])
def test_a_broken_file_is_an_error_that_says_what_is_wrong(tmp_path, data, fragment):
    with pytest.raises(LayerError) as e:
        load_settings(_write(tmp_path, data))
    assert fragment in str(e.value)


def test_a_missing_file_is_an_error(tmp_path):
    with pytest.raises(LayerError, match="no_such.json"):
        load_settings(str(tmp_path / "no_such.json"))


def test_from_env_reads_the_variable_at_call_time(tmp_path, monkeypatch):
    assert from_env() == {}
    monkeypatch.setenv(ENV_CONFIG, _write(tmp_path, {"a_layer": {"timeout_ms": 5}}))
    assert from_env()["a_layer"].timeout_ms == 5.0
    monkeypatch.setenv(ENV_CONFIG, "   ")
    assert from_env() == {}
