"""`cine-rec layers new` (`cine_rec_engine/layers/template.py`): what it
writes is a layer that loads and meets the contract kit, and it writes
nothing else — not over a folder that exists, not under a name that is
not a layer's. Against a real database, in the integration suite."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from cine_rec_engine import __version__, cli
from cine_rec_engine.layers import Entity
from cine_rec_engine.layers.testing import (
    check_budget,
    check_providers,
    check_well_formed,
    key_of,
    synthetic,
)

FILES = ("pyproject.toml", "README.md", "mood/__init__.py", "mood/layer.py",
         "mood/migrations/0001_init.sql", "tests/test_contract.py")


def write(tmp_path: Path, name: str = "mood", *more: str) -> int:
    return cli.main(["layers", "new", name, "--dir", str(tmp_path), *more])


def load(path: Path):
    """Import a generated module on its own, as a file in CINE_REC_LAYER_PATHS
    would be."""
    spec = importlib.util.spec_from_file_location("cre_template_layer", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def project(tmp_path) -> Path:
    assert write(tmp_path) == 0
    return tmp_path / "mood"


def test_it_writes_the_project_and_nothing_else(project):
    written = sorted(str(path.relative_to(project)) for path in project.rglob("*")
                     if path.is_file())

    assert written == sorted(FILES)  # no leftover .tmpl, nothing more


def test_it_says_what_it_wrote_and_what_to_do_next(tmp_path, capsys):
    assert write(tmp_path) == 0

    out = capsys.readouterr().out
    assert out.startswith(f"wrote {tmp_path / 'mood'}/\n")
    for relative in FILES:
        assert f"  {relative}\n" in out
    assert "  pytest\n" in out
    assert "  CINE_REC_LAYERS=mood cine-rec layers migrate\n" in out


def test_the_package_declares_the_entry_point_and_the_engine(project):
    text = (project / "pyproject.toml").read_text()

    assert f'cine-rec-engine>={__version__}' in text
    assert '[project.entry-points."cine_rec_engine.layers"]\nmood = "mood.layer:LAYER"' in text
    assert 'name = "cine-rec-layer-mood"' in text
    assert "asyncio_mode" in text and "pytest-asyncio" in text


def test_the_layer_loads_on_its_own_and_keeps_the_contract(project):
    layer = load(project / "mood" / "layer.py").LAYER()  # the entry point names the class

    check_well_formed(layer)

    assert (layer.name, layer.version, layer.api_version) == ("mood", "0.1.0", 1)
    assert layer.tables() == ("notes",)
    (migration,) = layer.migrations()
    assert migration.id == "0001_init" and "{t_mood__notes}" in migration.sql
    seeds, cands = synthetic(4, 6)

    def as_entities(rows):
        return [Entity(key=key_of(row), info=row, ext={}) for row in rows]

    (provider,) = layer.features()
    assert [spec.name for spec in provider.specs] == ["same_language"]

    vectors = check_providers(_bound(layer), as_entities(seeds), as_entities(cands))
    assert vectors == {"same_language": [
        [[float(seed["original_language"] == cand["original_language"])] for cand in cands]
        for seed in seeds]}
    check_budget(_bound(layer), as_entities(seeds), as_entities(cands), budget_ms=100)


def _bound(layer):
    from cine_rec_engine.layers import registry as reg
    from cine_rec_engine.layers.config import LayerSettings

    return reg._bind(layer, "test", LayerSettings())


def test_the_tests_it_writes_run_the_contract(project):
    text = (project / "tests" / "test_contract.py").read_text()

    assert "from cine_rec_engine.layers.testing import LayerContract" in text
    assert "from mood.layer import LAYER" in text
    assert "layer = LAYER" in text and 'fixtures = "synthetic"' in text


def test_the_readme_tells_what_to_do_next(project):
    text = (project / "README.md").read_text()

    assert "CINE_REC_LAYERS=mood" in text and "cine-rec layers migrate" in text
    assert "cine-rec layers explain" in text and "pytest" in text


def test_it_writes_into_the_working_directory_by_default(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    assert cli.main(["layers", "new", "mood"]) == 0

    assert (tmp_path / "mood" / "pyproject.toml").is_file()


def test_it_refuses_to_write_over_what_is_there(tmp_path, capsys):
    assert write(tmp_path) == 0
    keep = tmp_path / "mood" / "README.md"
    keep.write_text("mine")
    capsys.readouterr()

    assert write(tmp_path) == 2


    assert keep.read_text() == "mine"
    assert "already exists" in capsys.readouterr().err


def test_it_refuses_an_empty_folder_of_that_name_too(tmp_path, capsys):
    (tmp_path / "mood").mkdir()

    assert write(tmp_path) == 2

    assert "already exists" in capsys.readouterr().err
    assert list((tmp_path / "mood").iterdir()) == []


@pytest.mark.parametrize("name", ["Mood", "my-layer", "9mood", "", "mood layer", "mood2"])
def test_a_name_that_is_not_a_layers_is_refused_before_anything_is_written(tmp_path, capsys,
                                                                           name):
    assert write(tmp_path, name) == 2

    assert "is not a layer name" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []


def test_a_name_that_is_a_layers_goes_into_every_file(tmp_path):
    assert write(tmp_path, "same_language") == 0

    assert (tmp_path / "same_language" / "same_language" / "layer.py").is_file()
    text = (tmp_path / "same_language" / "same_language" / "migrations" / "0001_init.sql"
            ).read_text()
    assert "{t_same_language__notes}" in text and "ext_same_language" in text
