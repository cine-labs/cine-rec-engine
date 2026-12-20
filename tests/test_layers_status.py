"""What the operator sees of the layers: `cine-rec layers list` and
`cine-rec layers check`, the `layers` of `/health`, and what `/metrics`
says about them (`cine_rec_engine/layers/registry.py`: `inventory`,
`health`, `check_report`)."""

from __future__ import annotations

import asyncio
import dataclasses
import json

import pytest
from fastapi.testclient import TestClient

from cine_rec_engine import cli, metrics
from cine_rec_engine.layers import API_VERSION, EmbeddingSpace, FeatureSpec
from cine_rec_engine.layers import registry as reg
from cine_rec_engine.layers.runtime import BREAKER_FAILURES_IN_A_ROW
from cine_rec_engine.serve import create_app
from layer_stubs import FakeEntryPoint, Features, StubLayer

ENVS = (reg.ENV_LAYERS, reg.ENV_STRICT, reg.ENV_PATHS, "CINE_REC_LAYERS_CONFIG")

LAYER_FILE = '''
from cine_rec_engine.layers import LayerBase


class LAYER(LayerBase):
    name = "from_file"
    version = "2.0.0"
'''


def good(name="alpha", **parts) -> StubLayer:
    """A layer that stands on its own, with one feature."""
    return StubLayer(name, features=(Features(FeatureSpec("f", "a feature", 0.5),),), **parts)


def install(monkeypatch, *layers) -> list:
    """The layers as installed entry points, one per layer, by name — an
    entry point given as one is installed as it is."""
    eps = [layer if isinstance(layer, FakeEntryPoint) else FakeEntryPoint(layer.name, layer)
           for layer in layers]
    monkeypatch.setattr(reg, "_entry_points", lambda: eps)
    return eps


def row_of(rows, name):
    (row,) = [row for row in rows if row["name"] == name]
    return row


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    for var in ENVS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(reg, "_entry_points", lambda: [])
    reg.reset_registered()
    metrics.reset()
    yield
    reg.reset_registered()
    metrics.reset()


# --- what is installed and what is enabled ----------------------------------------


def test_nothing_anywhere_is_no_rows():
    assert reg.inventory() == []


def test_an_installed_layer_that_is_not_enabled_is_listed_and_never_imported(monkeypatch):
    (ep,) = install(monkeypatch, good())

    (row,) = reg.inventory()

    assert row == {"name": "alpha", "source": "entry_point", "enabled": False, "how": "",
                   "imported": False, "version": None, "api_version": None, "counts": {},
                   "tables": [], "problem": ""}
    assert ep.loads == 0  # installed is not enabled: nothing runs unasked


def test_a_layer_enabled_by_name_is_imported_and_described(monkeypatch):
    monkeypatch.setenv(reg.ENV_LAYERS, "alpha")
    (ep,) = install(monkeypatch, good(tables=("profiles",)))

    row = row_of(reg.inventory(), "alpha")

    assert ep.loads == 1
    assert (row["enabled"], row["how"], row["source"]) == (True, reg.ENV_LAYERS, "entry_point")
    assert (row["version"], row["api_version"], row["problem"]) == ("1.0.0", API_VERSION, "")
    assert row["counts"] == {"features": 1} and row["tables"] == ["profiles"]  # as it declares them


def test_a_star_enables_every_installed_layer(monkeypatch):
    monkeypatch.setenv(reg.ENV_LAYERS, " * ")
    install(monkeypatch, good("alpha"), good("beta"))

    rows = reg.inventory()

    assert [(r["name"], r["enabled"], r["how"]) for r in rows] == [
        ("alpha", True, "*"), ("beta", True, "*")]
    assert all(r["imported"] for r in rows)


def test_all_imports_what_is_not_enabled_to_describe_it(monkeypatch):
    eps = install(monkeypatch, good("alpha"), good("beta"))
    monkeypatch.setenv(reg.ENV_LAYERS, "alpha")

    without = reg.inventory()
    assert [e.loads for e in eps] == [1, 0]  # the one enabled; the other never
    with_all = reg.inventory(import_all=True)

    assert row_of(without, "beta")["imported"] is False
    row = row_of(with_all, "beta")
    assert (row["imported"], row["enabled"], row["version"]) == (True, False, "1.0.0")
    assert [e.loads for e in eps] == [2, 1]


def test_a_layer_given_in_code_is_enabled_and_wins_over_an_installed_one(monkeypatch):
    in_code = good("alpha", version="9.9.9")
    reg.register(in_code)
    install(monkeypatch, good("alpha"))

    (row,) = reg.inventory()

    assert (row["source"], row["how"], row["version"]) == ("code", "code", "9.9.9")
    assert row["also_installed"] == "entry_point"


def test_a_name_nothing_answers_is_a_row_with_the_problem(monkeypatch):
    monkeypatch.setenv(reg.ENV_LAYERS, "alpha, ghost")

    ghost = row_of(reg.inventory(), "ghost")

    assert (ghost["enabled"], ghost["imported"], ghost["source"]) == (True, False, "")
    assert ghost["problem"] == ("no layer by that name is installed (entry point group"
                                f" {reg.ENTRY_POINT_GROUP}, or {reg.ENV_PATHS})")


def test_a_layer_that_cannot_be_imported_says_what_went_wrong(monkeypatch):
    monkeypatch.setenv(reg.ENV_LAYERS, "bad")
    install(monkeypatch, FakeEntryPoint("bad", error=ImportError("no such module")))

    row = row_of(reg.inventory(), "bad")

    assert row["imported"] is False and row["enabled"] is True
    assert row["problem"] == "failed to import: ImportError('no such module')"


def test_an_entry_point_that_names_another_layer_is_said(monkeypatch):
    monkeypatch.setenv(reg.ENV_LAYERS, "other")
    install(monkeypatch, FakeEntryPoint("other", good("mood")))

    row = row_of(reg.inventory(), "other")

    assert "loads a layer named 'mood'" in row["problem"] and row["imported"] is False


def test_a_layer_that_breaks_the_rules_is_described_with_what_it_breaks(monkeypatch):
    monkeypatch.setenv(reg.ENV_LAYERS, "ugly")
    install(monkeypatch, StubLayer("ugly", api_version=99))

    row = row_of(reg.inventory(), "ugly")

    assert row["imported"] is True and "api_version" in row["problem"]


def test_a_file_is_a_layer_too_and_a_broken_one_is_listed_as_such(monkeypatch, tmp_path):
    path = tmp_path / "layer.py"
    path.write_text(LAYER_FILE)
    monkeypatch.setenv(reg.ENV_PATHS, f"{path}:LAYER, {tmp_path / 'nope.py'}:LAYER")
    monkeypatch.setenv(reg.ENV_LAYERS, "from_file")

    rows = reg.inventory()
    from_file = row_of(rows, "from_file")

    assert (from_file["source"], from_file["version"], from_file["enabled"]) == (
        "file", "2.0.0", True)
    (broken,) = [row for row in rows if row["source"] == "file" and not row["name"]]
    assert "does not exist" in broken["problem"]


def test_the_enabled_come_first_and_then_by_name(monkeypatch):
    monkeypatch.setenv(reg.ENV_LAYERS, "zeta")
    install(monkeypatch, good("alpha"), good("zeta"))

    assert [row["name"] for row in reg.inventory()] == ["zeta", "alpha"]


# --- /health ------------------------------------------------------------------------


async def switched_off(registry, hook="enricher:data"):
    """Trip the breaker of the layer's hook, as five failures in a row do."""
    bound = registry.layers[0]
    run = registry.runtime.run(None, None, None)

    async def boom(*args):
        raise RuntimeError("down")

    for _ in range(BREAKER_FAILURES_IN_A_ROW):
        await run.call(bound, hook, "enricher", boom, default={})
    assert registry.runtime.open_circuits() == (("alpha", hook),)


async def test_health_lists_each_loaded_layer_as_ok():
    registry = await reg.build_registry(None, [good()])

    assert reg.health(registry) == [{"name": "alpha", "version": "1.0.0", "source": "code",
                                     "status": "ok"}]


async def test_a_layer_a_breaker_switched_part_of_is_degraded():
    registry = await reg.build_registry(None, [good()])
    await switched_off(registry)

    assert reg.health(registry) == [{"name": "alpha", "version": "1.0.0", "source": "code",
                                     "status": "degraded", "switched_off": ["enricher:data"]}]


async def test_a_layer_skipped_at_startup_is_listed_with_why(monkeypatch):
    monkeypatch.setenv(reg.ENV_LAYERS, "bad")
    install(monkeypatch, FakeEntryPoint("bad", error=ImportError("boom")))
    registry = await reg.build_registry(None, strict=False)

    assert reg.health(registry) == [{"name": "bad", "status": "skipped",
                                     "problem": "failed to import: ImportError('boom')"}]


# --- the check's report ---------------------------------------------------------------


async def test_the_report_says_what_loaded_brought_and_where_its_tables_live(monkeypatch,
                                                                             tmp_path):
    monkeypatch.setenv(reg.ENV_LAYERS, "alpha")
    install(monkeypatch, StubLayer("alpha", tables=("profiles", "titles"),
                                   spaces=(EmbeddingSpace("v", "embedding_v"),),
                                   features=(Features(FeatureSpec("f", "a feature", 0.5),
                                                      FeatureSpec("g", "another", 0.5)),)))
    config = tmp_path / "layers.json"
    config.write_text(json.dumps({"alpha": {"timeout_ms": 250, "db_role": "reader"}}))
    monkeypatch.setenv("CINE_REC_LAYERS_CONFIG", str(config))
    registry = await reg.build_registry(None)

    report = reg.check_report(registry)

    assert report["request_budget_ms"] == reg.DEFAULT_REQUEST_BUDGET_MS and report["skipped"] == []
    (layer,) = report["loaded"]
    assert (layer["name"], layer["version"], layer["source"], layer["api_version"]) == (
        "alpha", "1.0.0", "entry_point", API_VERSION)
    assert layer["counts"] == {"features": 1, "spaces": 1}  # two specs, one provider; no channel
    assert layer["tables"] == ["ext_alpha.profiles", "ext_alpha.titles"]
    assert (layer["spaces_off"], layer["timeout_ms"], layer["db_role"]) == ([], 250.0, "reader")


async def test_a_space_the_database_switched_off_is_in_the_report():
    registry = await reg.build_registry(None, [good(spaces=(EmbeddingSpace("v", "embedding_v"),))])
    registry.spaces = tuple(dataclasses.replace(space, problem='column "embedding_v" is missing')
                            for space in registry.spaces)

    (layer,) = reg.check_report(registry)["loaded"]

    assert layer["spaces_off"] == ['alpha.v: column "embedding_v" is missing']


async def test_check_does_not_stop_at_the_first_layer_that_cannot_load(monkeypatch):
    monkeypatch.setenv(reg.ENV_STRICT, "1")  # a server would refuse to start
    monkeypatch.setenv(reg.ENV_LAYERS, "alpha, bad, ugly")
    install(monkeypatch, good("alpha"), FakeEntryPoint("bad", error=ImportError("boom")),
            StubLayer("ugly", api_version=99))
    with pytest.raises(reg.LayerError, match="failed to import"):
        await reg.build_registry(None)

    registry = await reg.build_registry(None, strict=False)

    assert registry.names == ("alpha",)
    assert [(p.name, p.source) for p in registry.problems] == [("bad", "entry_point"),
                                                               ("ugly", "entry_point")]


# --- the commands --------------------------------------------------------------------


class Pool:
    def __init__(self) -> None:
        self.closed = 0

    async def close(self) -> None:
        self.closed += 1


async def run_cli(*argv: str) -> int:
    return await asyncio.to_thread(cli.main, list(argv))


@pytest.fixture()
def never_a_pool(monkeypatch):
    async def refuse(args):
        raise AssertionError("this command opens no database")

    monkeypatch.setattr(cli, "_pool", refuse)


async def test_list_opens_nothing_and_prints_a_table(monkeypatch, capsys, never_a_pool):
    monkeypatch.setenv(reg.ENV_LAYERS, "alpha")
    _alpha_ep, beta_ep = install(monkeypatch, good("alpha"), good("beta"))
    reg.register(StubLayer("zeta", version="0.1.0"))

    assert await run_cli("layers", "list") == 0

    lines = capsys.readouterr().out.splitlines()
    assert lines[0].split() == ["layer", "version", "api", "source", "enabled", "status"]
    cells = [" ".join(line.split()) for line in lines[1:]]  # the enabled first, then by name
    assert cells == [
        f"alpha 1.0.0 {API_VERSION} entry_point yes (CINE_REC_LAYERS) features 1",
        f"zeta 0.1.0 {API_VERSION} code yes (code) no components",
        "beta - - entry_point no not enabled, not imported",
    ]
    assert beta_ep.loads == 0


async def test_list_as_json_is_the_rows(monkeypatch, capsys, never_a_pool):
    monkeypatch.setenv(reg.ENV_LAYERS, "alpha")
    install(monkeypatch, good())

    assert await run_cli("layers", "list", "--json") == 0

    assert json.loads(capsys.readouterr().out) == reg.inventory()


async def test_list_says_when_nothing_is_there(capsys, never_a_pool):
    assert await run_cli("layers", "list") == 0
    assert capsys.readouterr().out == "no layer is installed, given in code, or enabled\n"


async def test_list_exits_1_when_an_enabled_layer_cannot_stand(monkeypatch, capsys, never_a_pool):
    monkeypatch.setenv(reg.ENV_LAYERS, "ghost")
    install(monkeypatch, good())

    assert await run_cli("layers", "list") == 1

    assert "no layer by that name is installed" in capsys.readouterr().out


@pytest.fixture()
async def a_pool(monkeypatch):
    pool = Pool()

    async def open_it(args):
        return pool

    monkeypatch.setattr(cli, "_pool", open_it)
    return pool


async def test_check_is_the_startup_validation_with_every_skipped_layer(monkeypatch, capsys,
                                                                        a_pool):
    monkeypatch.setenv(reg.ENV_STRICT, "1")
    monkeypatch.setenv(reg.ENV_LAYERS, "alpha, bad")
    install(monkeypatch, good("alpha", tables=("profiles",)),
            FakeEntryPoint("bad", error=ImportError("boom")))

    assert await run_cli("layers", "check") == 1

    out, err = capsys.readouterr()
    lines = out.splitlines()
    assert lines[:3] == ["alpha 1.0.0 (entry_point): ok", "  features 1",
                         "  tables: ext_alpha.profiles"]
    assert lines[-1] == ("layers: 1 loaded, 1 skipped; the layers may take 40 ms per request")
    assert len(lines) == 4
    assert err == "bad (entry_point): SKIPPED — failed to import: ImportError('boom')\n"
    assert a_pool.closed == 1


async def test_check_is_quiet_when_everything_loads(monkeypatch, capsys, a_pool):
    monkeypatch.setenv(reg.ENV_LAYERS, "alpha")
    install(monkeypatch, good())

    assert await run_cli("layers", "check") == 0

    out, err = capsys.readouterr()
    assert err == "" and out.startswith("alpha 1.0.0 (entry_point): ok\n  features 1\n")
    assert out.splitlines()[-1] == ("layers: 1 loaded, 0 skipped;"
                                    " the layers may take 40 ms per request")


async def test_check_as_json(monkeypatch, capsys, a_pool):
    monkeypatch.setenv(reg.ENV_LAYERS, "alpha")
    install(monkeypatch, good())

    assert await run_cli("layers", "check", "--json") == 0

    report = json.loads(capsys.readouterr().out)
    assert [layer["name"] for layer in report["loaded"]] == ["alpha"] and report["skipped"] == []


async def test_check_with_no_layer_enabled(capsys, a_pool):
    assert await run_cli("layers", "check") == 0
    assert capsys.readouterr().out == "no layer is enabled (CINE_REC_LAYERS is empty)\n"


async def test_check_refuses_a_config_file_that_cannot_be_read(monkeypatch, capsys, a_pool):
    monkeypatch.setenv("CINE_REC_LAYERS_CONFIG", "/nonexistent/layers.json")

    assert await run_cli("layers", "check") == 2
    assert capsys.readouterr().err.startswith("error: ")


# --- HTTP ----------------------------------------------------------------------------


class FakePool:
    def __init__(self, fail=False) -> None:
        self._fail = fail

    async def fetchval(self, *args, **kwargs):
        if self._fail:
            raise RuntimeError("db gone")
        return 1


class FakeService:
    def __init__(self, pool=None, layers=None) -> None:
        self.pool = pool or FakePool()
        if layers is not None:
            self.layers = layers


def get(path, service):
    app = create_app(service=service)
    with TestClient(app) as client:
        return client.get(path)


async def test_health_lists_the_layers_and_their_status():
    registry = await reg.build_registry(None, [good("alpha"), StubLayer("beta", version="0.2.0")])

    body = get("/health", FakeService(layers=registry)).json()

    assert body["status"] == "ok" and body["db"] is True
    assert body["layers"] == [
        {"name": "alpha", "version": "1.0.0", "source": "code", "status": "ok"},
        {"name": "beta", "version": "0.2.0", "source": "code", "status": "ok"}]


async def test_a_failing_layer_is_reported_and_does_not_fail_the_probe():
    registry = await reg.build_registry(None, [good()])
    await switched_off(registry)

    response = get("/health", FakeService(layers=registry))

    assert response.status_code == 200
    assert response.json()["layers"] == [
        {"name": "alpha", "version": "1.0.0", "source": "code", "status": "degraded",
         "switched_off": ["enricher:data"]}]


def test_health_without_layers_says_so():
    assert get("/health", FakeService()).json() == {"status": "ok", "db": True, "layers": []}


async def test_metrics_say_which_layers_are_loaded_and_what_is_switched_off():
    bare = metrics.render_prometheus(reg.LayerRegistry.EMPTY)
    assert "cine_rec_layer_loaded" not in bare and "cine_rec_layer_circuit_open" not in bare
    assert "cine_rec_layer_" not in metrics.render_prometheus()

    registry = await reg.build_registry(None, [good()])
    await switched_off(registry)
    lines = metrics.render_prometheus(registry).splitlines()

    assert 'cine_rec_layer_loaded{layer="alpha",version="1.0.0"} 1' in lines
    assert 'cine_rec_layer_circuit_open{layer="alpha",hook="enricher:data"} 1' in lines
    # the hook's own calls are there too, with what became of them
    assert 'cine_rec_layer_calls_total{layer="alpha",hook="enricher:data",outcome="error"} ' \
           f"{BREAKER_FAILURES_IN_A_ROW}" in lines


async def test_the_metrics_endpoint_passes_the_service_registry():
    registry = await reg.build_registry(None, [good()])

    text = get("/metrics", FakeService(layers=registry)).text

    assert 'cine_rec_layer_loaded{layer="alpha",version="1.0.0"} 1' in text.splitlines()
    assert "cine_rec_layer_circuit_open" not in text
