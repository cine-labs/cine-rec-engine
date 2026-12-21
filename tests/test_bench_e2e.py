"""The layers side of `benchmarks/bench_e2e.py`, without a database: its
flags, the two lines it prints about layers, and that importing the
module runs nothing. The run itself — a layer with a table and a job, on
a real database that is left clean — is in the integration suite."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "benchmarks"))

import bench_e2e as bench  # noqa: E402

DSN = ["--dsn", "postgresql://nowhere/bench"]


@pytest.fixture(autouse=True)
def no_layers_in_the_environment(monkeypatch):
    monkeypatch.delenv("CINE_REC_LAYERS", raising=False)


def test_importing_it_runs_nothing():
    """It used to run at import: `asyncio.run(main())` as the last line."""
    assert callable(bench.main) and callable(bench._measure)
    assert bench.PHASES == {} and bench.DSN is None


def test_the_wipe_is_still_required():
    with pytest.raises(SystemExit) as stopped:
        bench._parse_args(DSN)
    assert stopped.value.code == 2


def test_the_layers_flags():
    plain = bench._parse_args(DSN + ["--wipe"])
    assert (plain.layers, plain.build_layers) == (None, False)
    assert bench._layers_on(plain) is False

    with_layers = bench._parse_args(DSN + ["--wipe", "--layers", "mood,crew",
                                           "--build-layers"])
    assert (with_layers.layers, with_layers.build_layers) == ("mood,crew", True)
    assert bench._layers_on(with_layers) is True


def test_the_environment_counts_as_layers_too(monkeypatch):
    args = bench._parse_args(DSN + ["--wipe"])
    monkeypatch.setenv("CINE_REC_LAYERS", " crew ")

    assert bench._layers_on(args) is True

    monkeypatch.setenv("CINE_REC_LAYERS", " ")
    assert bench._layers_on(args) is False


def test_building_needs_layers_to_build():
    with pytest.raises(SystemExit) as stopped:
        bench._parse_args(DSN + ["--wipe", "--build-layers"])
    assert stopped.value.code == 2


def test_the_layer_line_says_what_loaded_and_what_did_not():
    health = [
        {"name": "mood", "version": "1.2.0", "source": "entry_point", "status": "ok"},
        {"name": "crew", "version": "0.3.0", "source": "code", "status": "degraded",
         "switched_off": ["features", "channel:kindred"]},
        {"name": "mood", "status": "skipped", "problem": "setup failed: no model"},
    ]

    assert bench._layer_line(health) == (
        "mood 1.2.0 ok, crew 0.3.0 degraded (features, channel:kindred),"
        " mood skipped (setup failed: no model)")


def test_the_layer_line_without_layers():
    assert bench._layer_line([]) == "none"


def test_the_hook_line_is_what_metrics_counts_per_layer_and_hook():
    hooks = {  # the shape of metrics.snapshot()["layers"]
        "zeta": {"reranker:same": {"calls": 6, "mean_ms": 0.012, "ok": 6, "error": 0,
                                   "timeout": 0, "overrun": 0, "shape": 0, "budget": 0,
                                   "open": 0}},
        "mood": {"features": {"calls": 6, "mean_ms": 0.8, "ok": 6, "error": 0, "timeout": 0,
                              "overrun": 0, "shape": 0, "budget": 0, "open": 0},
                 "channel:langmates": {"calls": 6, "mean_ms": 12.58, "ok": 4, "error": 0,
                                       "timeout": 2, "overrun": 0, "shape": 0, "budget": 0,
                                       "open": 0}},
    }

    assert bench._hook_line(hooks) == (
        "mood.channel:langmates 12.58ms x6 (2 timeout); mood.features 0.80ms x6;"
        " zeta.reranker:same 0.01ms x6")
