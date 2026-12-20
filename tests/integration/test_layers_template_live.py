"""The project `cine-rec layers new` writes, against a real database: its
migration runs, and `cine-rec layers check` loads it — the steps the
command prints, done."""

from __future__ import annotations

import asyncio
import contextlib
import importlib.util
import io

import pytest

from cine_rec_engine import cli
from cine_rec_engine.layers import registry, storage

pytestmark = pytest.mark.integration


@pytest.fixture()
async def project(tmp_path, integration_env, integration_dsn, monkeypatch):
    pool = integration_env["pool"]
    for var in (registry.ENV_LAYERS, registry.ENV_STRICT, registry.ENV_PATHS,
                "CINE_REC_LAYERS_CONFIG", storage.ENV_AUTO_MIGRATE):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(registry, "_entry_points", lambda: [])
    monkeypatch.setenv("DATABASE_URL", integration_dsn)
    monkeypatch.setenv(registry.ENV_LAYERS, "mood")
    await _wipe(pool)
    assert cli.main(["layers", "new", "mood", "--dir", str(tmp_path)]) == 0
    spec = importlib.util.spec_from_file_location("cre_template_mood",
                                                  tmp_path / "mood" / "mood" / "layer.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    registry.register(module.LAYER())  # what the entry point would load
    try:
        yield pool
    finally:
        registry.reset_registered()
        await _wipe(pool)


async def _wipe(pool) -> None:
    await pool.execute("DROP SCHEMA IF EXISTS ext_mood CASCADE")
    if await pool.fetchval("SELECT to_regclass($1) IS NOT NULL", storage.TRACKER_TABLE):
        await pool.execute(f"DELETE FROM {storage.TRACKER_TABLE} WHERE layer = 'mood'")


def run(*argv: str):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli.main(list(argv))
    return code, out.getvalue(), err.getvalue()


async def cli_run(*argv: str):
    return await asyncio.to_thread(run, *argv)


async def test_the_printed_steps_in_order(project):
    pool = project

    code, _, err = await cli_run("layers", "check")
    assert code == 1 and "SKIPPED — migrations: " in err and "cine-rec layers migrate" in err

    code, out, err = await cli_run("layers", "migrate")
    assert (code, err) == (0, "") and out == "mood: applied 0001_init\n"
    assert await pool.fetchval("SELECT to_regclass('ext_mood.notes') IS NOT NULL")

    code, out, err = await cli_run("layers", "check")
    assert (code, err) == (0, "")
    assert out.splitlines() == [
        "mood 0.1.0 (code): ok", "  features 1, migrations 1", "  tables: ext_mood.notes",
        "layers: 1 loaded, 0 skipped; the layers may take 40 ms per request"]
