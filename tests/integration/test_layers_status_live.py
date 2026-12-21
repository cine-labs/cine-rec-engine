"""`cine-rec layers list` and `cine-rec layers check` against a real
catalog: what check says of a layer whose migrations did not run, and
that it is quiet once they have."""

from __future__ import annotations

import asyncio
import contextlib
import io
import json

import pytest

from cine_rec_engine import cli
from cine_rec_engine.layers import LayerBase, Migration, registry, storage

pytestmark = pytest.mark.integration

INIT = Migration("0001_runs", """
    CREATE SCHEMA IF NOT EXISTS ext_mood;
    CREATE TABLE IF NOT EXISTS {t_mood__runs} (
        id serial PRIMARY KEY, mood text, built_at timestamptz DEFAULT now());
""")


class Mood(LayerBase):
    """A layer with a table of its own: it cannot serve before its
    migration ran."""

    name = "mood"
    version = "1.0.0"

    def migrations(self):
        return [INIT]

    def tables(self):
        return ["runs"]


@pytest.fixture()
async def clean_layer(integration_env, integration_dsn, monkeypatch):
    pool = integration_env["pool"]
    for var in (registry.ENV_LAYERS, registry.ENV_STRICT, registry.ENV_PATHS,
                "CINE_REC_LAYERS_CONFIG", storage.ENV_AUTO_MIGRATE):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(registry, "_entry_points", lambda: [])
    monkeypatch.setenv("DATABASE_URL", integration_dsn)
    registry.register(Mood())
    try:
        yield pool
    finally:
        registry.reset_registered()
        await pool.execute("DROP SCHEMA IF EXISTS ext_mood CASCADE")
        if await pool.fetchval("SELECT to_regclass($1) IS NOT NULL", storage.TRACKER_TABLE):
            await pool.execute(f"DELETE FROM {storage.TRACKER_TABLE} WHERE layer = 'mood'")


def run(*argv: str):
    """The command's exit code, stdout and stderr."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli.main(list(argv))
    return code, out.getvalue(), err.getvalue()


async def cli_run(*argv: str):
    return await asyncio.to_thread(run, *argv)


async def test_check_refuses_a_layer_whose_migrations_did_not_run(clean_layer):
    code, out, err = await cli_run("layers", "check")

    assert code == 1
    assert err.startswith("mood (code): SKIPPED — migrations: ")
    assert "cine-rec layers migrate" in err
    assert out.splitlines()[-1] == ("layers: 0 loaded, 1 skipped;"
                                    " the layers may take 40 ms per request")


async def test_check_is_quiet_once_the_migrations_ran(clean_layer):
    assert (await cli_run("layers", "migrate"))[0] == 0

    code, out, err = await cli_run("layers", "check")

    assert (code, err) == (0, "")
    assert out.splitlines() == [
        "mood 1.0.0 (code): ok",
        "  migrations 1",
        "  tables: ext_mood.runs",
        "layers: 1 loaded, 0 skipped; the layers may take 40 ms per request",
    ]


async def test_check_as_json_names_the_table(clean_layer):
    await cli_run("layers", "migrate")

    code, out, _ = await cli_run("layers", "check", "--json")

    assert code == 0
    report = json.loads(out)
    assert report["skipped"] == []
    (layer,) = report["loaded"]
    assert (layer["name"], layer["tables"], layer["counts"]) == (
        "mood", ["ext_mood.runs"], {"migrations": 1})


async def test_list_needs_no_database_and_describes_the_layer(clean_layer, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://nobody@127.0.0.1:1/none")

    code, out, err = await cli_run("layers", "list")

    assert (code, err) == (0, "")
    assert " ".join(out.splitlines()[1].split()) == "mood 1.0.0 1 code yes (code) migrations 1"
