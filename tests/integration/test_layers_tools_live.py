"""The tools over a real database: the public tuner fitting a layer's
feature on the demo catalog, and `bench_e2e --layers` seeding a database
of its own, loading a layer with a table and a job, measuring it, and
leaving nothing behind."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import asyncpg
import pytest

from cine_rec_engine.layers import FeatureSpec, LayerBase, registry

pytestmark = pytest.mark.integration

REPO = Path(__file__).resolve().parents[2]


# --- the public tuner ------------------------------------------------------------


class SameDecade:
    """Read from the titles themselves: two titles released within ten years."""

    specs = (FeatureSpec("same_decade", "released within ten years", 0.0),)
    requires = frozenset()
    needs_core_vector = False
    offload = False

    def compute_batch(self, seeds, cands, pair=None):
        def same(seed, cand):
            years = [row.info.get("release_year") for row in (seed, cand)]
            return 1.0 if None not in years and abs(years[0] - years[1]) <= 10 else 0.0

        return [[[same(seed, cand)] for cand in cands] for seed in seeds]


class Decade(LayerBase):
    """A layer with one feature and nothing else — no table, no setup."""

    name = "decade"
    version = "1.0.0"

    def features(self):
        return (SameDecade(),)


@pytest.fixture()
def a_clean_registry(monkeypatch):
    # Set and then deleted: the tuner sets CINE_REC_LAYERS itself, and only a
    # variable monkeypatch saw before is put back after the test.
    for var in (registry.ENV_LAYERS, registry.ENV_PATHS, registry.ENV_STRICT,
                "CINE_REC_LAYERS_CONFIG"):
        monkeypatch.setenv(var, "")
        monkeypatch.delenv(var)
    registry.reset_registered()
    yield registry
    registry.reset_registered()


async def test_the_tuner_fits_a_layers_feature_on_the_demo_catalog(
        integration_dsn, a_clean_registry, tmp_path, capsys):
    sys.path.insert(0, str(REPO / "eval"))
    import tune_weights as tw

    a_clean_registry.register(Decade())
    out = tmp_path / "my-weights.json"
    args = tw.build_parser().parse_args([
        "--dsn", integration_dsn, "--judgments", str(REPO / "eval" / "judgments.jsonl"),
        "--out", str(out), "--layers", "decade"])

    assert await tw.run(args) == 0

    art = json.loads(out.read_text())
    assert art["feature_names"] == tw.PUBLIC_FEATURES + ["decade.same_decade"]
    assert math.isfinite(art["weights"]["decade.same_decade"])
    assert art["layers"] == {"decade": "1.0.0"}       # the version it was fitted against
    report = capsys.readouterr().out
    assert "layers: decade 1.0.0 — 1 feature(s) after the core's" in report
    assert "core alone on the same split:" in report
    assert "fitted layer weights: decade.same_decade " in report


# --- the benchmark ----------------------------------------------------------------

#: A layer as a file in `CINE_REC_LAYER_PATHS`: a table, a job that fills it, an
#: Enricher that reads it and a feature built on that.
BENCH_LAYER = '''"""A layer with a table, a job that fills it, an Enricher that reads it
and a feature built on that: for the benchmark run."""
from __future__ import annotations

from cine_rec_engine import db
from cine_rec_engine.layers import FeatureSpec, Job, LayerBase, Migration


async def collect(pool, since, config):
    """Each movie's language, in the layer's table — a job is where a layer writes."""
    async with pool.acquire() as conn:
        n = await db.fetchval(conn, """
            WITH ins AS (INSERT INTO {t_benchlayer__notes} (tmdb_id, media_type, note)
                SELECT id, 'movie', original_language FROM tmdb_media WHERE media_type = 'movie'
                ON CONFLICT (tmdb_id, media_type) DO UPDATE SET note = EXCLUDED.note
                RETURNING 1)
            SELECT count(*) FROM ins""")
    return {"rows": n}


class Notes:
    name = "notes"
    scope = "both"
    provides = frozenset({"lang"})

    async def enrich(self, ctx, keys):
        rows = await ctx.fetch(
            "SELECT tmdb_id, media_type, note FROM {t_benchlayer__notes}"
            " WHERE tmdb_id = ANY($1::bigint[])", [int(k[0]) for k in keys])
        return {(r["tmdb_id"], r["media_type"]): {"lang": r["note"]} for r in rows}


class SameLanguage:
    specs = (FeatureSpec("same_language", "same original language", 0.0),)
    requires = frozenset({"benchlayer.lang"})
    needs_core_vector = False
    offload = False

    def compute_batch(self, seeds, cands, pair=None):
        return [[[1.0 if seed.ext.get("benchlayer", {}).get("lang")
                  == cand.ext.get("benchlayer", {}).get("lang") else 0.0]
                 for cand in cands] for seed in seeds]


class LAYER(LayerBase):
    name = "benchlayer"
    version = "0.1.0"

    def migrations(self):
        return [Migration("0001_init", """
            CREATE SCHEMA IF NOT EXISTS ext_benchlayer;
            CREATE TABLE IF NOT EXISTS {t_benchlayer__notes} (
                tmdb_id    bigint NOT NULL,
                media_type text   NOT NULL,
                note       text,
                PRIMARY KEY (tmdb_id, media_type));
        """)]

    def tables(self):
        return ("notes",)

    def jobs(self):
        return [Job("collect", collect)]

    def enrichers(self):
        return (Notes(),)

    def features(self):
        return (SameLanguage(),)
'''

#: A feature at weight 0 is never computed; the config file gives it one.
BENCH_CONFIG = json.dumps({"benchlayer": {"weights": {"same_language": 2.0}}})


@pytest.fixture()
async def bench_database(integration_dsn):
    """A database of the bench's own: it drops the public schema of whatever
    it is pointed at, and the suite's demo database has to survive it."""
    if "://" not in integration_dsn:
        pytest.skip("the benchmark needs its database as a URL")
    name = f"cine_rec_bench_{os.getpid()}"
    admin = await asyncpg.connect(integration_dsn)
    try:
        await admin.execute(f'CREATE DATABASE "{name}"')
    except asyncpg.InsufficientPrivilegeError:
        pytest.skip("this database role cannot create a database")
    finally:
        await admin.close()
    parts = urlsplit(integration_dsn)
    try:
        yield urlunsplit(parts._replace(path="/" + name))
    finally:
        admin = await asyncpg.connect(integration_dsn)
        try:
            await admin.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')
        finally:
            await admin.close()


async def test_the_bench_measures_a_layer_and_leaves_nothing_behind(
        bench_database, tmp_path):
    layer_file = tmp_path / "benchlayer.py"
    layer_file.write_text(BENCH_LAYER)
    config = tmp_path / "layers.json"
    config.write_text(BENCH_CONFIG)
    env = dict(os.environ, PYTHONPATH=str(REPO),
               CINE_REC_LAYER_PATHS=f"{layer_file}:LAYER",
               CINE_REC_LAYERS_CONFIG=str(config))
    for var in ("CINE_REC_LAYERS", "CINE_REC_LAYERS_STRICT", "CINE_REC_LAYERS_AUTO_MIGRATE",
                "CINE_REC_LAYERS_BUDGET_MS"):
        env.pop(var, None)

    done = subprocess.run(
        [sys.executable, str(REPO / "benchmarks" / "bench_e2e.py"), "--dsn", bench_database,
         "--wipe", "--layers", "benchlayer", "--build-layers"],
        env=env, cwd=REPO, capture_output=True, text=True, timeout=300)

    assert done.returncode == 0, done.stderr[-2000:] + done.stdout[-2000:]
    report = done.stdout
    assert "LAYERS: benchlayer 0.1.0 ok" in report
    assert "LAYER JOB benchlayer.collect: ok in" in report
    hooks = next(line for line in report.splitlines() if line.startswith("LAYER HOOKS: "))
    # the job filled the table, the Enricher read it, so the feature was computed
    assert "benchlayer.enricher:notes" in hooks and "benchlayer.features" in hooks

    conn = await asyncpg.connect(bench_database)
    try:
        # nothing of the bench is left: neither the schema it seeded nor the layer's
        assert not await conn.fetchval(
            "SELECT count(*) FROM pg_tables WHERE schemaname = 'public'")
        assert not await conn.fetchval(
            "SELECT count(*) FROM pg_namespace WHERE nspname = 'ext_benchlayer'")
    finally:
        await conn.close()
