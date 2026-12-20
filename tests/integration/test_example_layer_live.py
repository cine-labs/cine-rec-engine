"""The example layer on the demo catalog, as someone would take it for a
first run: enabled by its name from its file, checked and explained by the
commands, and loaded by a server with a weight of its own."""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
from pathlib import Path

import pytest

from cine_rec_engine import cli, db, metrics, service
from cine_rec_engine.layers import registry, storage

pytestmark = pytest.mark.integration

REPO = Path(__file__).resolve().parents[2]
FILE = REPO / "examples" / "layers" / "same_language" / "same_language" / "layer.py"
FEATURE = "same_language.same_language"
SEED = 27205  # the demo's Inception


@pytest.fixture()
async def with_the_example(integration_env, integration_dsn, monkeypatch):
    """The example is the only layer: enabled by name, reached by its file."""
    for var in (registry.ENV_STRICT, "CINE_REC_LAYERS_CONFIG", storage.ENV_AUTO_MIGRATE):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(registry, "_entry_points", lambda: [])
    monkeypatch.setenv("DATABASE_URL", integration_dsn)
    monkeypatch.setenv(registry.ENV_LAYERS, "same_language")
    monkeypatch.setenv(registry.ENV_PATHS, f"{FILE}:LAYER")
    try:
        yield integration_dsn
    finally:
        registry.reset_registered()


async def run(*argv: str):
    """A command's exit code, stdout and stderr."""
    captured = {}

    def in_its_thread() -> int:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(list(argv))
        captured.update(out=out.getvalue(), err=err.getvalue())
        return code

    code = await asyncio.to_thread(in_its_thread)
    return code, captured["out"], captured["err"]


async def language_of(pool, title_id: int):
    async with pool.acquire() as conn:
        return await db.fetchval(
            conn, "SELECT original_language FROM {t_tmdb_media} WHERE id = $1", title_id)


async def a_neighbor(pool, seed_id: int) -> int:
    """A demo movie that shares a genre with the seed: the genre gate lets
    the pair through."""
    async with pool.acquire() as conn:
        row = await db.fetchrow(conn, """
            SELECT m.id FROM {t_tmdb_media} m
            WHERE m.media_type = 'movie' AND m.id <> $1 AND m.vote_average >= 5.5
              AND EXISTS (SELECT 1 FROM {t_tmdb_media_genres} g
                          JOIN {t_tmdb_media_genres} s ON s.genre_id = g.genre_id
                                                          AND s.media_id = $1
                          WHERE g.media_id = m.id AND g.media_type = 'movie')
            ORDER BY m.id LIMIT 1""", seed_id)
    assert row is not None
    return row["id"]


async def test_check_finds_it_by_name_from_its_file(with_the_example):
    code, out, err = await run("layers", "check", "--json")

    assert code == 0, err
    report = json.loads(out)
    assert report["skipped"] == []
    (loaded,) = report["loaded"]
    assert (loaded["name"], loaded["version"], loaded["source"]) == (
        "same_language", "0.1.0", "file")
    assert loaded["counts"]["features"] == 1 and loaded["tables"] == []


async def test_explain_shows_the_feature_next_to_the_core(integration_env, with_the_example):
    pool = integration_env["pool"]
    cand = await a_neighbor(pool, SEED)

    code, out, err = await run("layers", "explain", str(SEED), str(cand), "--json")

    assert code == 0, err
    report = json.loads(out)
    (feature,) = [f for f in report["features"] if f["name"] == FEATURE]
    same = await language_of(pool, SEED) == await language_of(pool, cand)
    assert (feature["layer"], feature["value"], feature["weight"]) == (
        "same_language", float(same), 0.0)      # computed for the explain, at weight 0
    assert report["layers"] == {"same_language": "0.1.0"}


async def test_a_server_loads_it_and_computes_the_feature(
        integration_env, with_the_example, tmp_path, monkeypatch):
    pool = integration_env["pool"]
    config = tmp_path / "layers.json"
    config.write_text(json.dumps({"same_language": {"weights": {"same_language": 1.5}}}))
    monkeypatch.setenv("CINE_REC_LAYERS_CONFIG", str(config))

    server = service.RecommendationService()
    await server.initialize(pool)
    space = server.layers.feature_space
    assert (space.ext_names, space.ext_weights) == ((FEATURE,), (1.5,))

    rows = await server.find_similar(SEED, limit=10)

    assert len(rows) == 10
    hooks = metrics.snapshot()["layers"]["same_language"]
    assert hooks["features"]["ok"] >= 1 and hooks["features"]["budget"] == 0
