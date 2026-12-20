"""`cine-rec layers explain` against a real catalog: the core's vector
for two demo titles, and a layer's feature next to it — the command end
to end, as JSON and as the table."""

from __future__ import annotations

import asyncio
import json

import pytest

from cine_rec_engine import cli, db, service
from cine_rec_engine.layers import FeatureSpec, LayerBase, registry, storage

pytestmark = pytest.mark.integration

SEED = 27205  # the demo's Inception


class Tags:
    """An Enricher that answers every key with the same payload."""

    name = "tags"
    scope = "both"
    provides = frozenset({"tag"})

    async def enrich(self, ctx, keys):
        return {tuple(key.key if hasattr(key, "key") else key): {"tag": 1.0} for key in keys}


class Tagged:
    """A FeatureProvider that reads it: 1.0 for every pair."""

    specs = (FeatureSpec("tagged", "carries the tag", 0.25),)
    requires = frozenset({"mood_tag.tag"})
    needs_core_vector = False
    offload = False

    def compute_batch(self, seeds, cands, pair=None):
        return [[[1.0] for _ in cands] for _ in seeds]


class Tagger(LayerBase):
    """The smallest layer that moves a score: one feature, one key."""

    name = "mood_tag"
    version = "1.0.0"

    def enrichers(self):
        return (Tags(),)

    def features(self):
        return (Tagged(),)


@pytest.fixture()
async def catalog(integration_env, integration_dsn, monkeypatch):
    pool = integration_env["pool"]
    for var in (registry.ENV_LAYERS, registry.ENV_STRICT, registry.ENV_PATHS,
                "CINE_REC_LAYERS_CONFIG", storage.ENV_AUTO_MIGRATE):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(registry, "_entry_points", lambda: [])
    monkeypatch.setenv("DATABASE_URL", integration_dsn)
    try:
        yield pool
    finally:
        registry.reset_registered()


async def a_neighbor(pool, seed_id: int) -> int:
    """A demo movie that shares a genre with the seed: the genre gate
    lets the pair through."""
    async with pool.acquire() as conn:
        row = await db.fetchrow(conn, """
            SELECT m.id FROM {t_tmdb_media} m
            WHERE m.media_type = 'movie' AND m.id <> $1 AND m.vote_average >= 5.5
              AND EXISTS (SELECT 1 FROM {t_tmdb_media_genres} g
                          JOIN {t_tmdb_media_genres} s ON s.genre_id = g.genre_id
                                                          AND s.media_id = $1
                          WHERE g.media_id = m.id AND g.media_type = 'movie')
            ORDER BY m.id LIMIT 1""", seed_id)
    assert row is not None, "the demo catalog has no second movie sharing Inception's genres"
    return row["id"]


async def explain(*argv: str):
    """The command's exit code, stdout and stderr."""
    captured = {}

    def run() -> int:
        import contextlib
        import io

        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(["layers", "explain", *argv])
        captured.update(out=out.getvalue(), err=err.getvalue())
        return code

    code = await asyncio.to_thread(run)
    return code, captured["out"], captured["err"]


async def test_two_titles_by_the_core_alone(catalog):
    cand = await a_neighbor(catalog, SEED)

    code, out, _ = await explain(str(SEED), str(cand), "--json")

    assert code == 0
    report = json.loads(out)
    assert report["seed"]["id"] == SEED and report["candidate"]["id"] == cand
    assert report["layers"] == {} and report["genre_gate"] is None
    assert sorted(f["name"] for f in report["features"]) == sorted(service.FEATURE_NAMES)
    assert report["score"]["extension"] == 0.0
    assert report["score"]["core"] == round(sum(f["contribution"] for f in report["features"]), 6)

    code, out, _ = await explain(str(SEED), str(cand))
    assert code == 0
    lines = out.splitlines()
    assert lines[0].startswith(f"seed        {SEED} (movie): ")
    assert lines[1].startswith(f"candidate   {cand} (movie): ")
    assert "layers      none enabled" in lines  # and no genre-gate line: no layer to gate
    assert not any(line.startswith("genre gate") for line in lines)
    heads = ("seed ", "candidate ", "genre gate", "score ", "layers ", "feature ")
    shown = [line for line in lines if line and not line.startswith(" ")
             and not line.startswith(heads)]
    assert shown and all(line.split()[0] in service.FEATURE_NAMES for line in shown)
    assert all(not line.endswith("    0.0000") for line in shown)  # what adds nothing is left out

    code, out, _ = await explain(str(SEED), str(cand), "--all")
    assert code == 0 and any(line.startswith("cosine_sim ") for line in out.splitlines())


async def test_a_layers_feature_is_there_with_what_it_adds(catalog):
    cand = await a_neighbor(catalog, SEED)
    registry.register(Tagger())

    code, out, err = await explain(str(SEED), str(cand), "--json")

    assert code == 0 and "skipped" not in err
    report = json.loads(out)
    assert report["layers"] == {"mood_tag": "1.0.0"} and report["genre_gate"] == "pass"
    (mine,) = [f for f in report["features"] if f["name"] == "mood_tag.tagged"]
    assert (mine["layer"], mine["label"], mine["value"]) == ("mood_tag", "carries the tag", 1.0)
    assert (mine["weight"], mine["contribution"]) == (0.25, 0.25)
    assert report["score"]["extension"] == 0.25
    assert len(report["features"]) == len(service.FEATURE_NAMES) + 1

    code, out, _ = await explain(str(SEED), str(cand))
    assert code == 0
    assert any(line.startswith("mood_tag.tagged ") and line.endswith("1.0000   0.2500    0.2500")
               for line in out.splitlines())


async def test_an_id_is_asked_for_with_its_media_type(catalog):
    """An id is not a title: Inception is a film, and 27205 is no series."""
    code, _, err = await explain(f"{SEED}:tv", str(SEED), "--json")

    assert code == 1
    assert err.strip() == f"error: not in the catalog: seed {SEED}:tv or candidate {SEED}"


async def test_a_title_the_catalog_lacks_is_said(catalog):
    code, _, err = await explain(str(SEED), "99999999")

    assert code == 1
    assert err.strip() == f"error: not in the catalog: seed {SEED} or candidate 99999999"
