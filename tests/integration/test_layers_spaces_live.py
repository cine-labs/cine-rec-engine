"""The embedding spaces of layers against a real pgvector: what startup
reads, the two queries of a space on the layer's own table, and a space
on the catalog answering exactly as a registered model does.
"""

from __future__ import annotations

import pytest

from cine_rec_engine import tables
from cine_rec_engine.layers import spaces
from cine_rec_engine.layers import EmbeddingSpace, LayerBase
from cine_rec_engine.service import RecommendationService

pytestmark = pytest.mark.integration

LAYER = "crew_layer"
OWN_TABLE = "ext_space_test.vectors"
DIM = 4

# unit vectors: the cosine of the first with each of the others is 0.8, 0 and -1
SEED_VEC, NEAR_VEC, SIDE_VEC, FAR_VEC = (
    "[1,0,0,0]", "[0.8,0.6,0,0]", "[0,1,0,0]", "[-1,0,0,0]")


@pytest.fixture()
async def own_table(integration_env, monkeypatch):
    """A table of the layer's own, keyed by (id, media_type), and the name
    resolution a layer registers its tables with in the storage step."""
    pool = integration_env["pool"]
    await pool.execute("CREATE SCHEMA IF NOT EXISTS ext_space_test")
    await pool.execute(f"DROP TABLE IF EXISTS {OWN_TABLE}")
    await pool.execute(
        f"CREATE TABLE {OWN_TABLE} ("
        "id bigint, media_type text, embedding_test vector(4))")
    real = tables.name
    monkeypatch.setattr(tables, "name", lambda logical: (
        OWN_TABLE if logical == f"{LAYER}__vectors" else real(logical)))
    try:
        yield pool
    finally:
        await pool.execute(f"DROP TABLE IF EXISTS {OWN_TABLE}")


@pytest.fixture()
async def titles(integration_env):
    """Four well-voted demo movies — a seed and three candidates — and one
    well-voted series."""
    pool = integration_env["pool"]

    async def ids(media_type: str, n: int) -> list:
        rows = await pool.fetch(
            "SELECT id FROM tmdb_media WHERE media_type = $1 AND vote_count >= 100"
            " AND vote_average >= 5.5 ORDER BY vote_count DESC, id LIMIT $2", media_type, n)
        assert len(rows) == n, f"the demo catalog should hold {n} well-voted {media_type}s"
        return [r["id"] for r in rows]

    return await ids("movie", 4) + await ids("tv", 1)


async def put(pool, tmdb_id, media_type, vector) -> None:
    await pool.execute(
        f"INSERT INTO {OWN_TABLE} VALUES ($1, $2, $3::vector)", tmdb_id, media_type, vector)


class SpacesLayer(LayerBase):
    """A layer with embedding spaces and nothing else."""

    name = LAYER
    version = "1.0.0"

    def __init__(self, *spaces: EmbeddingSpace) -> None:
        self._spaces = spaces

    def spaces(self):
        return list(self._spaces)


async def layer_service(pool, *declared) -> RecommendationService:
    """A service over the demo database with one layer: its spaces, and
    nothing else. `initialize` checks each space against the database."""
    svc = RecommendationService(layers=[SpacesLayer(*declared)])
    await svc.initialize(pool)
    return svc


def own(key="v") -> EmbeddingSpace:
    return EmbeddingSpace(key, "embedding_test", table="vectors", dim=DIM)


# --- what startup reads --------------------------------------------------------


async def test_startup_reads_the_dimension_of_the_layers_column(own_table, titles):
    svc = await layer_service(own_table, own())
    (space,) = svc.layers.spaces
    assert space.available and space.dim == DIM and space.table == OWN_TABLE


async def test_a_declared_dimension_that_differs_switches_the_space_off(own_table, titles):
    svc = await layer_service(own_table, EmbeddingSpace("v", "embedding_test", table="vectors",
                                                        dim=DIM + 1))
    (space,) = svc.layers.spaces
    assert not space.available
    assert space.problem == f"embedding_test holds {DIM}-dimensional vectors;" \
                             " the space declares 5"


async def test_a_catalog_column_that_was_never_written_switches_the_space_off(
        integration_env, titles):
    svc = await layer_service(
        integration_env["pool"], EmbeddingSpace("gone", "embedding_space_missing"))
    (space,) = svc.layers.spaces
    assert not space.available and space.problem == (
        "embedding_space_missing is missing on tmdb_movies, not a vector column")
    assert [b.name for b in svc.layers.layers] == [LAYER]  # the layer itself loaded
    rows = await svc.find_similar(titles[0], limit=5, rec_model=f"{LAYER}.gone")
    assert rows  # the engine's own space answered, and nothing raised


# --- the two queries of a space on the layer's own table -----------------------


async def test_knn_returns_the_nearest_titles_as_catalog_rows(own_table, titles):
    seed, near, side, far = titles[:4]
    await put(own_table, seed, "movie", SEED_VEC)
    await put(own_table, near, "movie", NEAR_VEC)
    await put(own_table, side, "movie", SIDE_VEC)
    await put(own_table, far, "movie", FAR_VEC)
    space = (await layer_service(own_table, own())).layers.spaces[0]
    assert space.available

    rows = await spaces.knn(own_table, space, seed, "movie", limit=10, vote_floor=100)

    assert [(r["id"], round(r["knn_similarity"], 6)) for r in rows] == [
        (near, 0.8), (side, 0.0), (far, 0.0)]  # nearest first; the seed itself is out
    assert all(r["via"] == "knn" and r["title"] for r in rows)  # catalog rows, tagged
    assert all(r["media_type"] == "movie" for r in rows)
    assert [r["id"] for r in await spaces.knn(
        own_table, space, seed, "movie", limit=2, vote_floor=100)] == [near, side]


async def test_cross_media_reads_the_other_medium_too(own_table, titles):
    seed, near, series = titles[0], titles[1], titles[4]
    await put(own_table, seed, "movie", SEED_VEC)
    await put(own_table, near, "movie", NEAR_VEC)
    await put(own_table, series, "tv", NEAR_VEC)
    space = (await layer_service(own_table, own())).layers.spaces[0]

    same = await spaces.knn(own_table, space, seed, "movie", limit=10, vote_floor=100)
    both = await spaces.knn(own_table, space, seed, "movie", limit=10, allow_cross_media=True,
                            vote_floor=100)

    assert [(r["id"], r["media_type"]) for r in same] == [(near, "movie")]
    assert sorted((r["id"], r["media_type"]) for r in both) == [
        (near, "movie"), (series, "tv")]


async def test_a_title_the_catalog_does_not_have_is_dropped(own_table, titles):
    seed, near = titles[:2]
    await put(own_table, seed, "movie", SEED_VEC)
    await put(own_table, near, "movie", NEAR_VEC)
    await put(own_table, 987654321, "movie", NEAR_VEC)
    space = (await layer_service(own_table, own())).layers.spaces[0]
    assert [r["id"] for r in await spaces.knn(own_table, space, seed, "movie", limit=10)] == [near]


async def test_pair_similarity_is_the_cosine_of_each_pair(own_table, titles):
    seed, near, side = titles[:3]
    await put(own_table, seed, "movie", SEED_VEC)
    await put(own_table, near, "movie", NEAR_VEC)
    await put(own_table, side, "movie", SIDE_VEC)
    space = (await layer_service(own_table, own())).layers.spaces[0]

    got = await spaces.pair_similarity(
        own_table, space, [(seed, "movie"), (999, "movie")], [(near, "movie"), (side, "movie")])

    assert got == {(seed, "movie"): {(near, "movie"): pytest.approx(0.8, abs=1e-6),
                                    (side, "movie"): pytest.approx(0.0, abs=1e-6)}}
    assert (999, "movie") not in got  # a seed with no vector in the space


async def test_the_engine_finds_the_neighbours_of_a_layer_space(own_table, titles):
    seed, near, side, far = titles[:4]
    await put(own_table, seed, "movie", SEED_VEC)
    await put(own_table, near, "movie", NEAR_VEC)
    await put(own_table, side, "movie", SIDE_VEC)
    await put(own_table, far, "movie", FAR_VEC)
    svc = await layer_service(own_table, own())

    rows = await svc.find_similar(seed, limit=20, rec_model=f"{LAYER}.v")

    shown = [r["tmdb_id"] for r in rows]
    assert near in shown and seed not in shown


# --- a space on the catalog answers as a registered model ------------------------

@pytest.fixture()
async def twin_column(integration_env):
    """A second vector column on the catalog's fact tables, holding the
    demo's own vectors: what a layer writes next to the engine's."""
    pool = integration_env["pool"]
    typ = await pool.fetchval(
        "SELECT format_type(a.atttypid, a.atttypmod) FROM pg_attribute a"
        " WHERE a.attrelid = 'tmdb_movies'::regclass AND a.attname = 'embedding_minilm'")
    assert typ and typ.startswith("vector("), f"the demo column is {typ!r}"
    try:
        for table in ("tmdb_movies", "tmdb_tv"):
            await pool.execute(
                f"ALTER TABLE {table} ADD COLUMN embedding_space_test {typ}")
            await pool.execute(
                f"UPDATE {table} SET embedding_space_test = embedding_minilm")
        yield pool
    finally:
        for table in ("tmdb_movies", "tmdb_tv"):
            await pool.execute(
                f"ALTER TABLE {table} DROP COLUMN IF EXISTS embedding_space_test")


async def test_a_catalog_space_answers_what_the_registered_model_does(twin_column, titles):
    from cine_rec_engine import metrics

    svc = await layer_service(twin_column, EmbeddingSpace("twin", "embedding_space_test"))
    (space,) = svc.layers.spaces
    assert space.available and space.on_catalog and space.dim == 384

    registered = await svc.find_similar(titles[0], limit=20, rec_model="minilm")
    metrics.reset()
    by_layer = await svc.find_similar(titles[0], limit=20, rec_model=f"{LAYER}.twin")

    assert [r["tmdb_id"] for r in registered]  # the reference space has neighbours
    assert [r["tmdb_id"] for r in by_layer] == [r["tmdb_id"] for r in registered]
    assert [r["score"] for r in by_layer] == pytest.approx([r["score"] for r in registered])
    assert metrics.snapshot()["channels"]["KNN"]["contributed"] >= 1  # by the layer's column
