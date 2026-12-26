"""A movie and a series that share TMDB id 69557, for tests that run on a
real database.

Everything about the two differs — people, keywords, companies, language,
collection, embedding — and the seed movie (SEED) has a lot in common
with the series and nothing with the movie but the genre. All three are
popular enough for the genre channel to recall them. So a lookup by
the bare id shows: the movie takes the series' data, and its score.

`add` puts the three titles in, `remove` takes them out. The Rust parity
generators use the same titles, so both engines are compared on them.
"""

from __future__ import annotations

from cine_rec_engine import db

SHARED = 69557
SEED = 990_557
_DIMS = 384
_DRAMA = 18

_PEOPLE = {n: f"Shared Id Person {n}" for n in range(990_001, 990_013)}

# (medium, id) -> what the title carries. People are ids of _PEOPLE.
TITLES: dict = {
    ("movie", SEED): dict(
        title="The Shared Id Seed", lang="ja", collection=None, date="2010-01-01",
        vector=(1.0, 0.0), cast=[990_006, 990_007],
        crew=[(990_008, "Original Music Composer"), (990_009, "Director of Photography"),
              (990_010, "Director")],
        keywords=["shared id clockwork", "shared id harbor"], companies=["Shared Id Series Co"],
        networks=[]),
    ("movie", SHARED): dict(
        title="The Movie Of 69557", lang="en", collection=990_700, date="1991-01-01",
        vector=(0.9, 0.436), cast=[990_001, 990_002],
        crew=[(990_003, "Original Music Composer"), (990_004, "Director of Photography"),
              (990_005, "Director"), (990_011, "Writer")],
        keywords=["shared id desert"], companies=["Shared Id Movie Co"], networks=[]),
    ("tv", SHARED): dict(
        title="The Series Of 69557", lang="ja", collection=None, date="2011-01-01",
        vector=(0.6, 0.8), cast=[990_006, 990_007],
        crew=[(990_008, "Original Music Composer"), (990_009, "Director of Photography"),
              (990_012, "Creator")],
        keywords=["shared id clockwork", "shared id harbor"], companies=["Shared Id Series Co"],
        networks=["Shared Id Network"]),
}

_KEYWORDS = sorted({k for t in TITLES.values() for k in t["keywords"]})
_COMPANIES = sorted({c for t in TITLES.values() for c in t["companies"]})
_NETWORKS = sorted({n for t in TITLES.values() for n in t["networks"]})
_BASE = 990_100  # ids of the keywords, companies and networks above


async def add(pool, emb_column: str = "embedding_minilm", only=None) -> None:
    """Insert the titles (`only`: just those (medium, id) keys). Safe to
    run twice."""
    async with pool.acquire() as conn:
        await db.executemany(
            conn, "INSERT INTO {t_tmdb_people} (id, name) VALUES ($1, $2) ON CONFLICT DO NOTHING",
            list(_PEOPLE.items()))
        for table, names in (("tmdb_keywords", _KEYWORDS),
                             ("tmdb_production_companies", _COMPANIES),
                             ("tmdb_networks", _NETWORKS)):
            await db.executemany(
                conn, f"INSERT INTO {{t_{table}}} (id, name) VALUES ($1, $2)"
                      " ON CONFLICT DO NOTHING",
                [(_BASE + i, name) for i, name in enumerate(names)])
        for table in ("tmdb_movie_genres", "tmdb_tv_genres"):
            await db.execute(
                conn, f"INSERT INTO {{t_{table}}} (id, name) VALUES ($1, 'Drama')"
                      " ON CONFLICT DO NOTHING", _DRAMA)
        for (medium, tid), t in TITLES.items():
            if only is not None and (medium, tid) not in only:
                continue
            await _add_title(conn, medium, tid, t, emb_column)


async def _add_title(conn, medium: str, tid: int, t: dict, emb_column: str) -> None:
    movie = medium == "movie"
    fact, name, day = (("tmdb_movies", "title", "release_date") if movie
                       else ("tmdb_tv", "name", "first_air_date"))
    vector = "[" + ",".join(str(x) for x in (*t["vector"], *[0.0] * (_DIMS - 2))) + "]"
    extra, value = ((", collection_id", f", {int(t['collection'])}")
                    if movie and t["collection"] else ("", ""))
    await db.execute(
        conn,
        f"INSERT INTO {{t_{fact}}} (id, {name}, original_language, overview, {day},"
        f" vote_average, vote_count, popularity, {emb_column}{extra})"
        f" VALUES ($1, $2, $3, $4, $5::text::date, 8.0, 5000, 900.0, $6::text::vector{value})"
        " ON CONFLICT DO NOTHING",
        tid, t["title"], t["lang"], t["title"], t["date"], vector)

    async def link(table: str, columns: str, rows: list) -> None:
        marks = ", ".join(f"${i + 1}" for i in range(columns.count(",") + 1))
        await db.executemany(
            conn, f"INSERT INTO {{t_{table}}} ({columns}) VALUES ({marks})"
                  " ON CONFLICT DO NOTHING", rows)

    p, key = ("tmdb_movie", "movie_id") if movie else ("tmdb_tv", "tv_id")
    await link(f"{p}_genres_map", f"{key}, genre_id", [(tid, _DRAMA)])
    await link(f"{p}_cast", f"{key}, person_id, cast_order",
               [(tid, person, i) for i, person in enumerate(t["cast"])])
    await link(f"{p}_crew", f"{key}, person_id, job",
               [(tid, person, job) for person, job in t["crew"]])
    await link(f"{p}_keywords", f"{key}, keyword_id",
               [(tid, _BASE + _KEYWORDS.index(k)) for k in t["keywords"]])
    await link(f"{p}_companies", f"{key}, company_id",
               [(tid, _BASE + _COMPANIES.index(c)) for c in t["companies"]])
    if not movie:
        await link("tmdb_tv_networks_map", "tv_id, network_id",
                   [(tid, _BASE + _NETWORKS.index(n)) for n in t["networks"]])


async def remove(pool) -> None:
    """Take out everything `add` put in, and nothing else."""
    movies, series = [SEED, SHARED], [SHARED]
    people = list(_PEOPLE)
    async with pool.acquire() as conn:
        for part in ("genres_map", "cast", "crew", "keywords", "companies"):
            await db.execute(
                conn, f"DELETE FROM {{t_tmdb_movie_{part}}} WHERE movie_id = ANY($1::bigint[])",
                movies)
            await db.execute(
                conn, f"DELETE FROM {{t_tmdb_tv_{part}}} WHERE tv_id = ANY($1::bigint[])", series)
        await db.execute(
            conn, "DELETE FROM {t_tmdb_tv_networks_map} WHERE tv_id = ANY($1::bigint[])", series)
        await db.execute(conn, "DELETE FROM {t_tmdb_movies} WHERE id = ANY($1::bigint[])", movies)
        await db.execute(conn, "DELETE FROM {t_tmdb_tv} WHERE id = ANY($1::bigint[])", series)
        await db.execute(conn, "DELETE FROM {t_tmdb_people} WHERE id = ANY($1::bigint[])", people)
        for table, names in (("tmdb_keywords", _KEYWORDS),
                             ("tmdb_production_companies", _COMPANIES),
                             ("tmdb_networks", _NETWORKS)):
            await db.execute(
                conn, f"DELETE FROM {{t_{table}}} WHERE id = ANY($1::bigint[])",
                [_BASE + i for i in range(len(names))])
