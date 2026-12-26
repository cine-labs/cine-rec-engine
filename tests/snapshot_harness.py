"""An in-memory catalog behind a fake asyncpg pool, for the find_similar
snapshot.

Every engine query runs through ``pool.acquire()`` and ``db.fetch`` —
recall channels and enrichment alike — so one fake connection that
routes on the SQL text covers all of them. The real query functions stay
in the loop: a refactor that hands a query a different argument shows
up as a different snapshot instead of a silently satisfied fake.

The catalog is small on purpose and hand-written. Each title exists to
switch something on: a shared cast, a shared composer, a year gap, a
mega-hit vote count, a title with no title, a movie and a series that
share a TMDB id.
"""

from __future__ import annotations

import re
from typing import Any, Iterable, Optional

# --- the catalog -----------------------------------------------------------

PEOPLE = {
    501: "Ada Stone", 502: "Bo Laren", 503: "Cleo March", 504: "Dov Aran",
    510: "Wren Hale", 520: "Mira Sol", 530: "Theo Lens",
    601: "Lead One", 602: "Lead Two", 603: "Lead Three", 604: "Lead Four",
    605: "Lead Five", 606: "Lead Six", 607: "Lead Seven", 610: "Tv Lead",
}

_AUTEUR_JOBS = ("Director", "Creator", "Writer")


def _t(**kw: Any) -> dict:
    kw.setdefault("title_en", kw["title"])
    for key in ("cast", "crew", "keywords", "companies", "networks"):
        kw.setdefault(key, [])
    kw.setdefault("lang", "en")
    kw.setdefault("collection", None)
    kw.setdefault("cinematic", None)
    kw.setdefault("runtime", None)
    kw.setdefault("overview", "")
    kw.setdefault("poster_path", None)
    kw.setdefault("genre_ids", [])
    return kw


_TITLES = [
    _t(id=155, media_type="movie", title="Knightfall",
       genres=["Action", "Crime", "Drama", "Thriller"], release_year=2008,
       vote_count=30000, vote_average=8.5, popularity=90.0,
       overview="A vigilante defends a city from a chaotic criminal mastermind.",
       collection=1726, runtime=152, genre_ids=[28, 80, 18, 53],
       cast=[(601, "Lead One", 0), (602, "Lead Two", 1), (603, "Lead Three", 2),
             (604, "Lead Four", 3), (605, "Lead Five", 4), (606, "Lead Six", 5),
             (607, "Lead Seven", 6)],
       crew=[(501, "Director"), (510, "Writer"), (520, "Original Music Composer"),
             (530, "Director of Photography")],
       keywords=["crime fighter", "gotham", "villain", "hero", "chaos",
                 "moral dilemma"],
       companies=["Syncopy", "Warner Bros."],
       cinematic={"narrative_complexity": "nonlinear", "pacing": "propulsive",
                  "emotional_arc": ["tense", "dark"]}),
    _t(id=27205, media_type="movie", title="Dreamheist",
       genres=["Action", "Adventure", "Sci-Fi", "Thriller"], release_year=2010,
       vote_count=24000, vote_average=8.8, popularity=85.0,
       overview="Thieves enter dreams to plant an idea in a tycoon's mind.",
       runtime=148, genre_ids=[28, 12, 878, 53],
       cast=[(601, "Lead One", 0), (603, "Lead Three", 1), (606, "Lead Six", 2)],
       crew=[(501, "Director"), (510, "Writer"), (520, "Original Music Composer"),
             (530, "Director of Photography")],
       keywords=["dream", "subconscious", "heist", "mind game", "twist ending"],
       companies=["Syncopy", "Warner Bros."],
       cinematic={"narrative_complexity": "linear", "pacing": "propulsive",
                  "emotional_arc": ["tense", "hopeful"]}),
    _t(id=133, media_type="movie", title="Amnesia",
       genres=["Mystery", "Thriller"], release_year=2000, vote_count=18000,
       vote_average=8.4, popularity=60.0,
       overview="A man who cannot form memories hunts his wife's killer.",
       runtime=113, genre_ids=[96, 53],
       cast=[(604, "Lead Four", 0), (607, "Lead Seven", 1)],
       crew=[(501, "Director"), (510, "Writer")],
       keywords=["memory loss", "amnesia", "unreliable narrator", "revenge"],
       companies=["Syncopy", "Newmarket"],
       cinematic={"narrative_complexity": "nonlinear", "pacing": "contemplative",
                  "emotional_arc": ["tense"]}),
    _t(id=1396, media_type="tv", title="Bad Chem",
       genres=["Crime", "Drama", "Thriller"], release_year=2008, vote_count=15000,
       vote_average=9.0, popularity=95.0,
       overview="A chemistry teacher turns to cooking meth after a diagnosis.",
       crew=[(502, "Creator"), (510, "Writer")],
       cast=[(610, "Tv Lead", 0), (603, "Lead Three", 1)],
       networks=["AMC"], companies=["High Bridge"], genre_ids=[80, 18, 53],
       keywords=["drug dealer", "chemistry", "crime lord", "transformation"],
       cinematic={"narrative_complexity": "linear", "pacing": "slow-burn",
                  "emotional_arc": ["dark"]}),
    _t(id=1399, media_type="tv", title="Throne Games",
       genres=["Action", "Adventure", "Drama"], release_year=2011,
       vote_count=20000, vote_average=9.2, popularity=99.0,
       overview="Noble houses scheme for a throne while winter comes.",
       crew=[(502, "Director")], cast=[(610, "Tv Lead", 0)], networks=["HBO"],
       companies=["Home Box"], genre_ids=[10759, 18],
       keywords=["kingdom", "dragon", "betrayal"]),

    # --- candidates ---
    _t(id=680, media_type="movie", title="Fiction in Pulp",
       genres=["Crime", "Drama", "Thriller"], release_year=1994, vote_count=22000,
       vote_average=8.9, popularity=70.0,
       overview="Interlocking criminal lives collide over a briefcase.",
       runtime=154, genre_ids=[80, 18, 53],
       cast=[(603, "Lead Three", 0), (605, "Lead Five", 1)],
       crew=[(503, "Director"), (510, "Writer")],
       keywords=["criminal", "villain", "nonlinear", "redemption"],
       companies=["Miramax"],
       cinematic={"narrative_complexity": "nonlinear", "pacing": "propulsive",
                  "emotional_arc": ["tense", "dark"]}),
    # shares the TMDB id with the Knightfall movie — ids collide across media
    _t(id=155, media_type="tv", title="Knightfall Tales",
       genres=["Drama", "Action"], release_year=2012, vote_count=3000,
       vote_average=7.4, popularity=30.0, cast=[(610, "Tv Lead", 0)],
       crew=[(504, "Director")], networks=["CW"], genre_ids=[18, 10759]),
    _t(id=490132, media_type="movie", title="Knightfall Rises",
       genres=["Action", "Crime", "Drama", "Thriller"], release_year=2012,
       vote_count=19000, vote_average=8.3, popularity=80.0,
       overview="A broken vigilante returns to save his city from a mercenary.",
       collection=1726, runtime=165, genre_ids=[28, 80, 18, 53],
       cast=[(601, "Lead One", 0), (602, "Lead Two", 1)],
       crew=[(501, "Director"), (510, "Writer")],
       keywords=["crime fighter", "gotham", "hero", "redemption"],
       companies=["Syncopy", "Warner Bros."],
       cinematic={"narrative_complexity": "linear", "pacing": "propulsive",
                  "emotional_arc": ["tense"]}),
    _t(id=13475, media_type="movie", title="The Annihilator",
       genres=["Action", "Sci-Fi"], release_year=1984, vote_count=9000,
       vote_average=8.1, popularity=55.0, cast=[(607, "Lead Seven", 0)],
       crew=[(504, "Director")], runtime=107, genre_ids=[28, 878],
       keywords=["cyborg", "time travel", "machine"], companies=["Orion"],
       cinematic={"narrative_complexity": "linear", "pacing": "propulsive",
                  "emotional_arc": ["tense"]}),
    _t(id=812, media_type="movie", title="Ala ed-Din",
       genres=["Animation", "Adventure", "Comedy", "Family", "Fantasy"],
       release_year=1992, vote_count=12000, vote_average=8.0, popularity=58.0,
       crew=[(502, "Director")], runtime=90, genre_ids=[16, 12, 35, 10751, 14],
       keywords=["genie", "wish", "princess", "musical"], companies=["Disney"],
       cinematic={"narrative_complexity": "linear", "pacing": "propulsive",
                  "emotional_arc": ["joyful"]}),
    _t(id=671, media_type="movie", title="Wizard School",
       genres=["Adventure", "Family", "Fantasy"], release_year=2001,
       vote_count=21000, vote_average=7.9, popularity=75.0,
       cast=[(602, "Lead Two", 0)], crew=[(504, "Director")], collection=8558,
       runtime=152, genre_ids=[12, 10751, 14],
       keywords=["wizard", "school", "magic", "friendship"],
       companies=["Warner Bros."],
       cinematic={"narrative_complexity": "linear", "pacing": "steady",
                  "emotional_arc": ["hopeful"]}),
    _t(id=1429, media_type="tv", title="Titan's Assault", lang="ja",
       genres=["Animation", "Action", "Drama", "Fantasy", "Horror", "Thriller"],
       release_year=2013, vote_count=8000, vote_average=8.7, popularity=88.0,
       crew=[(502, "Director")], networks=["MBS"], genre_ids=[16, 10759, 18],
       keywords=["titan", "survival", "military", "revenge"],
       cinematic={"narrative_complexity": "linear", "pacing": "frenetic",
                  "emotional_arc": ["dark", "tense"]}),
    _t(id=999001, media_type="movie", title="Hidden Gem",
       genres=["Crime", "Drama", "Mystery"], release_year=2015, vote_count=900,
       vote_average=7.8, popularity=12.0, crew=[(503, "Director")], runtime=98,
       genre_ids=[80, 18, 96], keywords=["small town", "secret", "detective"],
       companies=["A24"],
       cinematic={"narrative_complexity": "linear", "pacing": "contemplative",
                  "emotional_arc": ["melancholic"]}),
    # under the genre channel's vote floor — only via-tagged channels recall it
    _t(id=999002, media_type="movie", title="Obscure",
       genres=["Crime", "Thriller"], release_year=2010, vote_count=120,
       vote_average=6.5, popularity=5.0, crew=[(504, "Director")],
       keywords=["obscure"]),
    _t(id=999003, media_type="movie", title="Blockbuster Nine",
       genres=["Action", "Adventure", "Sci-Fi"], release_year=2019,
       vote_count=40000, vote_average=7.2, popularity=120.0,
       cast=[(606, "Lead Six", 0)],
       crew=[(504, "Director"), (520, "Original Music Composer"),
             (530, "Director of Photography")], runtime=130,
       genre_ids=[28, 12, 878], keywords=["space", "explosion", "sequel bait"],
       companies=["Big Studio"],
       cinematic={"narrative_complexity": "linear", "pacing": "frenetic",
                  "emotional_arc": ["tense"]}),
    # no renderable title — the display rule skips it
    _t(id=999004, media_type="movie", title="", genres=["Action", "Crime"],
       release_year=2014, vote_count=5000, vote_average=8.0, popularity=40.0,
       genre_ids=[28, 80]),
    # under the prefilter's rating floor
    _t(id=999005, media_type="movie", title="Rated Low",
       genres=["Action", "Crime", "Drama"], release_year=2016, vote_count=800,
       vote_average=5.0, popularity=9.0, genre_ids=[28, 80, 18]),
    _t(id=46648, media_type="tv", title="Better Call",
       genres=["Crime", "Drama"], release_year=2015, vote_count=8000,
       vote_average=8.6, popularity=70.0,
       crew=[(502, "Creator"), (510, "Writer")],
       cast=[(610, "Tv Lead", 0), (604, "Lead Four", 1)], networks=["AMC"],
       companies=["High Bridge"], genre_ids=[80, 18],
       keywords=["lawyer", "con artist", "crime lord"],
       cinematic={"narrative_complexity": "linear", "pacing": "steady",
                  "emotional_arc": ["tense"]}),
    _t(id=60574, media_type="tv", title="Dragon House",
       genres=["Action", "Adventure", "Drama"], release_year=2022,
       vote_count=12000, vote_average=8.4, popularity=92.0,
       crew=[(502, "Director")], cast=[(610, "Tv Lead", 0)], networks=["HBO"],
       companies=["Home Box"], genre_ids=[10759, 18],
       keywords=["dragon", "kingdom", "civil war"]),
    _t(id=1485, media_type="movie", title="The Prestige of Magic",
       genres=["Drama", "Mystery", "Sci-Fi"], release_year=2006, vote_count=17000,
       vote_average=8.5, popularity=68.0, cast=[(601, "Lead One", 0)],
       crew=[(501, "Director"), (510, "Writer"), (520, "Original Music Composer"),
             (530, "Director of Photography")], runtime=130,
       genre_ids=[18, 96, 878],
       keywords=["magician", "rivalry", "obsession", "twist ending"],
       companies=["Touchstone"],
       cinematic={"narrative_complexity": "nonlinear", "pacing": "contemplative",
                  "emotional_arc": ["dark"]}),
    _t(id=157336, media_type="movie", title="Starward",
       genres=["Adventure", "Drama", "Sci-Fi"], release_year=2014,
       vote_count=21000, vote_average=8.6, popularity=82.0,
       overview="A farmer pilot crosses a wormhole to find humanity a home.",
       cast=[(601, "Lead One", 0)],
       crew=[(501, "Director"), (510, "Writer"), (520, "Original Music Composer"),
             (530, "Director of Photography")], runtime=169,
       genre_ids=[12, 18, 878],
       keywords=["space travel", "black hole", "father daughter", "sacrifice"],
       companies=["Syncopy", "Warner Bros."],
       cinematic={"narrative_complexity": "linear", "pacing": "contemplative",
                  "emotional_arc": ["hopeful", "melancholic"]}),
    _t(id=348, media_type="movie", title="Alien Cargo",
       genres=["Horror", "Sci-Fi"], release_year=1979, vote_count=11000,
       vote_average=8.4, popularity=50.0, crew=[(503, "Director")], runtime=117,
       genre_ids=[27, 878], keywords=["space", "monster", "survival",
                                      "virtual reality"], companies=["Fox"],
       cinematic={"narrative_complexity": "linear", "pacing": "slow-burn",
                  "emotional_arc": ["tense"]}),
    _t(id=603, media_type="movie", title="The Matrix of Dreams",
       genres=["Action", "Sci-Fi"], release_year=1999, vote_count=20000,
       vote_average=8.2, popularity=78.0, cast=[(605, "Lead Five", 0)],
       crew=[(503, "Director"), (510, "Writer")], runtime=136,
       genre_ids=[28, 878],
       keywords=["virtual reality", "simulation", "dream", "alternate reality"],
       companies=["Village"],
       cinematic={"narrative_complexity": "linear", "pacing": "propulsive",
                  "emotional_arc": ["mind-bending"]}),
    _t(id=693134, media_type="movie", title="Dune Express", lang="fr",
       genres=["Adventure", "Drama", "Sci-Fi"], release_year=2021,
       vote_count=15000, vote_average=8.0, popularity=95.0,
       crew=[(503, "Director"), (520, "Original Music Composer"),
             (530, "Director of Photography")], runtime=166,
       genre_ids=[12, 18, 878], keywords=["desert", "empire", "prophecy"],
       companies=["Legendary"],
       cinematic={"narrative_complexity": "linear", "pacing": "contemplative",
                  "emotional_arc": ["epic"]}),
    _t(id=463638, media_type="tv", title="Black Repertoire",
       genres=["Sci-Fi", "Thriller", "Drama"], release_year=2016, vote_count=9000,
       vote_average=8.3, popularity=65.0, networks=["Netflix"], genre_ids=[878, 53, 18],
       keywords=["technology", "dystopia", "anthology"],
       cinematic={"narrative_complexity": "anthology", "pacing": "steady",
                  "emotional_arc": ["dark"]}),
    _t(id=762, media_type="movie", title="Super Hero '78",
       genres=["Action", "Adventure", "Sci-Fi"], release_year=1978,
       vote_count=7000, vote_average=7.3, popularity=40.0,
       cast=[(607, "Lead Seven", 0)], crew=[(504, "Director")], runtime=143,
       genre_ids=[28, 12, 878], keywords=["superhero", "hero", "city"]),
]

TITLES: dict[tuple[int, str], dict] = {(t["id"], t["media_type"]): t for t in _TITLES}

# KNN neighbors per seed id: (candidate id, media_type, similarity), best first.
KNN: dict[int, list[tuple[int, str, float]]] = {
    155: [(490132, "movie", 0.91), (157336, "movie", 0.84),
          (27205, "movie", 0.80), (603, "movie", 0.74), (999002, "movie", 0.71),
          (348, "movie", 0.66), (1429, "tv", 0.61)],
    27205: [(603, "movie", 0.88), (157336, "movie", 0.80), (348, "movie", 0.70),
            (999003, "movie", 0.62), (155, "movie", 0.58), (1429, "tv", 0.50),
            (999002, "movie", 0.44)],
    133: [(1485, "movie", 0.77), (680, "movie", 0.69), (999001, "movie", 0.60)],
    1396: [(46648, "tv", 0.93), (60574, "tv", 0.70)],
    1399: [(60574, "tv", 0.90), (1429, "tv", 0.55)],
    1485: [(133, "movie", 0.77), (157336, "movie", 0.72)],
    157336: [(27205, "movie", 0.80), (1485, "movie", 0.72)],
}

# The synced behavioral graph per (seed id, seed media_type), in TMDB rank order.
TMDB: dict[tuple[int, str], list[tuple[int, str]]] = {
    (155, "movie"): [(490132, "movie"), (27205, "movie"), (157336, "movie"),
                     (133, "movie"), (999003, "movie"), (999002, "movie"),
                     (680, "movie"), (762, "movie"), (13475, "movie")],
    (155, "tv"): [(1399, "tv"), (46648, "tv"), (1429, "tv")],
    (27205, "movie"): [(603, "movie"), (157336, "movie"), (155, "movie"),
                       (348, "movie"), (693134, "movie"), (999002, "movie"),
                       (490132, "movie")],
    (133, "movie"): [(1485, "movie"), (680, "movie"), (603, "movie")],
    (1396, "tv"): [(46648, "tv"), (60574, "tv"), (155, "tv"), (1429, "tv")],
    (1399, "tv"): [(60574, "tv"), (1396, "tv"), (46648, "tv")],
    (1485, "movie"): [(133, "movie"), (157336, "movie"), (680, "movie")],
    (157336, "movie"): [(27205, "movie"), (1485, "movie"), (693134, "movie")],
    (680, "movie"): [(133, "movie"), (603, "movie"), (999001, "movie")],
}

# Batched semantic similarity per seed id. A pair that is not listed falls
# back to the overview-bigram cosine, so both paths run in every snapshot.
SEMANTIC: dict[int, dict[int, float]] = {
    155: {490132: 0.62, 680: 0.41, 157336: 0.55, 27205: 0.48, 999003: 0.22,
          13475: 0.30, 1485: 0.44},
    27205: {603: 0.71, 157336: 0.66, 348: 0.52, 155: 0.40, 999003: 0.25,
            1485: 0.45, 133: 0.38},
    133: {1485: 0.58, 680: 0.35},
    1396: {46648: 0.58, 60574: 0.20},
    1399: {60574: 0.61},
    1485: {133: 0.58, 157336: 0.49},
    157336: {27205: 0.66, 1485: 0.49},
    680: {133: 0.35, 603: 0.30},
}

_ARM_MEDIA = re.compile(r"'(movie|tv)'::text AS media_type")
_VOTE_FLOOR = re.compile(r"c\.vote_count >= (\d+)")


# --- the fake database -----------------------------------------------------


class FakeCatalog:
    """Answers the engine's SQL from the catalog above."""

    def __init__(self, without: Iterable[tuple[int, str]] = ()) -> None:
        # `without`: titles this catalog does not have
        self.titles = {k: t for k, t in TITLES.items() if k not in set(without)}
        self.filters: dict = {}       # the case's session filters
        self.fail: set[str] = set()   # query kinds that raise on purpose
        self.no_embedding: set[tuple[int, str]] = set()  # titles stored without a vector
        self.cinematic_media_type = False  # the private table carries media_type
        self.log: list[tuple[str, tuple]] = []

    def run(self, sql: str, args: tuple) -> list[dict]:
        kind = _query_kind(sql)
        self.log.append((kind, args))
        if kind in self.fail:
            raise RuntimeError(f"snapshot: {kind} forced to fail")
        return getattr(self, "_q_" + kind)(sql, *args)

    # -- helpers --
    def _keys(self, ids, media_type: Optional[str] = None) -> list[tuple[int, str]]:
        # sorted: a real result set has no order, and the engine's maps take
        # the last row per id — keep which row that is deterministic
        return sorted(k for k in self.titles if k[0] in ids
                      and (media_type is None or k[1] == media_type))

    def _row(self, key: tuple[int, str]) -> dict:
        t = self.titles[key]
        return {"id": t["id"], "title": t["title"], "title_en": t["title_en"],
                "media_type": t["media_type"], "overview": t["overview"],
                "overview_en": t["overview"], "vote_average": t["vote_average"],
                "vote_count": t["vote_count"], "popularity": t["popularity"],
                "poster_path": t["poster_path"], "collection_id": t["collection"],
                "release_year": t["release_year"], "genres": list(t["genres"])}

    def _auteurs(self, seed_key: tuple[int, str]) -> set[int]:
        if seed_key not in self.titles:
            return set()
        return {p for p, job in self.titles[seed_key]["crew"] if job in _AUTEUR_JOBS}

    def _works(self, seed_key: tuple[int, str], floor: int) -> list[dict]:
        auteurs = self._auteurs(seed_key)
        rows = []
        for key, t in self.titles.items():
            if key == seed_key or t["vote_average"] < 5.5 or t["vote_count"] < floor:
                continue
            hits = [(p, job) for p, job in t["crew"]
                    if p in auteurs and job in _AUTEUR_JOBS]
            if not hits:
                continue
            row = self._row(key)
            row["via_director"] = any(job in ("Director", "Creator") for _, job in hits)
            rows.append(row)
        rows.sort(key=lambda r: (r["id"], -r["popularity"]))
        return rows

    def _passes_filters(self, key: tuple[int, str]) -> bool:
        t, f = self.titles[key], self.filters
        if f.get("year_min") is not None and t["release_year"] < f["year_min"]:
            return False
        if f.get("year_max") is not None and t["release_year"] > f["year_max"]:
            return False
        if key[1] == "movie" and f.get("max_runtime") is not None:
            if (t["runtime"] or 10 ** 6) > f["max_runtime"]:
                return False
        if f.get("genre_ids") and not set(f["genre_ids"]) & set(t["genre_ids"]):
            return False
        if f.get("exclude_genre_ids") and set(f["exclude_genre_ids"]) & set(t["genre_ids"]):
            return False
        return True

    # -- one handler per statement shape --
    def _q_noop(self, sql: str) -> list[dict]:
        return []

    def _q_seed_info(self, sql: str, ids: list, media_type: Optional[str] = None):
        out = []
        for key in self._keys(ids, media_type):
            t = self.titles[key]
            crew = t["crew"]
            directors = sorted({p for p, job in crew if job in ("Director", "Creator")})
            top5 = sorted(t["cast"], key=lambda c: c[2])[:5]
            row = self._row(key)
            row.update({
                "rating": t["vote_average"],
                "original_language": t["lang"],
                "director": min(PEOPLE[p] for p in directors) if directors else None,
                "director_ids": directors,
                "writer_ids": sorted({p for p, job in crew if job == "Writer"}),
                "composer_ids": sorted({p for p, job in crew
                                        if job == "Original Music Composer"}),
                "dp_ids": sorted({p for p, job in crew
                                  if job == "Director of Photography"}),
                "keywords": list(t["keywords"]),
                "cast_list": [name for _, name, _ in top5],
                "cast_ids": [p for p, _, _ in top5],
                "companies": list(t["companies"]),
                "networks": list(t["networks"]),
            })
            out.append(row)
        return out

    def _q_hydrate(self, sql: str, ids: list, media_types: list) -> list[dict]:
        """Rows for keys the caller already knows — what a layer's recall
        channel recalled. In the order asked; a key not in the catalog
        is absent."""
        return [self._row(key) for key in zip(ids, media_types) if key in self.titles]

    def _q_genre_base(self, sql: str, *args):
        if "m.media_type = $1" in sql:
            media_type, base_id, genres, limit = args
            pool = [k for k in self.titles if k[1] == media_type]
        else:
            base_id, genres, limit = args
            pool = list(self.titles)
        wanted = set(genres)
        rows = [self._row(k) for k in pool
                if k[0] != base_id and self.titles[k]["vote_average"] >= 5.5
                and wanted & set(self.titles[k]["genres"])]
        if "m.media_type = $1" in sql:
            rows.sort(key=lambda r: (-r["popularity"], -r["vote_average"]))
            return rows[:limit]
        rows.sort(key=lambda r: (-len(wanted & set(r["genres"])),
                                 -(r["vote_count"] * r["vote_average"]),
                                 -r["popularity"]))
        return rows[: limit * 2]

    def _q_quality_slice(self, sql: str, *args):
        if "m.media_type = $1" in sql:
            media_type, base_id, genres, floor, limit = args
            pool = [k for k in self.titles if k[1] == media_type]
        else:
            base_id, genres, limit, floor = args
            pool = list(self.titles)
        wanted = set(genres)
        rows = [self._row(k) for k in pool
                if k[0] != base_id and self.titles[k]["vote_average"] >= 7.0
                and self.titles[k]["vote_count"] >= floor
                and wanted & set(self.titles[k]["genres"])]
        rows.sort(key=lambda r: (-r["vote_average"], -r["vote_count"]))
        return rows[:limit]

    def _enriched(self, sql: str, ids: list, media_types: Optional[list]) -> list:
        """The titles an enrichment statement asks for, each with the key
        columns its rows carry: (id, media_type) pairs when the statement
        matches on the pair, both media of an id when it matches on it."""
        if media_types is None:
            return [(key, {"media_id": key[0]}) for key in self._keys(ids)]
        assert "media_type) IN (SELECT * FROM unnest" in re.sub(r"\(\s+", "(", sql), sql
        wanted = set(zip(ids, media_types))
        return [(key, {"media_id": key[0], "media_type": key[1]})
                for key in self._keys(ids) if key in wanted]

    def _q_enrich_directors(self, sql: str, ids: list, media_types=None):
        out = []
        for key, row in self._enriched(sql, ids, media_types):
            crew = self.titles[key]["crew"]
            ids_ = sorted({p for p, job in crew if job in ("Director", "Creator")})
            if ids_:
                out.append({**row, "director": min(PEOPLE[p] for p in ids_),
                            "director_ids": ids_})
        return out

    def _q_enrich_writers(self, sql: str, ids: list, media_types=None):
        out = []
        for key, row in self._enriched(sql, ids, media_types):
            ids_ = sorted({p for p, job in self.titles[key]["crew"] if job == "Writer"})
            if ids_:
                out.append({**row, "writer_ids": ids_})
        return out

    def _q_enrich_crew_dna(self, sql: str, ids: list, media_types=None):
        out = []
        for key, row in self._enriched(sql, ids, media_types):
            crew = self.titles[key]["crew"]
            comp = sorted({p for p, job in crew if job == "Original Music Composer"})
            dp = sorted({p for p, job in crew if job == "Director of Photography"})
            if comp or dp:
                out.append({**row, "composer_ids": comp, "dp_ids": dp})
        return out

    def _q_enrich_cast(self, sql: str, ids: list, media_types=None):
        rows = []
        for key, row in self._enriched(sql, ids, media_types):
            for pid, name, _order in sorted(self.titles[key]["cast"], key=lambda c: c[2]):
                rows.append({**row, "name": name, "person_id": pid})
        return rows

    def _names(self, field: str, sql: str, ids: list, media_types) -> list[dict]:
        return [{**row, "name": name}
                for key, row in self._enriched(sql, ids, media_types)
                for name in self.titles[key][field]]

    def _q_enrich_keywords(self, sql: str, ids: list, media_types=None):
        return self._names("keywords", sql, ids, media_types)

    def _q_enrich_companies(self, sql: str, ids: list, media_types=None):
        return self._names("companies", sql, ids, media_types)

    def _q_enrich_networks(self, sql: str, ids: list, media_types=None):
        return self._names("networks", sql, ids, media_types)

    def _q_enrich_collection(self, sql: str, ids: list, media_types=None):
        return [{"id": key[0], "media_type": key[1],
                 "collection_id": self.titles[key]["collection"],
                 "original_language": self.titles[key]["lang"]}
                for key, _row in self._enriched(sql, ids, media_types)]

    def _q_cinematic(self, sql: str, *args):
        # two arguments: the (media_id, media_type) form, for tables that
        # carry the medium; one: the shipped media_id-only contract
        if len(args) == 2:
            ids, media_types = args
            keys = [k for k in zip(ids, media_types) if k in self.titles]
        else:
            keys = self._keys(args[0])
        out = []
        for key in keys:
            tags = self.titles[key]["cinematic"]
            if tags:
                # only the (media_id, media_type) form selects the medium
                medium = {"media_type": key[1]} if len(args) == 2 else {}
                out.append({"media_id": key[0], **medium, **tags})
        return out

    def _q_cinematic_probe(self, sql: str, table: str) -> list[dict]:
        return [{"?column?": 1}] if self.cinematic_media_type else []

    def _q_knn(self, sql: str, seed_id: int, limit: int):
        arms = sql.split("WITH seed AS")[1:]
        media = {_ARM_MEDIA.search(a).group(1) for a in arms}
        # the id exclusion only exists in the seed's own medium
        own = {_ARM_MEDIA.search(a).group(1) for a in arms if "AND c.id != $1" in a}
        seed_medium = next(iter(own))
        if (seed_id, seed_medium) not in self.titles or (seed_id, seed_medium) in self.no_embedding:
            return self._unordered_knn(arms, seed_id, limit, own)
        picked = [(cid, cmt, sim) for cid, cmt, sim in KNN.get(seed_id, [])
                  if cmt in media and not (cid == seed_id and cmt in own)]
        picked.sort(key=lambda x: -x[2])
        out = []
        for cid, cmt, sim in picked[:limit]:
            if (cid, cmt) not in self.titles:
                continue
            row = self._row((cid, cmt))
            row["knn_similarity"] = sim
            out.append(row)
        return out

    def _unordered_knn(self, arms: list[str], seed_id: int, limit: int, own: set) -> list[dict]:
        """What the real statement returns for a seed with no stored
        vector — /by-text's virtual seed always, a title whose embedding
        is missing sometimes. The seed vector comes from a subquery, so
        every distance is NULL, the ORDER BY has nothing to sort by, and
        up to `limit` rows arrive in the scan's order, tagged by the
        engine `via="knn"` with the cosine read as 0. The catalog order
        stands in for the scan's. (The query function's docstring
        promises an empty list; a fix belongs to the query layer and
        changes this snapshot with it.)
        """
        out: list[dict] = []
        for arm in arms:
            medium = _ARM_MEDIA.search(arm).group(1)
            floor = int(_VOTE_FLOOR.search(arm).group(1))
            taken = 0
            for key, t in self.titles.items():
                if (key[1] != medium or key in self.no_embedding
                        or t["vote_average"] < 5.5 or t["vote_count"] < floor
                        or (key[0] == seed_id and medium in own)):
                    continue
                row = self._row(key)
                row["knn_similarity"] = None
                out.append(row)
                taken += 1
                if taken == limit:
                    break
        return out[:limit]

    def _q_tmdb_batch(self, sql: str, seed_ids: list, seed_mts: list, limit: int):
        rows = []
        for sid, smt in zip(seed_ids, seed_mts):
            for rank, key in enumerate(TMDB.get((sid, smt), [])[:limit], start=1):
                if key not in self.titles:
                    continue
                row = self._row(key)
                row.update({"tmdb_rank": rank, "_seed_id": sid, "_seed_media_type": smt})
                rows.append(row)
        rows.sort(key=lambda r: (r["_seed_id"], r["_seed_media_type"], r["tmdb_rank"]))
        return rows

    def _q_tmdb_one(self, sql: str, seed_id: int, seed_mt: str, limit: int):
        rows = []
        for rank, key in enumerate(TMDB.get((seed_id, seed_mt), [])[:limit], start=1):
            if key in self.titles:
                row = self._row(key)
                row["tmdb_rank"] = rank
                rows.append(row)
        return rows

    def _q_director_batch(self, sql: str, seed_ids: list, seed_mts: list, floors: list):
        rows = []
        for ordinal, (sid, smt, floor) in enumerate(zip(seed_ids, seed_mts, floors), 1):
            for row in self._works((sid, smt), floor):
                row.update({"seed_ordinal": ordinal, "seed_media_id": sid,
                            "seed_media_type": smt})
                rows.append(row)
        rows.sort(key=lambda r: (r["seed_ordinal"], r["id"], -r["popularity"]))
        return rows

    def _q_director_one(self, sql: str, seed_id: int, seed_mt: str, floor: int):
        return self._works((seed_id, seed_mt), floor)

    def _q_filter_movies(self, sql: str, ids: list, *_params):
        return [{"id": key[0]} for key in self._keys(ids, "movie")
                if self._passes_filters(key)]

    def _q_filter_tv(self, sql: str, ids: list, *_params):
        return [{"id": key[0]} for key in self._keys(ids, "tv")
                if self._passes_filters(key)]


def _query_kind(sql: str) -> str:
    """Which engine statement this is — checked most specific first."""
    if "SET hnsw.ef_search" in sql:
        return "noop"
    if "as cast_list" in sql:
        return "seed_info"
    if "IN (SELECT * FROM unnest($1::bigint[], $2::text[]))" in sql and "EXTRACT(YEAR" in sql:
        return "hydrate"
    if "vote_average >= 7.0" in sql:
        return "quality_slice"
    if "m.id != $2" in sql or "WHERE m.id != $1" in sql:
        return "genre_base"
    if "as director_ids" in sql:
        return "enrich_directors"
    if "c.job = 'Writer'" in sql:
        return "enrich_writers"
    if "AS composer_ids" in sql:
        return "enrich_crew_dna"
    if ", p.name, c.person_id" in sql:
        return "enrich_cast"
    if ", k.name" in sql:
        return "enrich_keywords"
    if ", pc.name" in sql:
        return "enrich_companies"
    if ", n.name" in sql:
        return "enrich_networks"
    if ", collection_id, original_language" in sql:
        return "enrich_collection"
    if "attrelid = $1::regclass" in sql:
        return "cinematic_probe"
    if "FROM tmdb_cinematic" in sql:
        return "cinematic"
    if "AS knn_similarity" in sql:
        return "knn"
    if "via_director" in sql:
        return "director_batch" if "WITH seeds AS" in sql else "director_one"
    if "tmdb_recommendations" in sql:
        return "tmdb_batch" if "WITH seeds AS" in sql else "tmdb_one"
    if "SELECT m.id FROM tmdb_movies m WHERE" in sql:
        return "filter_movies"
    if "SELECT t.id FROM tmdb_tv t WHERE" in sql:
        return "filter_tv"
    raise AssertionError(f"snapshot harness: no handler for SQL:\n{sql}")


class _FakeConn:
    def __init__(self, catalog: FakeCatalog) -> None:
        self._catalog = catalog

    async def fetch(self, sql: str, *args) -> list[dict]:
        return self._catalog.run(sql, args)

    async def fetchrow(self, sql: str, *args):
        rows = await self.fetch(sql, *args)
        return rows[0] if rows else None

    async def fetchval(self, sql: str, *args):
        rows = await self.fetch(sql, args)
        return next(iter(rows[0].values())) if rows else None

    async def execute(self, sql: str, *args) -> str:
        if sql.lstrip().upper().startswith("SET LOCAL"):
            return "SET"  # a layer's read-only settings: nothing to answer
        self._catalog.run(sql, args)
        return "OK"

    def transaction(self, readonly: bool = False):
        """No-op for the fake catalog; a layer's `ctx.pool` opens one per
        statement."""
        return _NoTransaction()


class _NoTransaction:
    async def __aenter__(self) -> None:
        return None

    async def __aexit__(self, *exc) -> bool:
        return False


class _Acquire:
    def __init__(self, conn: _FakeConn) -> None:
        self._conn = conn

    async def __aenter__(self) -> _FakeConn:
        return self._conn

    async def __aexit__(self, *exc) -> bool:
        return False


class FakePool:
    """The slice of asyncpg.Pool the engine uses: acquire() only."""

    def __init__(self, catalog: FakeCatalog) -> None:
        self.catalog = catalog

    def acquire(self) -> _Acquire:
        return _Acquire(_FakeConn(self.catalog))
