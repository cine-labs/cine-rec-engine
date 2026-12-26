"""The contract kit: what the engine asks of a layer, as tests the layer's
author runs in the layer's own repository (RFC §10).

    from cine_rec_engine.layers.testing import LayerContract
    from my_layer import LAYER

    class TestMyLayer(LayerContract):
        layer = LAYER
        fixtures = "demo"        # over real titles: needs DATABASE_URL.
                                 # "synthetic", the default, needs nothing.

It checks that names are well-formed and unique, that every `requires`
key is provided, that `compute_batch` returns the declared shape, in
range, and the same answer twice, that a channel returns a list per seed
with `(id, media_type)` keys, that an Enricher answers only the keys it
was asked for, that a Reranker adds no row and a `pre_cache` one gives
the same answer whoever is on the request, that the migrations apply
and apply again as a no-op (with a database), and that `compute_batch`
stays inside its budget on 20 seeds × 150 candidates.

Every check is also a plain function, for a layer that would rather call
one than collect it. They raise `AssertionError` with what went wrong;
nothing here writes to the database except `check_migrations`, which is
what `cine-rec layers migrate` does.

A hook that reaches for the database in a run that has none raises
`NoDatabase`, and its check is skipped — never failed for that.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pytest
import pytest_asyncio

from .. import db, tables
from ..media_keys import MediaKey, media_key
from ..similar.resolve import resolve_request
from . import hooks as _hooks
from . import registry as _registry
from . import storage as _storage
from .api import API_VERSION, Entity, LayerContext, PairInputs
from .config import LayerSettings
from .features import BoundProvider
from .runtime import HOOK_BUDGET_MS, LayerValueError

__all__ = [
    "NoDatabase",
    "LayerContract",
    "a_context",
    "check_budget",
    "check_channels",
    "check_enricher",
    "check_migrations",
    "check_pre_cache_rerankers_see_no_user",
    "check_providers",
    "check_rerankers",
    "check_well_formed",
    "check_golden",
    "demo_titles",
    "key_of",
    "synthetic",
]

#: Regenerate a layer's golden file instead of comparing against it.
ENV_REGEN = "CINE_REC_LAYER_GOLDEN_REGEN"


class NoDatabase(RuntimeError):
    """A hook reached for the database in a run that has none."""


def key_of(row: dict) -> Tuple[int, str]:
    return (row["id"], row.get("media_type") or "movie")


# ---------------------------------------------------------------------------
# Titles to run over
# ---------------------------------------------------------------------------

_LANGUAGES = ("en", "fr", "ja", "es", "ko")
_GENRES = ("Action", "Comedy", "Drama", "Horror", "Sci-Fi")


def synthetic(n_seeds: int = 20, n_cands: int = 150) -> Tuple[List[dict], List[dict]]:
    """Titles as the engine hands them to a layer — the fields of a
    catalog row a layer may read — without a database: `n_seeds` seeds
    and `n_cands` candidates, no id in both."""
    def title(i: int) -> dict:
        return {
            "id": 1000 + i, "tmdb_id": 1000 + i,
            "media_type": "tv" if i % 5 == 4 else "movie",
            "title": f"Title {i}",
            "genres": [_GENRES[i % 5], _GENRES[(i * 7) % 5]],
            "original_language": _LANGUAGES[i % 5],
            "overview": f"Title {i} follows a crew through trouble and home again.",
            "release_year": 1980 + i % 45,
            "rating": 5.0 + (i % 40) / 10,
            "director_ids": [9000 + i % 30],
            "cast_ids": [5000 + (i * 3) % 200, 5000 + (i * 3 + 1) % 200],
            "keywords": [f"kw{(i * 11) % 50}", f"kw{(i * 13) % 50}"],
        }

    return ([title(i) for i in range(n_seeds)],
            [title(n_seeds + i) for i in range(n_cands)])


async def demo_titles(pool: Any, n_seeds: int = 20, n_cands: int = 150
                      ) -> Tuple[List[dict], List[dict]]:
    """The best-rated titles of a real catalog, as the pipeline would load
    them: `n_seeds` seeds with the catalog's own row, and `n_cands`
    candidates with what the pipeline's enrichment adds. A catalog too
    small for both gives what it has, split in the same proportion."""
    async with pool.acquire() as conn:
        held = await db.fetchval(conn, "SELECT count(*) FROM {t_tmdb_media}")
        size = min(n_seeds + n_cands, held)
        if size < 4:
            raise AssertionError(f"the catalog holds {held} titles; the contract kit asks for"
                                 " at least 4")
        seeds_n = max(1, round(size * n_seeds / (n_seeds + n_cands)))
        picked = await db.fetch(
            conn, "SELECT id, media_type FROM {t_tmdb_media}"
                  " ORDER BY vote_average DESC NULLS LAST, id LIMIT $1", size)
    from ..queries import enrich_by_key, get_movie_info_batch

    async def load(group: Sequence[Any]) -> List[dict]:
        by_type: Dict[str, List[int]] = {}
        for row in group:
            by_type.setdefault(row["media_type"], []).append(row["id"])
        rows: Dict[MediaKey, dict] = {}
        for media_type, ids in by_type.items():
            found = await get_movie_info_batch(pool, ids, media_type)
            rows.update({(mid, media_type): info for mid, info in found.items()})
        return [dict(rows[media_key(row)], media_type=row["media_type"]) for row in group]

    seeds = await load(picked[:seeds_n])
    cands = await load(picked[seeds_n:])
    enriched = await enrich_by_key(pool, [media_key(row) for row in cands])
    for row in cands:
        row.update({k: v for k, v in enriched.get(media_key(row), {}).items() if k not in row})
    return seeds, cands


# ---------------------------------------------------------------------------
# The context a hook is given
# ---------------------------------------------------------------------------

_NO_DATABASE = ("a hook reached for the database and the run has none — set"
                " fixtures = 'demo' and DATABASE_URL")


class _NoPool:
    """The pool of a run without a database: any use says so."""

    def acquire(self) -> Any:
        raise NoDatabase(_NO_DATABASE)

    async def fetch(self, *_args: Any, **_kwargs: Any) -> Any:
        raise NoDatabase(_NO_DATABASE)

    fetchrow = fetch
    fetchval = fetch


async def _no_fetch(*_args: Any, **_kwargs: Any) -> Any:
    raise NoDatabase(_NO_DATABASE)


def a_context(bound: Any, request: Any, timeout_s: float = 60.0) -> LayerContext:
    """The context a hook gets where there is no database: a real one in
    every other respect — the request without a user, the layer's config,
    the table map, a deadline."""
    return LayerContext(
        pool=_NoPool(), request=request, config=dict(bound.settings.config), cache=None,
        deadline=time.monotonic() + timeout_s, table=tables.name, fetch=_no_fetch)


def _public_request(bound: Any, seeds: Sequence[dict]) -> Any:
    """The request a layer that does not read user data is shown: no user."""
    return resolve_request([key_of(seed) for seed in seeds], layers=_registry.LayerRegistry.EMPTY)


# ---------------------------------------------------------------------------
# The checks
# ---------------------------------------------------------------------------

def check_well_formed(layer: Any) -> None:
    """Names, versions, shapes — and that every key a provider `requires`
    is provided by an Enricher of the layer."""
    (problems,) = _registry.registry_problems([layer])
    assert not problems, "the layer does not stand on its own:\n  " + "\n  ".join(problems)


async def check_enricher(bound: Any, enricher: Any, context: LayerContext,
                         rows: Sequence[dict]) -> Dict[Tuple[int, str], dict]:
    """Run one Enricher over `rows` and hold it to its contract: a mapping
    keyed by `(tmdb_id, media_type)` — and nothing for a key it was not
    asked for. What it returned, keyed as the engine keys it."""
    keys = list(dict.fromkeys(key_of(row) for row in rows))
    answer = await enricher.enrich(context, keys)
    where = f"{bound.name}: enricher {enricher.name!r}"
    try:
        data = _hooks.as_enriched(answer)
    except LayerValueError as e:
        raise AssertionError(f"{where}: {e}") from None
    extra = sorted(set(data) - set(keys))
    assert not extra, (f"{where} answered for keys it was not asked for: "
                       f"{', '.join(f'{i}/{m}' for i, m in extra[:5])}")
    return data


async def check_channels(bound: Any, context: LayerContext, seeds: Sequence[dict]) -> None:
    """Each channel over the seeds: one list of rows per seed, each row
    keyed by `(tmdb_id, media_type)` — a `Recalled`, a `[key, score]`
    pair or a bare key."""
    for channel in bound.channels:
        answer = await channel.recall(context, [key_of(seed) for seed in seeds])
        try:
            _hooks.as_recalled(answer, len(seeds))
        except LayerValueError as e:
            raise AssertionError(f"{bound.name}: channel {channel.name!r}: {e}") from None


def _call(fn: Any, *args: Any) -> Any:
    return fn(*args)


def _cells(raw: Any, n_seeds: int, n_cands: int) -> List[List[list]]:
    """A provider's answer as plain nested lists, before the engine clips."""
    value = raw.tolist() if hasattr(raw, "tolist") else raw
    return [[list(cell) for cell in row] for row in value]


def has_inputs(provider: Any, layer: str, seeds: Sequence[Entity],
               cands: Sequence[Entity]) -> bool:
    """Whether anything carries a key the provider `requires` — as the
    engine asks before it calls one. When an Enricher wrote nothing for
    its keys, the provider is not called: it would compute from nothing."""
    keys = [str(name).partition(".")[2] for name in getattr(provider, "requires", ())]
    if not keys:
        return True
    return any(key in (entity.ext.get(layer) or {})
               for entity in list(seeds) + list(cands) for key in keys)


def check_providers(bound: Any, seeds: Sequence[Entity], cands: Sequence[Entity]
                    ) -> Dict[str, List[list]]:
    """Every provider over the whole matrix, twice: the declared shape,
    nothing outside its declared range, and the same answer both times.
    What each computed, by its first feature's name. A provider whose
    `requires` no entity carries is not called, as in the engine."""
    out: Dict[str, List[list]] = {}
    core = [[[0.0] * 28 for _ in cands] for _ in seeds]
    for provider in bound.features:
        specs = tuple(provider.specs)
        if not has_inputs(provider, bound.name, seeds, cands):
            continue
        where = f"{bound.name}: provider of {', '.join(spec.name for spec in specs)}"
        pair = PairInputs(overview_sim=[[0.0] * len(cands) for _ in seeds],
                          core_vectors=core if provider.needs_core_vector else None)
        bound_provider = BoundProvider(bound, provider, 0, len(specs))
        answers = []
        for attempt in ("first", "second"):
            raw = _call(provider.compute_batch, seeds, cands, pair)
            try:
                matrix = _hooks.feature_matrix(raw, len(seeds), len(cands), bound_provider)
            except LayerValueError as e:
                raise AssertionError(f"{where}, {attempt} call: {e}") from None
            for si, row in enumerate(_cells(raw, len(seeds), len(cands))):
                for ci, cell in enumerate(row):
                    for spec, value, kept in zip(specs, cell, matrix[si][ci]):
                        assert float(value) == kept, (
                            f"{where}: {spec.name} is {value!r} for the pair {si}×{ci},"
                            f" outside its declared range [{spec.lo:g}, {spec.hi:g}] — the"
                            " engine would clip it")
            answers.append(matrix)
        assert answers[0] == answers[1], (
            f"{where}: another answer the second time — compute_batch must give the same"
            " values for the same seeds and candidates")
        out[specs[0].name] = matrix
    return out


def check_budget(bound: Any, seeds: Sequence[Entity], cands: Sequence[Entity],
                 budget_ms: float = HOOK_BUDGET_MS["features"]) -> None:
    """Each provider's `compute_batch` over the whole matrix inside its
    budget — the best of three calls, after one to warm up. The budget is
    the engine's for the stage unless the layer's `timeout_ms` in the
    config file says otherwise; raise the test's only with a reason."""
    core = [[[0.0] * 28 for _ in cands] for _ in seeds]
    for provider in bound.features:
        if not has_inputs(provider, bound.name, seeds, cands):
            continue
        pair = PairInputs(overview_sim=[[0.0] * len(cands) for _ in seeds],
                          core_vectors=core if provider.needs_core_vector else None)
        _call(provider.compute_batch, seeds, cands, pair)
        best = min(_timed(provider.compute_batch, seeds, cands, pair) for _ in range(3))
        assert best * 1000 <= budget_ms, (
            f"{bound.name}: compute_batch takes {best * 1000:.1f} ms over {len(seeds)} seeds ×"
            f" {len(cands)} candidates; the budget is {budget_ms:g} ms, past which the engine"
            " gives up on the layer — set the layer's timeout_ms in the layers config file,"
            " or make it faster")


def _timed(fn: Any, *args: Any) -> float:
    started = time.perf_counter()
    fn(*args)
    return time.perf_counter() - started


def result_rows(seeds: Sequence[Entity], cands: Sequence[Entity]) -> List[dict]:
    """Candidate entities as result rows: what a Reranker is handed."""
    return [{"tmdb_id": cand.key[0], "media_type": cand.key[1], "score": 1.0 + i / len(cands),
             "title": cand.info.get("title"), "genres": list(cand.info.get("genres") or []),
             "rating": cand.info.get("rating"), "ext": {k: dict(v) for k, v in cand.ext.items()}}
            for i, cand in enumerate(cands[:30])]


def check_rerankers(bound: Any, context: LayerContext, rows: Sequence[dict]) -> None:
    """Each Reranker over copies of the rows: the same rows back — moved,
    re-scored or dropped — never another one, and scores that are numbers."""
    for reranker in bound.rerankers:
        handed = [dict(row) for row in rows]
        answer = _call(reranker.rerank, context, handed)
        try:
            _hooks.as_reranked(answer, handed)
        except LayerValueError as e:
            raise AssertionError(f"{bound.name}: reranker {reranker.name!r}: {e}") from None


def check_pre_cache_rerankers_see_no_user(bound: Any, rows: Sequence[dict],
                                          seeds: Sequence[dict]) -> None:
    """A `pre_cache` Reranker gives the same answer whoever is on the
    request: what it returns is stored in the shared cache, for everyone.
    The contexts are the engine's — a layer that does not read user data
    is shown a request without the user, as it always is."""
    empty = _registry.LayerRegistry.EMPTY
    request = [key_of(seed) for seed in seeds]

    def shown(req: Any) -> LayerContext:
        return a_context(bound, empty.runtime.run(None, req, None).request_for(bound))

    plain = shown(resolve_request(request, layers=empty))
    with_user = shown(resolve_request(
        request, user_id=42, exclude={(rows[0]["tmdb_id"], rows[0]["media_type"])},
        layers=empty))
    for reranker in bound.rerankers:
        if reranker.stage != "pre_cache":
            continue
        left = [dict(row) for row in rows]
        right = [dict(row) for row in rows]
        assert _call(reranker.rerank, plain, left) == _call(reranker.rerank, with_user, right), (
            f"{bound.name}: the pre_cache reranker {reranker.name!r} gave another answer"
            " with a user on the request — what it returns is cached for everyone")


async def check_migrations(pool: Any, layer: Any) -> List[str]:
    """The layer's migrations apply — once, in the order of their ids —
    and applying them again changes nothing. What ran."""
    ran = await _storage.migrate(pool, layer)
    again = await _storage.migrate(pool, layer)
    assert again == [], f"migrating a second time ran {', '.join(again)} again"
    return ran


def golden_vectors(bound: Any, seeds: Sequence[Entity], cands: Sequence[Entity],
                   n_seeds: int = 3, n_cands: int = 5) -> List[dict]:
    """What goes in a layer's golden file: the extension vector of the
    first `n_seeds` × `n_cands` pairs, in the format of the engine's own
    golden file — a list of `{"vec": [...]}`."""
    matrices = check_providers(bound, seeds[:n_seeds], cands[:n_cands])
    vectors: List[List[float]] = [[] for _ in range(n_seeds * n_cands)]
    for matrix in matrices.values():  # the providers in the order the layer declares them
        for si, row in enumerate(matrix):
            for ci, cell in enumerate(row):
                vectors[si * n_cands + ci].extend(cell)
    return [{"vec": vector} for vector in vectors]


def check_golden(bound: Any, seeds: Sequence[Entity], cands: Sequence[Entity], path: Path
                 ) -> None:
    """The layer's extension vectors are what its golden file says. With
    `CINE_REC_LAYER_GOLDEN_REGEN=1` the file is rewritten instead — look
    at the diff before you commit it."""
    got = golden_vectors(bound, seeds, cands)
    if os.getenv(ENV_REGEN, "") == "1":
        path.write_text(json.dumps(got, indent=1) + "\n", encoding="utf-8")
        return
    assert path.is_file(), f"{path} is missing; set {ENV_REGEN}=1 once to write it"
    want = json.loads(path.read_text(encoding="utf-8"))
    assert got == want, (
        f"the extension vectors are not what {path.name} says — a change in the layer's"
        f" features. If it is meant, set {ENV_REGEN}=1 and look at the diff")


# ---------------------------------------------------------------------------
# As tests
# ---------------------------------------------------------------------------

class LayerContract:
    """The engine's contract with a layer, as tests a layer's own test
    suite inherits.

        class TestMyLayer(LayerContract):
            layer = LAYER                 # the object, or its class
            fixtures = "demo"             # real titles; "synthetic" by default
            budget_ms = 10                # what compute_batch may take
            golden = "golden_ext.json"    # the layer's own record of its vectors, or None

    A check that has nothing to check — the layer has no channel, say — is
    skipped, so the report says which parts were looked at. A `pool`
    fixture of the layer's own replaces the kit's, for a database the
    test suite brings up itself. The kit asks nothing of the suite's
    asyncio mode: its asynchronous tests carry their own mark.
    """

    layer: Any = None
    fixtures: str = "synthetic"
    budget_ms: float = HOOK_BUDGET_MS["features"]
    golden: Optional[str] = None

    @pytest.fixture
    def the_layer(self) -> Any:
        assert type(self).layer is not None, "set `layer`: the layer object, or its class"
        layer = type(self).layer
        return layer() if isinstance(layer, type) else layer

    @pytest.fixture
    def bound(self, the_layer: Any) -> Any:
        check_well_formed(the_layer)
        try:
            _storage.register_tables_of(the_layer)
        except Exception as e:  # noqa: BLE001 — a table the engine cannot place
            raise AssertionError(f"{getattr(the_layer, 'name', '?')}: tables(): {e}") from None
        return _registry._bind(the_layer, "contract", LayerSettings())

    @pytest_asyncio.fixture
    async def pool(self):
        if type(self).fixtures == "synthetic":
            yield None
            return
        assert type(self).fixtures == "demo", "fixtures is 'demo' or 'synthetic'"
        dsn = os.getenv("DATABASE_URL") or os.getenv("CINE_REC_DATABASE_URL")
        if not dsn:
            pytest.skip("fixtures = 'demo' needs a database: set DATABASE_URL")
        import asyncpg

        pool = await asyncpg.create_pool(dsn, min_size=1, max_size=2)
        try:
            yield pool
        finally:
            await pool.close()

    @pytest_asyncio.fixture
    async def titles(self, pool):
        if pool is None:
            return synthetic()
        return await demo_titles(pool)

    @pytest_asyncio.fixture
    async def context(self, bound, pool, titles):
        """The context a hook gets on the request path: with a database,
        the engine's own — read-only, bounded; without one, one that says
        so when a hook reaches for it."""
        seeds, _cands = titles
        if pool is None:
            return a_context(bound, _public_request(bound, seeds))
        registry = _registry.LayerRegistry(layers=(bound,))
        request = resolve_request([key_of(seed) for seed in seeds], layers=registry)
        return registry.runtime.run(pool, request, None).context(bound, 60.0)

    async def _enrich(self, bound: Any, context: LayerContext, rows: List[dict],
                      which: str) -> None:
        for enricher in bound.enrichers:
            if enricher.scope not in which:
                continue
            data = await check_enricher(bound, enricher, context, rows)
            for row in rows:
                payload = data.get(key_of(row))
                if payload:
                    row.setdefault("ext", {}).setdefault(bound.name, {}).update(payload)

    @pytest_asyncio.fixture
    async def entities(self, bound, context, titles):
        """The titles as providers see them — with what the layer's
        Enrichers wrote, as the pipeline writes it."""
        seed_rows = [dict(row) for row in titles[0]]
        cand_rows = [dict(row) for row in titles[1]]
        try:
            await self._enrich(bound, context, seed_rows, ("seed", "both"))
            await self._enrich(bound, context, cand_rows, ("candidate", "both"))
        except NoDatabase as e:
            pytest.skip(str(e))
        as_entities = lambda rows: [  # noqa: E731 — one expression, used twice
            Entity(key=key_of(row), info=row, ext=row.get("ext") or {}) for row in rows]
        return as_entities(seed_rows), as_entities(cand_rows)

    @pytest.fixture
    def rows(self, entities) -> List[dict]:
        return result_rows(*entities)

    @staticmethod
    def _providers_with_inputs(bound: Any, entities) -> List[Any]:
        """The providers the engine would call for these entities."""
        return [provider for provider in bound.features
                if has_inputs(provider, bound.name, *entities)]

    # -- the checks ------------------------------------------------------------

    def test_the_layer_is_well_formed(self, the_layer: Any) -> None:
        check_well_formed(the_layer)
        assert the_layer.api_version == API_VERSION, (
            f"the layer speaks API {the_layer.api_version}; this engine speaks {API_VERSION}")

    def test_the_enrichers_answer_only_the_keys_they_were_asked_for(self, bound: Any,
                                                                   entities) -> None:
        if not bound.enrichers:
            pytest.skip("no Enricher")
        assert entities[0] and entities[1]

    @pytest.mark.asyncio
    async def test_the_channels_return_a_list_per_seed(self, bound: Any, context, titles
                                                       ) -> None:
        if not bound.channels:
            pytest.skip("no channel")
        try:
            await check_channels(bound, context, titles[0])
        except NoDatabase as e:
            pytest.skip(str(e))

    def test_the_providers_return_the_declared_shape_and_the_same_answer_twice(
            self, bound: Any, entities) -> None:
        if not bound.features:
            pytest.skip("no FeatureProvider")
        if not self._providers_with_inputs(bound, entities):
            pytest.skip("nothing carries the keys the providers require — the Enrichers"
                        " wrote none: run the layer's build (cine-rec layers build)")
        check_providers(bound, *entities)

    def test_the_providers_stay_within_their_budget(self, bound: Any, entities) -> None:
        if not bound.features:
            pytest.skip("no FeatureProvider")
        if not self._providers_with_inputs(bound, entities):
            pytest.skip("nothing carries the keys the providers require")
        check_budget(bound, entities[0], entities[1], budget_ms=type(self).budget_ms)

    def test_the_rerankers_return_the_rows_they_were_given(self, bound: Any, context, rows
                                                           ) -> None:
        if not bound.rerankers:
            pytest.skip("no Reranker")
        try:
            check_rerankers(bound, context, rows)
        except NoDatabase as e:
            pytest.skip(str(e))

    def test_a_pre_cache_reranker_does_not_depend_on_the_user(self, bound: Any, rows, titles
                                                              ) -> None:
        if not any(reranker.stage == "pre_cache" for reranker in bound.rerankers):
            pytest.skip("no pre_cache Reranker")
        if not getattr(bound.layer, "reads_user_data", False):
            pytest.skip("a layer that does not read user data is never shown one")
        try:
            check_pre_cache_rerankers_see_no_user(bound, rows, titles[0])
        except NoDatabase as e:
            pytest.skip(str(e))

    @pytest.mark.asyncio
    async def test_the_migrations_apply_and_apply_again_as_nothing(self, the_layer: Any, pool
                                                                   ) -> None:
        if not _storage.steps_of(the_layer):
            pytest.skip("no migration")
        if pool is None:
            pytest.skip("the migrations need a database: fixtures = 'demo' and DATABASE_URL")
        await check_migrations(pool, the_layer)

    def test_the_extension_vectors_are_what_they_were(self, bound: Any, entities,
                                                      request) -> None:
        where = type(self).golden
        if where is None:
            pytest.skip("no golden file: set `golden` to record the layer's vectors")
        if type(self).fixtures != "synthetic":
            pytest.skip("a golden file is kept over synthetic titles, which never change")
        check_golden(bound, entities[0], entities[1], Path(request.module.__file__).parent / where)
