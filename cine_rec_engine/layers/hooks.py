"""How the pipeline calls the layers.

One function per extension point. Each returns at once when the registry
has nothing of its kind, so a deployment without layers pays one attribute
read per stage — and the stages themselves (`similar/`) stay free of layer
detail: each has a single line that calls into here.

The order is the RFC's: the recall channels in stage 4, next to the
core's four; seed Enrichers in stage 3, candidate Enrichers over the
final pool in stage 6; the FeatureProviders in stage 7; the `pre_cache`
Rerankers among the engine's own steps in stage 8 and the `post_cache`
ones in stage 9, before the limit. An embedding space on a layer's own
table answers the engine's KNN channel and cosine query in stages 4 and
6; one on the catalog goes through them unchanged.

Every hook runs through the runtime (`layers.runtime.LayerRun`): under a
budget, behind a breaker, and a failure costs only the layer.
"""

from __future__ import annotations

import asyncio
import math
from operator import mul
from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Set, Tuple

from loguru import logger

from .. import queries as _queries
from ..similar import rerank as _similar_rerank
from ..similar.recall import assemble_pool, recall_pool
from .api import Entity, LayerBase, MediaKey, PairInputs
from . import spaces as _spaces
from .registry import DEFAULT_MAX_PER_SEED, MIN_CHANNEL_ORDER, layers_of
from .runtime import LayerValueError, json_safe

__all__ = [
    "DEGRADED_CACHE_TTL",
    "RECALL_RATING_FLOOR",
    "RECALL_RESERVE",
    "as_recalled",
    "cache_key",
    "cache_ttl",
    "compute_features",
    "describe",
    "enrich_candidates",
    "enrich_seeds",
    "explain_vectors",
    "knn",
    "pair_similarity",
    "feature_matrix",
    "layer_run",
    "recall",
    "rerank",
    "rerank_after_cache",
    "reserve_intake",
]

#: Seats each layer channel keeps past the core's own selection (RFC §4).
RECALL_RESERVE = 30
#: The floor every recall path passes — `optimize_candidate_selection`'s.
RECALL_RATING_FLOOR = 5.5

_SCOPES: Dict[str, FrozenSet[str]] = {
    "seed": frozenset({"seed", "both"}),
    "candidate": frozenset({"candidate", "both"}),
}


def layer_run(svc: Any, st: Any):
    """The request's layer state, created by the first stage that needs it."""
    if st.layer_run is None:
        st.layer_run = st.layers.runtime.run(svc.pool, st.req, st.cache)
    return st.layer_run


def key_of(row: dict) -> MediaKey:
    """A catalog row's (tmdb_id, media_type) — the key every layer speaks in."""
    return (row["id"], row.get("media_type") or "movie")


def _result_key(row: Mapping) -> MediaKey:
    """A result row's (tmdb_id, media_type)."""
    return (row.get("tmdb_id"), row.get("media_type") or "movie")  # type: ignore[return-value]


def as_enriched(value: Any) -> Dict[MediaKey, Dict[str, Any]]:
    """An Enricher's answer as `{key: JSON mapping}`.

    The answer must be a mapping keyed by (tmdb_id, media_type); a key the
    engine did not ask for is ignored, a `None` payload means "nothing for
    this one". Anything else — a key that is not a pair, a payload that is
    not a mapping, a value the cache could not hold — is a `LayerValueError`,
    and the whole call counts as a failure of shape."""
    if not isinstance(value, Mapping):
        raise LayerValueError(
            "an Enricher must return a mapping keyed by (tmdb_id, media_type), not "
            + type(value).__name__)
    out: Dict[MediaKey, Dict[str, Any]] = {}
    for raw_key, payload in value.items():
        try:
            key: MediaKey = (int(raw_key[0]), str(raw_key[1]))
        except (TypeError, IndexError, ValueError, KeyError):
            raise LayerValueError(
                f"an Enricher returned the key {raw_key!r}, which is not (tmdb_id,"
                " media_type)") from None
        if payload is None:
            continue
        if not isinstance(payload, Mapping):
            raise LayerValueError(
                f"an Enricher returned {type(payload).__name__} for {key}, not a mapping")
        out[key] = json_safe(dict(payload), f"ext[{key[0]}/{key[1]}]")
    return out


async def _enrich(svc: Any, st: Any, rows: List[dict], which: str) -> None:
    """Run every Enricher of that side, once, with all the keys together,
    and write what each returned under `row["ext"][layer]`."""
    keys = list(dict.fromkeys(key_of(row) for row in rows))
    run = layer_run(svc, st)
    for bound, enricher in st.layers.enrichers:
        if getattr(enricher, "scope", "both") not in _SCOPES[which]:
            continue
        data = await run.call(
            bound, f"enricher:{enricher.name}", "enricher", enricher.enrich, keys,
            default={}, check=as_enriched, with_context=True)
        for row in rows:
            payload = data.get(key_of(row))
            if payload:
                # Alongside what is already there (a channel's recall_score).
                row.setdefault("ext", {}).setdefault(bound.name, {}).update(payload)


async def enrich_seeds(svc: Any, st: Any) -> None:
    """Stage 3: the Enrichers of scope `seed` and `both`, over the seeds."""
    if not st.layers.enrichers:
        return
    await _enrich(svc, st, st.seed_infos, "seed")


async def enrich_candidates(svc: Any, st: Any) -> None:
    """Stage 6: the Enrichers of scope `candidate` and `both`, over the final
    pool — after the outside candidates were merged, so a candidate that
    arrived late still gets its data."""
    if not st.layers.enrichers:
        return
    await _enrich(svc, st, st.candidates, "candidate")


def row_facts(ext: Optional[Mapping[str, Mapping[str, Any]]],
              scoring_inputs: FrozenSet[Tuple[str, str]]) -> Dict[str, Dict[str, Any]]:
    """What of a candidate's `ext` goes on its result row: everything but the
    keys a FeatureProvider reads."""
    facts = {layer: {k: v for k, v in data.items() if (layer, k) not in scoring_inputs}
             for layer, data in (ext or {}).items()}
    return {layer: data for layer, data in facts.items() if data}


# --- stage 7: the FeatureProviders ------------------------------------------

def seed_entity(seed: dict) -> Entity:
    """A seed as the layers see it: its row, and what the Enrichers wrote."""
    return Entity(key=key_of(seed), info=seed, ext=seed.get("ext") or {})


def cand_entity(cand: dict) -> Entity:
    return Entity(key=key_of(cand), info=cand, ext=cand.get("ext") or {}, via=cand.get("via"))


def _has_inputs(bound_provider: Any, entities: List[Entity]) -> bool:
    """Whether any entity carries a key the provider `requires`. When an
    Enricher failed, none does — and the provider is not called at all:
    its features score 0, which is what it would compute from nothing."""
    requires = getattr(bound_provider.provider, "requires", ())
    if not requires:
        return True
    layer = bound_provider.bound.name
    keys = [str(name).partition(".")[2] for name in requires]
    return any(key in (entity.ext.get(layer) or {}) for entity in entities for key in keys)


def _pair_inputs(st: Any, provider: Any) -> PairInputs:
    """What the engine already knows per pair. The core vectors cost one
    `feature_vector` call per pair, so they are built only for a provider
    that asked for them."""
    cands = st.candidates
    overview = [[st.seed_sim_by_seed.get(key_of(seed), {}).get(key_of(cand), 0.0)
                 for cand in cands] for seed in st.seed_infos]
    core = None
    if getattr(provider, "needs_core_vector", False):
        from .. import service as _svc

        core = []
        for si, seed in enumerate(st.seed_infos):
            row = []
            for ci, cand in enumerate(cands):
                genres = cand.get("genres", [])
                row.append(list(_svc.feature_vector(
                    cand, st.enriched.get(key_of(cand), {}), genres, seed, overview[si][ci])))
            core.append(row)
    return PairInputs(overview_sim=overview, core_vectors=core)


def _in_range(item: Any, spec: Any, where: str) -> float:
    """One feature value as the score can use it: a finite float inside the
    spec's declared range. NaN is 0; anything past `lo` or `hi` is clipped
    to it."""
    if isinstance(item, (bool, str, bytes)):
        raise LayerValueError(f"{where} is {item!r}, not a number")
    try:
        number = float(item)
    except (TypeError, ValueError):
        raise LayerValueError(f"{where} is {type(item).__name__}, not a number") from None
    if math.isnan(number):
        return 0.0
    return min(max(number, spec.lo), spec.hi)


def feature_matrix(value: Any, n_seeds: int, n_cands: int, bound_provider: Any) -> List[list]:
    """A provider's `compute_batch` output as plain floats of shape
    (seeds, candidates, specs), every value in range.

    A nested list or anything with `tolist` (an ndarray) is accepted. A
    wrong shape is a `LayerValueError` naming what came back and what was
    expected — and counts as a failure of the layer, so its features score
    0 for the whole request."""
    provider = bound_provider.provider
    specs = tuple(provider.specs)
    expected = (n_seeds, n_cands, len(specs))

    def shape_of(obj: Any) -> str:
        try:
            return f"({len(obj)}, …)"
        except TypeError:
            return type(obj).__name__

    if hasattr(value, "tolist"):  # an ndarray, without importing numpy here
        value = value.tolist()
    where = f"{bound_provider.bound.name} compute_batch"
    if not isinstance(value, (list, tuple)) or len(value) != n_seeds:
        raise LayerValueError(f"{where} returned {shape_of(value)}, expected {expected}")
    out: List[list] = []
    for si, row in enumerate(value):
        if not isinstance(row, (list, tuple)) or len(row) != n_cands:
            raise LayerValueError(
                f"{where} returned {len(value)} rows but row {si} has {shape_of(row)},"
                f" expected {n_cands} candidates")
        cells = []
        for ci, cell in enumerate(row):
            if not isinstance(cell, (list, tuple)) or len(cell) != len(specs):
                got = len(cell) if isinstance(cell, (list, tuple)) else type(cell).__name__
                raise LayerValueError(
                    f"{where} returned {got} values at [{si}][{ci}], expected {len(specs)}")
            cells.append([_in_range(item, spec, f"{where}[{si}][{ci}][{j}]")
                          for j, (item, spec) in enumerate(zip(cell, specs))])
        out.append(cells)
    return out


async def _provider_matrix(run: Any, bound_provider: Any, seeds: List[Entity],
                           cands: List[Entity], st: Any,
                           skip_zero: bool = True) -> Optional[List[list]]:
    """One provider's `compute_batch` over the whole matrix, checked and in
    range — or None when it was not called because it has no input or no
    weight, or when it failed, missed its shape or was skipped."""
    space = st.layers.feature_space
    weights = space.ext_weights[bound_provider.offset:bound_provider.offset
                                + bound_provider.width]
    if skip_zero and not any(weights):
        return None
    if not _has_inputs(bound_provider, seeds + cands):
        return None
    provider = bound_provider.provider
    return await run.call_sync(
        bound_provider.bound, "features", "features", provider.compute_batch,
        seeds, cands, _pair_inputs(st, provider), default=None,
        check=lambda value, bp=bound_provider: feature_matrix(
            value, len(seeds), len(cands), bp),
        offload=bool(getattr(provider, "offload", False)))


async def compute_features(svc: Any, st: Any) -> None:
    """Stage 7, before the core loop: every FeatureProvider over the whole
    (seeds × candidates) matrix at once, and what it all adds to each
    pair's score — `st.ext_scores`, shape (seeds, candidates).

    Nothing runs when the registry has no layer feature, or when every
    extension weight is 0: the sum is 0 whatever the features are. A
    provider whose `requires` no entity carries is not called. A provider
    that fails or misses its shape contributes 0, and neither does one
    whose every weight is 0: it cannot move a score, and a failure of its
    would mark answers degraded for nothing. The genre gate is applied
    here, once per pair: a pair it rejects gets no extension."""
    space = st.layers.feature_space
    if space.empty or not any(space.ext_weights):
        return
    if not st.seed_infos or not st.candidates:
        return
    seeds = [seed_entity(seed) for seed in st.seed_infos]
    cands = [cand_entity(cand) for cand in st.candidates]
    run = layer_run(svc, st)
    totals = [[0.0] * len(cands) for _ in seeds]
    computed = False
    for bound_provider in space.providers:
        matrix = await _provider_matrix(run, bound_provider, seeds, cands, st)
        if matrix is None:
            continue
        computed = True
        weights = space.ext_weights[bound_provider.offset:bound_provider.offset
                                     + bound_provider.width]
        for si, row in enumerate(matrix):
            totals_row = totals[si]
            for ci, cell in enumerate(row):
                totals_row[ci] += sum(map(mul, weights, cell))
    if not computed:
        return
    # The genre gate, once, in Python — the condition the core scorer
    # returns 0.0 on, kept apart so "failed the gate" is not "scored 0".
    # (A call-time import: that module imports this one.)
    from ..similar.score import gate_passes

    genre_sets = [set(cand["genres"]) if cand.get("genres") else None for cand in st.candidates]
    for si, seed in enumerate(st.seed_infos):
        for ci, cand in enumerate(st.candidates):
            if totals[si][ci] and not gate_passes(seed, cand, genre_sets[ci]):
                totals[si][ci] = 0.0
    st.ext_scores = totals


# --- for the explain tools ------------------------------------------------------

async def explain_vectors(svc: Any, st: Any, skip_zero: bool = False) -> Optional[List[list]]:
    """The extension vector of every pair — (seeds, candidates, features) —
    for the explain tools: what stage 7 weighs, before it is weighed.

    Every provider runs once over the whole matrix as in stage 7, under
    its budget. Unlike stage 7 a feature is computed whatever its weight,
    since a layer at weight 0 is there to be explained; `skip_zero` is
    for the why on the request path, where a zero is never among the
    picks. A provider whose `requires` no entity carries is not called;
    one that fails or misses its shape leaves zeros. None when the
    registry has no layer feature. The genre gate is not applied here —
    the caller says whether the pair passed it."""
    space = st.layers.feature_space
    if space.empty or not st.seed_infos or not st.candidates:
        return None
    seeds = [seed_entity(seed) for seed in st.seed_infos]
    cands = [cand_entity(cand) for cand in st.candidates]
    run = layer_run(svc, st)
    vectors = [[[0.0] * len(space.ext_names) for _ in cands] for _ in seeds]
    for bound_provider in space.providers:
        matrix = await _provider_matrix(run, bound_provider, seeds, cands, st,
                                        skip_zero=skip_zero)
        if matrix is None:
            continue
        at = slice(bound_provider.offset, bound_provider.offset + bound_provider.width)
        for si, row in enumerate(matrix):
            for ci, cell in enumerate(row):
                vectors[si][ci][at] = cell
    return vectors


def _as_text(value: Any) -> Optional[str]:
    if value is None:
        return None
    if not isinstance(value, str):
        raise LayerValueError(f"describe returned {type(value).__name__}, not text")
    return value.strip() or None


async def describe(svc: Any, st: Any, owner: Any, seed: dict, cand: dict,
                   spec: Any) -> Optional[str]:
    """What the layer that owns a feature says of it for one pair: its
    `describe(seed, cand, feature)`, a line for the why in place of the
    feature's label. None when the layer wrote none, said nothing, failed
    or was over its budget — the label stands."""
    hook = getattr(owner.layer, "describe", None)
    if hook is None or getattr(hook, "__func__", None) is LayerBase.describe:
        return None
    text = await layer_run(svc, st).call_sync(
        owner, f"describe:{spec.name}", "describe", hook,
        seed_entity(seed), cand_entity(cand), spec, default=None, check=_as_text)
    return text or None


# --- the cache (RFC §9) --------------------------------------------------------

#: How long a list computed while a layer failed or was skipped is cached
#: — the service's hour otherwise.
DEGRADED_CACHE_TTL = 60


async def cache_key(svc: Any, key: str) -> str:
    """The request's cache key with what the layers add on: a digest of
    each enabled layer's name, version, data token and settings, and the
    extension weights. A layer's build, an upgrade, a changed weight or
    config empties the cache of its results by itself. The key as it is
    when no layer is enabled."""
    registry = layers_of(svc)
    if registry.empty:
        return key
    part = await registry.tokens.value(svc.pool, registry.feature_space.ext_weights)
    return f"{key}:ly={part}"


def cache_ttl(svc: Any, st: Any) -> int:
    """How long a computed list is cached: the service's hour — unless a
    layer failed or was skipped while it was computed. That list lacks
    the layer, so it is kept a minute, and the problem never sticks in
    the cache for an hour."""
    run = getattr(st, "layer_run", None)
    if run is not None and run.degraded:
        return DEGRADED_CACHE_TTL
    return svc.CACHE_TTL


# --- an embedding space on a layer's own table ------------------------------

async def knn(svc: Any, seeds: List[dict], req: Any, limit: int,
              vote_floor: Optional[int] = None) -> Optional[List[Any]]:
    """Stage 4, the engine's KNN channel for a space on a layer's own
    table: one entry per seed — its rows, or the Exception its query
    failed with — as the channel's own fan-out leaves them. None when the
    request's space is the engine's own, and the channel runs unchanged."""
    space = req.emb_space
    if space is None or space.on_catalog:
        return None

    async def one(seed: dict) -> List[dict]:
        return await _spaces.knn(svc.pool, space, seed["id"], seed["media_type"], limit,
                                 req.allow_cross_media, vote_floor)

    return await asyncio.gather(*(one(seed) for seed in seeds),
                                return_exceptions=True)


async def pair_similarity(
        svc: Any, st: Any) -> Optional[Dict[MediaKey, Dict[MediaKey, float]]]:
    """Stage 6, the cosine of every (seed, candidate) pair for a space on
    a layer's own table. None when the request's space is the engine's
    own; `{}` when the query failed, as the engine's own answers then."""
    space = st.req.emb_space
    if space is None or space.on_catalog:
        return None
    seeds = [key_of(seed) for seed in st.seed_infos]
    cands = [key_of(cand) for cand in st.candidates]
    try:
        return await _spaces.pair_similarity(svc.pool, space, seeds, cands)
    except Exception as e:  # noqa: BLE001 — the cosine is off for this request, no more
        logger.debug(f"layers: space {space.name} cosine failed: {e!r}")
        return {}


# --- stage 4: the recall channels ------------------------------------------

def as_recalled(value: Any, n_seeds: int) -> List[List[Tuple[MediaKey, Optional[float]]]]:
    """A channel's answer as one list of `(key, score)` per seed, in the
    order of the seeds it was given.

    An item may be anything with a `key` and a `score` (the API's
    `Recalled`), a `(key, score)` pair, or a bare `(tmdb_id, media_type)`.
    A list per seed is the whole requirement: another count, or anything
    that is not a list, is a `LayerValueError` and the channel counts as
    a failure of shape."""
    if not isinstance(value, (list, tuple)) or len(value) != n_seeds:
        got = f"{len(value)} lists" if isinstance(value, (list, tuple)) else type(value).__name__
        raise LayerValueError(
            f"a recall channel must return one list per seed ({n_seeds}), got {got}")
    out: List[List[Tuple[MediaKey, Optional[float]]]] = []
    for si, rows in enumerate(value):
        if not isinstance(rows, (list, tuple)):
            raise LayerValueError(
                f"a recall channel's list for seed {si} is {type(rows).__name__}, not a list")
        items: List[Tuple[MediaKey, Optional[float]]] = []
        for row in rows:
            key: Any = getattr(row, "key", _UNSET)
            score: Any = getattr(row, "score", None)
            if key is _UNSET:
                if isinstance(row, (tuple, list)) and len(row) == 2 \
                        and isinstance(row[0], (tuple, list)):
                    key, score = row
                else:
                    key, score = row, None
            try:
                pair: MediaKey = (int(key[0]), str(key[1]))
            except (TypeError, IndexError, ValueError):
                raise LayerValueError(
                    f"a recall channel returned {row!r}: not a (tmdb_id, media_type)"
                    " key, nor a score for one") from None
            if score is not None:
                try:
                    score = float(score)
                except (TypeError, ValueError):
                    raise LayerValueError(
                        f"a recall channel returned the score {score!r} for {pair},"
                        " which is not a number") from None
                if not math.isfinite(score):
                    raise LayerValueError(
                        f"a recall channel returned the score {score} for {pair},"
                        " which is not finite")
            items.append((pair, score))
        out.append(items)
    return out


async def _recall_channels(svc: Any, st: Any) -> None:
    """Every layer channel at once, each under its own budget, then one
    query to complete the rows of everything they recalled."""
    seeds = [seed_entity(seed) for seed in st.seed_infos]
    seed_keys = {entity.key for entity in seeds}
    run = layer_run(svc, st)
    channels = st.layers.channels
    answers = await asyncio.gather(*(
        run.call(bound, f"channel:{channel.name}", "channel", channel.recall, seeds,
                 default=None, check=lambda value: as_recalled(value, len(seeds)),
                 with_context=True)
        for bound, channel in channels))

    # The merge order: the channel's own `order`, then the registry's.
    order = sorted(range(len(channels)),
                   key=lambda i: (getattr(channels[i][1], "order", MIN_CHANNEL_ORDER), i))
    picked = []  # ((bound, channel), one list of (key, score) per seed)
    for i in order:
        if answers[i] is None:
            continue
        bound, channel = channels[i]
        cap = getattr(channel, "max_per_seed", DEFAULT_MAX_PER_SEED) or DEFAULT_MAX_PER_SEED
        per_seed = [[(key, score) for key, score in row[:int(cap)] if key not in seed_keys]
                    for row in answers[i]]
        picked.append(((bound, channel), per_seed))
    if not picked:
        return

    keys = list(dict.fromkeys(
        key for _, per_seed in picked for row in per_seed for key, _ in row))
    try:
        rows = await _queries.hydrate_candidates(svc.pool, keys)
    except Exception as e:  # noqa: BLE001 — the engine's own query; the rest goes on
        logger.debug(f"layers: completing the recalled candidates failed: {e!r}")
        return
    catalog = {(row["id"], row.get("media_type") or "movie"): row for row in rows}

    for (bound, channel), per_seed in picked:
        # One row per key for this channel, with the best score any seed gave it.
        best: Dict[MediaKey, Optional[float]] = {}
        for items in per_seed:
            for key, score in items:
                if key not in best or (score is not None
                                       and (best[key] is None or score > best[key])):
                    best[key] = score
        exempt = bool(getattr(channel, "gate_exempt", False))
        built: Dict[MediaKey, dict] = {}
        for key, score in best.items():
            base = catalog.get(key)
            if base is None:
                continue  # not in the catalog: dropped
            full = dict(base)
            if exempt:
                # A prefix the core's "tmdb" / "director" / "writer" cannot collide with.
                full["via"] = f"ext:{bound.name}.{channel.name}"
            if score is not None:
                full["ext"] = {bound.name: {"recall_score": score}}
            built[key] = full
        st.layer_channel_names += (f"{bound.name}.{channel.name}",)
        st.layer_channel_rows.append(
            [[built[key] for key, _ in row if key in built] for row in per_seed])


async def recall(svc: Any, st: Any) -> None:
    """Stage 4: the four core channels — and the layers', in parallel with
    them — then the merge, core rows first. With no layer channel this is
    the core's recall and nothing more."""
    if not st.layers.channels:
        await recall_pool(svc, st)
        assemble_pool(st)
        return
    await asyncio.gather(recall_pool(svc, st), _recall_channels(svc, st))
    st.channel_names += st.layer_channel_names
    st.channel_rows += st.layer_channel_rows
    assemble_pool(st)
    # Which pool rows the layers brought — by object, since the merge keeps
    # the first row it sees for a title, and that is the core's when both had it.
    origin = {id(row): name
              for name, per_seed in zip(st.layer_channel_names, st.layer_channel_rows)
              for rows in per_seed for row in rows}
    intake: Dict[str, List[dict]] = {name: [] for name in st.layer_channel_names}
    for row in st.candidates:
        name = origin.get(id(row))
        if name is not None:
            intake[name].append(row)
    st.layer_intake = intake


def reserve_intake(st: Any, pool: List[dict]) -> None:
    """Stage 5, after the core's own selection: each layer channel's rows
    take up to `RECALL_RESERVE` seats, in the channel's order — rows
    that survived the session filters (`pool`), that the selection did
    not already keep, and that pass the rating floor. A channel that is
    not `gate_exempt` also passes the genre gate here: a row the scorer
    would answer 0 takes a seat for nothing."""
    if not st.layer_intake:
        return
    exempt = {f"{bound.name}.{channel.name}" for bound, channel in st.layers.channels
              if getattr(channel, "gate_exempt", False)}
    seed_genres = {genre for seed in st.seed_infos for genre in seed.get("genres") or ()}
    kept = {key_of(row) for row in st.candidates}
    survivors = {key_of(row): row for row in pool}
    for name, rows in st.layer_intake.items():
        gated = name not in exempt
        seats = RECALL_RESERVE
        for row in rows:
            if seats <= 0:
                break
            key = key_of(row)
            if key in kept or key not in survivors:
                continue
            if (row.get("vote_average") or 0) < RECALL_RATING_FLOOR:
                continue
            genres = row.get("genres") or ()
            if gated and seed_genres and genres and not (seed_genres & set(genres)):
                continue
            st.candidates.append(survivors[key])
            kept.add(key)
            seats -= 1


# --- stage 8 and stage 9: the rerankers ---------------------------------------

def as_reranked(value: Any, handed: List[dict]) -> List[dict]:
    """A Reranker's answer as the list that replaces the rows it was
    handed.

    None means the rows as it left them (edited in place). A row may
    move, be re-scored or be dropped; nothing else — a row that was not
    handed, a row twice over, or a score that is not a finite number is
    a `LayerValueError`, and the list stays as it was."""
    rows = handed if value is None else value
    if not isinstance(rows, (list, tuple)):
        raise LayerValueError(
            "a reranker must return a list of the rows it was handed, got"
            f" {type(rows).__name__}")
    # A row is its (tmdb_id, media_type): a movie and a series that share
    # a TMDB id are two rows.
    keys = {_result_key(row) for row in handed}
    seen: Set[Any] = set()
    for row in rows:
        if not isinstance(row, Mapping):
            raise LayerValueError(f"a reranker returned {row!r}: not a row")
        cid = row.get("tmdb_id")
        key = _result_key(row)
        if key not in keys:
            raise LayerValueError(
                f"a reranker returned tmdb_id {cid!r} ({key[1]}),"
                " which is not a row it was handed")
        if key in seen:
            raise LayerValueError(f"a reranker returned tmdb_id {cid!r} ({key[1]}) twice")
        seen.add(key)
        score = row.get("score")
        if isinstance(score, bool) or not isinstance(score, (int, float)) \
                or not math.isfinite(score):
            raise LayerValueError(
                f"a reranker left tmdb_id {cid} with the score {score!r},"
                " which is not a finite number")
    return list(rows)


async def _rerank_one(run: Any, rows: List[dict], bound: Any, reranker: Any) -> List[dict]:
    """One Reranker over `rows`. It works on copies and the list it
    returns replaces them; when there is nothing to rank, it fails, is
    skipped or answers in a wrong shape, `rows` is what comes back."""
    if not rows:
        return rows
    handed = [dict(row) for row in rows]
    back = await run.call_sync(
        bound, f"reranker:{reranker.name}", "reranker", reranker.rerank, handed,
        default=None, check=lambda value: as_reranked(value, handed),
        offload=bool(getattr(reranker, "offload", False)), with_context=True)
    return rows if back is None else back


async def rerank(svc: Any, st: Any) -> None:
    """Stage 8: the engine's four steps — with the layers' `pre_cache`
    rerankers among them by `order`, when there are any. One that
    `replaces` an engine step runs in its place. With no layer reranker
    this is the core's rerank and nothing more."""
    pre = st.layers.rerankers_pre
    if not pre:
        _similar_rerank.rerank(st)
        return
    core = _similar_rerank.core_steps(st)
    orders = {name: order for order, name, _ in core}
    replaced = {getattr(r, "replaces", None) for _, r in pre}
    # (order, rank, engine step, layer reranker): equal orders keep the
    # engine's step first, then the layers' in the registry's order.
    plan: List[Tuple[int, int, Any, Any]] = []
    for order, name, step in core:
        if name not in replaced:
            plan.append((order, len(plan), step, None))
    for bound, reranker in pre:
        target = getattr(reranker, "replaces", None)
        order = orders[target] if target else getattr(reranker, "order", 0)
        plan.append((order, len(plan), None, (bound, reranker)))
    plan.sort(key=lambda item: item[:2])
    run = layer_run(svc, st)
    for _, _, step, layer in plan:
        if layer is None:
            step()
        else:
            st.results = await _rerank_one(run, st.results, *layer)


async def rerank_after_cache(svc: Any, req: Any, rows: List[dict],
                             run: Any = None) -> List[dict]:
    """Stage 9, before the limit is applied: the layers' `post_cache`
    rerankers by `order` — on a cache hit exactly as on a fresh compute,
    since what they do is never stored."""
    registry = layers_of(svc)
    if not registry.rerankers_post or not rows:
        return rows
    if run is None:  # a cache hit: no request state was ever built
        run = registry.runtime.run(svc.pool, req, None)
    for bound, reranker in registry.rerankers_post:
        rows = await _rerank_one(run, rows, bound, reranker)
    return rows


_UNSET = object()
