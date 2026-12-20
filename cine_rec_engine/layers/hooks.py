"""How the pipeline calls the layers.

One function per extension point. Each returns at once when the registry
has nothing of its kind, so a deployment without layers pays one attribute
read per stage — and the stages themselves (`similar/`) stay free of layer
detail: each has a single line that calls into here.

The order is the RFC's: seed Enrichers in stage 3, candidate Enrichers
over the final pool in stage 6, and the FeatureProviders in stage 7. The
layer recall channels (stage 4) and the Rerankers (stages 8 and 9) join
in the steps that follow.

Every hook runs through the runtime (`layers.runtime.LayerRun`): under a
budget, behind a breaker, and a failure costs only the layer.
"""

from __future__ import annotations

import math
from operator import mul
from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Tuple

from .api import Entity, MediaKey, PairInputs
from .runtime import LayerValueError, json_safe

__all__ = [
    "compute_features",
    "enrich_candidates",
    "enrich_seeds",
    "feature_matrix",
    "layer_run",
]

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
                row.setdefault("ext", {})[bound.name] = payload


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
    overview = [[st.seed_sim_by_seed.get(seed["id"], {}).get(cand["id"], 0.0)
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
                    cand, st.enriched.get(cand["id"], {}), genres, seed, overview[si][ci])))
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


async def compute_features(svc: Any, st: Any) -> None:
    """Stage 7, before the core loop: every FeatureProvider over the whole
    (seeds × candidates) matrix at once, and what it all adds to each
    pair's score — `st.ext_scores`, shape (seeds, candidates).

    Nothing runs when the registry has no layer feature, or when every
    extension weight is 0: the sum is 0 whatever the features are. A
    provider whose `requires` no entity carries is not called. A provider
    that fails or misses its shape contributes 0. The genre gate is
    applied here, once per pair: a pair it rejects gets no extension."""
    space = st.layers.feature_space
    if space.empty or not any(space.ext_weights):
        return
    if not st.seed_infos or not st.candidates:
        return
    seeds = [seed_entity(seed) for seed in st.seed_infos]
    cands = [cand_entity(cand) for cand in st.candidates]
    entities = seeds + cands
    run = layer_run(svc, st)
    totals = [[0.0] * len(cands) for _ in seeds]
    computed = False
    for bound_provider in space.providers:
        if not _has_inputs(bound_provider, entities):
            continue
        provider = bound_provider.provider
        matrix = await run.call_sync(
            bound_provider.bound, "features", "features", provider.compute_batch,
            seeds, cands, _pair_inputs(st, provider), default=None,
            check=lambda value, bp=bound_provider: feature_matrix(
                value, len(seeds), len(cands), bp),
            offload=bool(getattr(provider, "offload", False)))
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
