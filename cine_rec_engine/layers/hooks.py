"""How the pipeline calls the layers.

One function per extension point. Each returns at once when the registry
has nothing of its kind, so a deployment without layers pays one attribute
read per stage — and the stages themselves (`similar/`) stay free of layer
detail: each has a single line that calls into here.

The order is the RFC's: seed Enrichers in stage 3, candidate Enrichers
over the final pool in stage 6, then — added one step at a time — the
layer recall channels in stage 4, the FeatureProviders in stage 7 and the
Rerankers in stages 8 and 9.

Every hook runs through the runtime (`layers.runtime.LayerRun`): under a
budget, behind a breaker, and a failure costs only the layer.
"""

from __future__ import annotations

from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Tuple

from .api import MediaKey
from .runtime import LayerValueError, json_safe

__all__ = ["enrich_candidates", "enrich_seeds", "layer_run"]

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
