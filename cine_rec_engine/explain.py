"""WHY rendering — human/machine-readable reasons for one score.

Everything that turns a feature vector into explanations. Pure
published-weights arithmetic only — exposes nothing beyond weights.json.

`explain_results` re-derives the vector post-hoc against the FIRST
seed only — an approximation by design (same as the /for-user path).

With layers enabled the vector is the core's followed by the
extension's (docs/rfc-layers.md §6). The names, the labels and the
"boring" list come from the registry's `FeatureSpace`, and the
extension is computed here, for these pairs, by the layers' own
Enrichers and FeatureProviders — as the pipeline computes it. Two
differences, both for the reader: a layer at weight 0 is computed when
a pair is asked about (`cine-rec layers explain`), and skipped where a
zero could never be among the picks (the why of a result list).
"""

from __future__ import annotations

from typing import Any, Dict, FrozenSet, List, Mapping, NamedTuple, Optional, Sequence, Tuple

from loguru import logger

from .media_keys import media_key, result_key
from .queries import enrich_candidates_batch  # noqa: F401 — importable from here
from .queries import enrich_by_key, get_movie_info_batch

FEATURE_LABELS = {
    "cosine_sim": "plot similarity",
    "keyword_sim": "shared keywords",
    "cast_sim": "shared cast",
    "director_match": "same director",
    "director_channel": "director recall",
    "writer_match": "same writer",
    "composer_match": "same composer",
    "dp_match": "same cinematographer",
    "tmdb_rec_decay": "TMDB behavior graph",
    "shared_collection": "same saga",
    "shared_network": "same network",
    "style_match": "same style tags",
    "company_sim": "same studio",
    "genre_priority_sum": "genre overlap",
    "tone_compatibility": "same tone",
    "narrative_match": "same narrative structure",
    "emotional_arc_match": "same emotional arc",
    "pacing_match": "same pacing",
    "audience_compatibility": "same audience",
}
# near-constant features: they fire on ~everything, so they explain a
# score but not a CHOICE — hidden from the why by default
_BORING_FEATURES = frozenset({
    "audience_compatibility", "tone_compatibility", "rating_bonus",
    "votes_gt15k", "low_votes_high_rating", "year_le5", "year_le10",
    "heuristic_score",
})


def _in_force(space: Any = None) -> Tuple[Tuple[str, ...], Mapping[str, str], FrozenSet[str]]:
    """The features in force — their names, their labels and the boring
    ones: the space's, or the core's alone when no space is given."""
    if space is None:
        from . import service as _svc
        return tuple(_svc.FEATURE_NAMES), FEATURE_LABELS, _BORING_FEATURES
    return space.names, space.labels, space.boring


def weights_of(space: Any = None) -> Dict[str, float]:
    """Every feature's weight by name: the core's as `ACTIVE_WEIGHTS` has
    them now, and — for a registry's space — the extension's."""
    from . import service as _svc

    weights = dict(_svc.ACTIVE_WEIGHTS)
    if space is not None:
        weights.update(zip(space.ext_names, space.ext_weights))
    return weights


def _picks(vec: Sequence[float], weights: Mapping[str, float], top: int,
           space: Any = None) -> List[Tuple[str, float]]:
    """The features that set this score apart, most first: (name,
    weight × value). Only distinctive ones — an empty answer is honest,
    "nothing set this apart" — never a fallback to features that fire on
    all candidates anyway."""
    names, _labels, boring = _in_force(space)
    contrib = sorted(
        ((weights.get(name, 0.0) * val, name) for name, val in zip(names, vec)),
        reverse=True,
    )
    return [(name, score) for score, name in contrib
            if score > 0 and name not in boring][:top]


def explain_features(vec, weights, top=3, with_weights=False, space=None):
    """Human-readable WHY for one (seed, candidate) score (pure).

    Maps the feature vector to its top contributing features, skipping
    near-constant ones by default (they score everything equally).
    with_weights=True returns (label, contribution) tuples — the demo
    shows the weight×feature number next to each reason.

    `space` — a `FeatureSpace` — says which features the vector holds:
    without it the core's 28, as ever; with a registry's, the core's
    followed by the layers'. The labels and the boring list come from it.
    """
    # FEATURE_NAMES/feature_vector/ACTIVE_WEIGHTS live in service.py and
    # are REBINDABLE (the Rust scoring ext swaps them post-install), so
    # they are read through the module at CALL time — a module-level
    # import here would both cycle (service imports this module) and
    # freeze the pre-install pure-Python binding.
    _names, labels, _boring = _in_force(space)
    picked = [(labels.get(name, name), score)
              for name, score in _picks(vec, weights, top, space)]
    if with_weights:
        return picked
    return [label for label, _score in picked]


def explain_contributions(vec, weights, top=3, space=None):
    """Machine-readable WHY: {feature name: weight×value} for the same
    top non-boring picks explain_features labels — the numbers the
    label-only path computes and drops. A layer's feature is keyed by
    its full name, "<layer>.<name>". Pure published-weights arithmetic:
    exposes nothing beyond weights.json."""
    return {name: round(score, 4) for name, score in _picks(vec, weights, top, space)}


async def seed_info_for(pool, seed: tuple):
    """Full info dict for one (id, media_type) seed (why rendering).

    Looked up as the seed says — a movie and a series can share an id —
    and, when the catalog has no such title, as whatever it has under
    that id."""
    try:
        media = seed[1] if len(seed) > 1 else None
        info = await get_movie_info_batch(pool, [seed[0]], media)
        if not info and media:
            info = await get_movie_info_batch(pool, [seed[0]])
        if info and seed[0] in info:
            row = dict(info[seed[0]])
            row.setdefault("id", seed[0])
            row.setdefault("media_type", media or "movie")
            return row
    except Exception as e:
        logger.debug(f"seed info fetch failed for {seed}: {e}")
    return None


class _LayerPart:
    """The layers' share of one explain call: one state for all its pairs,
    as one request's would be — the Enrichers run over the seed and the
    candidates once, and every provider once over the matrix."""

    def __init__(self, pool: Any, registry: Any, seed: dict, cands: List[dict]) -> None:
        from types import SimpleNamespace

        from .similar.resolve import resolve_request
        from .similar.state import SimilarState

        self.space = registry.feature_space
        self.seed = seed
        self.cands = cands
        self.st = SimilarState(
            req=resolve_request([(seed["id"], seed.get("media_type") or "movie")],
                                layers=registry),
            layers=registry)
        self.st.seed_infos = [seed]
        self.st.candidates = cands
        self.st.enriched = {media_key(cand): cand for cand in cands}
        self.svc = SimpleNamespace(pool=pool, layers=registry)

    async def vectors(self, skip_zero: bool) -> Optional[List[list]]:
        """The extension vector of (seed, candidate) for every candidate,
        before the genre gate — or None when the registry has no layer
        feature."""
        from .layers import hooks as _hooks

        await _hooks.enrich_seeds(self.svc, self.st)
        await _hooks.enrich_candidates(self.svc, self.st)
        return await _hooks.explain_vectors(self.svc, self.st, skip_zero=skip_zero)

    def owner_of(self, index: int) -> Tuple[Any, Any]:
        """The layer that fills extension feature `index`, and that
        feature's spec."""
        for bound_provider in self.space.providers:
            if bound_provider.offset <= index < bound_provider.offset + bound_provider.width:
                return (bound_provider.bound,
                        tuple(bound_provider.provider.specs)[index - bound_provider.offset])
        raise IndexError(index)

    async def text(self, index: int, cand_index: int) -> Optional[str]:
        """The line the feature's layer wrote for this pair, if it wrote
        one (`Layer.describe`). A line for the why is the last thing that
        may fail a request: any failure leaves the label."""
        from .layers import hooks as _hooks

        try:
            owner, spec = self.owner_of(index)
            return await _hooks.describe(self.svc, self.st, owner, self.seed,
                                         self.cands[cand_index], spec)
        except Exception as e:  # noqa: BLE001 — said above
            logger.debug(f"explain: a layer's describe failed: {e}")
            return None


class _Pair(NamedTuple):
    vector: List[float]  # the core's features, then the extension's as they entered the score
    ext: Optional[List[float]]  # the extension as computed, before the gate
    gate: Optional[bool]  # whether the genre gate let the pair through; None: no layer feature


async def _vectors(pool: Any, registry: Any, seed: dict, cands: List[dict],
                   skip_zero: bool) -> Tuple[List[_Pair], Optional[_LayerPart]]:
    """The full vector of (seed, candidate) for every candidate. The
    layers' part is additive: when it fails, the vectors are the core's
    alone and the answer still stands."""
    from . import service as _svc
    from .similar.score import gate_passes

    core = [list(_svc.feature_vector(cand, cand, cand.get("genres", []), seed)) for cand in cands]
    part: Optional[_LayerPart] = None
    ext: Optional[List[list]] = None
    if not registry.feature_space.empty:
        try:
            part = _LayerPart(pool, registry, seed, cands)
            ext = await part.vectors(skip_zero)
        except Exception as e:  # noqa: BLE001 — the layers' part; the core's is still an answer
            logger.debug(f"explain: the layers' part failed for seed {seed.get('id')}: {e}")
            part, ext = None, None
    pairs: List[_Pair] = []
    for ci, cand in enumerate(cands):
        vector, raw, gate = core[ci], None, None
        if ext is not None:
            raw = ext[0][ci]
            gate = gate_passes(seed, cand, set(cand["genres"]) if cand.get("genres") else None)
            # The score takes the gate's answer, and so does the why.
            vector = core[ci] + (list(raw) if gate else [0.0] * len(raw))
        pairs.append(_Pair(vector, raw, gate))
    return pairs, part


def _registry(layers: Any = None) -> Any:
    from .layers.registry import LayerRegistry

    return LayerRegistry.EMPTY if layers is None else layers


async def explain_results(pool, results: list, seed: tuple, layers: Any = None) -> dict:
    """{"why": labels, "why_scores": {feature: contribution}} for an
    already-computed result list against ONE (id, media_type[, w])
    seed.

    `layers` is the service's registry. Given one, its layers' Enrichers
    run over the seed and the results and what its providers compute for
    each pair follows the core's 28 in the vector — so a layer's feature
    is among the reasons, under its full name, and a line its layer
    wrote (`describe`) stands in for the label. Without one, the core
    alone, as ever."""
    empty: dict = {"why": {}, "why_scores": {}}
    if not results:
        return empty
    try:
        # Scoped by media type, as the pipeline's own enrichment is: a
        # movie and a series sharing an id must not read each other's crew.
        enriched = await enrich_by_key(pool, [result_key(r) for r in results])
        top_seed = await seed_info_for(pool, seed)
        if not top_seed:
            return empty
    except Exception as e:
        logger.debug(f"explain enrichment failed for seed {seed}: {e}")
        return empty
    cands: List[dict] = []
    for r in results:
        cand = dict(enriched.get(result_key(r), {}))
        cand.setdefault("id", r["tmdb_id"])
        for k, v in r.items():
            cand.setdefault(k, v)
        cands.append(cand)
    registry = _registry(layers)
    # see explain_features: read the REBINDABLE service attributes at
    # call time (ACTIVE_WEIGHTS reload-sensitive, feature_vector may be
    # the Rust ext)
    space = None if layers is None else layers.feature_space
    weights = weights_of(space)
    _names, labels, _boring = _in_force(space)
    ext_index = {name: j for j, name in enumerate(space.ext_names)} if space is not None else {}
    pairs, part = await _vectors(pool, registry, top_seed, cands, skip_zero=True)
    why: dict = {}
    why_scores: dict = {}
    for ci, (r, pair) in enumerate(zip(results, pairs)):
        picked = _picks(pair.vector, weights, 3, space)
        lines = []
        for name, _score in picked:
            line = labels.get(name, name)
            if part is not None and name in ext_index:
                line = await part.text(ext_index[name], ci) or line
            lines.append(line)
        key = str(r["tmdb_id"])
        why[key] = lines
        why_scores[key] = {name: round(score, 4) for name, score in picked}
    return {"why": why, "why_scores": why_scores}


async def explain_pair(pool, seed: tuple, cand: tuple, layers: Any = None) -> Optional[dict]:
    """One pair, feature by feature, for `cine-rec layers explain`.

    The two titles as the catalog has them, whether the genre gate let
    the pair through, what the core's features add up to and what the
    layers' do, and every feature — the core's 28, then the extension's —
    with its value, weight and contribution, the largest first. A layer
    at weight 0 is computed and shown like any other: this is where it
    is looked at. None when the catalog has no such seed or candidate."""
    seeds = await get_movie_info_batch(pool, [seed[0]], seed[1] if len(seed) > 1 else None)
    found = await get_movie_info_batch(pool, [cand[0]], cand[1] if len(cand) > 1 else None)
    if seed[0] not in seeds or cand[0] not in found:
        return None
    top_seed = dict(seeds[seed[0]])
    top_seed.setdefault("id", seed[0])
    top_seed.setdefault("media_type", seed[1] if len(seed) > 1 else "movie")
    media = cand[1] if len(cand) > 1 else "movie"
    # The candidate as a result row the pipeline would explain: the
    # catalog's enrichment first, the list's own fields after it.
    row = dict((await enrich_by_key(pool, [(cand[0], media)])).get((cand[0], media), {}))
    row.setdefault("id", cand[0])
    row.setdefault("tmdb_id", cand[0])
    for key in ("media_type", "title", "genres", "rating", "poster_path"):
        if key in found[cand[0]]:
            row.setdefault(key, found[cand[0]][key])

    registry = _registry(layers)
    space = None if layers is None else layers.feature_space
    (pair,), part = await _vectors(pool, registry, top_seed, [row], skip_zero=False)
    _names, labels, _boring = _in_force(space)
    weights = weights_of(space)
    core_n = len(_names) if space is None else len(space.core_names)
    features: List[dict] = []
    for j, (name, value) in enumerate(zip(_names, pair.vector)):
        weight = weights.get(name, 0.0)
        features.append({
            "name": name, "layer": None, "label": labels.get(name, name),
            "value": round(value, 6), "weight": round(weight, 6),
            "contribution": round(weight * value, 6),
        })
    if part is not None and pair.ext is not None:
        for j, name in enumerate(part.space.ext_names):
            feature = features[core_n + j]
            feature["layer"] = part.owner_of(j)[0].name
            feature["text"] = await part.text(j, 0)
            # What it computed, as computed; what it adds is the gate's to say.
            feature["value"] = round(pair.ext[j], 6)
            feature["gated"] = pair.gate is False and pair.ext[j] != 0
    core_sum = round(sum(f["contribution"] for f in features if f["layer"] is None), 6)
    ext_sum = round(sum(f["contribution"] for f in features if f["layer"] is not None), 6)
    features.sort(key=lambda feature: -feature["contribution"])
    return {
        "seed": {"id": seed[0], "media_type": top_seed.get("media_type"),
                 "title": top_seed.get("title")},
        "candidate": {"id": cand[0], "media_type": row.get("media_type"),
                      "title": row.get("title")},
        "genre_gate": None if pair.gate is None else ("pass" if pair.gate else "fail"),
        "score": {"core": core_sum, "extension": ext_sum},
        "features": features,
        "layers": {bound.name: bound.version for bound in registry.layers},
    }


def format_pair(report: dict, everything: bool = False) -> str:
    """`cine-rec layers explain`'s table: the two titles, the verdicts, and
    every feature with what it adds — the core's that add nothing left
    out unless `everything`."""
    seed, cand = report["seed"], report["candidate"]
    lines = [
        f"seed        {seed['id']} ({seed['media_type']}): {seed.get('title')}",
        f"candidate   {cand['id']} ({cand['media_type']}): {cand.get('title')}",
    ]
    if report["genre_gate"] is not None:
        lines.append(f"genre gate  {report['genre_gate']}")
    score = report["score"]
    lines.append(f"score       core {score['core']:.6f} + extension {score['extension']:.6f}")
    lines.append("layers      " + (", ".join(f"{name} {version}"
                                             for name, version in report["layers"].items())
                                   or "none enabled"))
    lines += ["", f"{'feature':<30} {'label':<34} {'value':>9} {'weight':>8} {'adds':>9}"]
    for feature in report["features"]:
        if not everything and feature["layer"] is None and not feature["contribution"]:
            continue
        lines.append(f"{feature['name']:<30} {feature['label']:<34} {feature['value']:>9.4f}"
                     f" {feature['weight']:>8.4f} {feature['contribution']:>9.4f}")
        if feature.get("text"):
            lines.append(f"  {feature['text']}")
        if feature.get("gated"):
            lines.append("  (computed, and the genre gate refused the pair: adds 0)")
    return "\n".join(lines)
