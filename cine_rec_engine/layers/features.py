"""The feature space: the 28 core features plus what the enabled layers add.

The core does not move. `FEATURE_NAMES`, `HEURISTIC_WEIGHTS`, the golden
files and the Rust extension describe the core alone; a layer's features
live next to them, in an extension vector:

    score(seed, candidate) = core(seed, candidate) + Σ w_ext · f_ext

`FeatureSpace` is built once, with the registry: the names in a fixed
order, their weights, the labels the why uses, and which provider fills
which slice of the extension vector. The order — the layer order in
CINE_REC_LAYERS, then the spec order inside each layer — is part of the
contract: a weights file and a layer's own golden file depend on it.

An extension feature's weight, highest first: the learned weights file
(`CINE_REC_WEIGHTS` with `CINE_REC_SCORER=learned`), the layer's
`weights` in the config file, then `FeatureSpec.default_weight`.

The core's own weights are read where they always were, at import of
`service`. This module never imports `service` at import time.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, FrozenSet, List, Mapping, NamedTuple, Sequence, Tuple

from loguru import logger

from ..explain import _BORING_FEATURES, FEATURE_LABELS

if TYPE_CHECKING:  # pragma: no cover — typing only; registry imports this module
    from .registry import BoundLayer, LayerRegistry

__all__ = ["BoundProvider", "FeatureSpace", "learned_extension"]


class BoundProvider(NamedTuple):
    """A FeatureProvider and the slice of the extension vector it fills:
    indices `offset` .. `offset + width`."""

    bound: "BoundLayer"
    provider: Any
    offset: int
    width: int


@dataclass(frozen=True)
class FeatureSpace:
    """The features in force for one service: the core, then the extension."""

    core_names: Tuple[str, ...]  # FEATURE_NAMES, 28, never changes
    ext_names: Tuple[str, ...]  # "person_dna.director_style", …
    core_weights: Tuple[float, ...]  # exactly HEURISTIC_ACTIVE_LIST
    ext_weights: Tuple[float, ...]
    labels: Mapping[str, str]  # the core's labels + the FeatureSpec labels
    boring: FrozenSet[str]  # hidden from the why
    providers: Tuple[BoundProvider, ...]

    @property
    def names(self) -> Tuple[str, ...]:
        return self.core_names + self.ext_names

    @property
    def empty(self) -> bool:
        """No layer feature: the space is the core alone."""
        return not self.ext_names

    def index(self, name: str) -> int:
        """Where a feature sits in `names`. KeyError for any other name."""
        try:
            return self.names.index(name)
        except ValueError:
            raise KeyError(name) from None

    @classmethod
    def core(cls) -> "FeatureSpace":
        """The 28 core features alone — what the offline scoring callers
        and the explain tools use. Kept while the active weight list is
        the same object."""
        from .. import service as _svc

        active = _svc.HEURISTIC_ACTIVE_LIST
        if not _CORE or _CORE[0] is not active:
            _CORE[:] = [active, cls(
                core_names=tuple(_svc.FEATURE_NAMES), ext_names=(),
                core_weights=tuple(active), ext_weights=(),
                labels=dict(FEATURE_LABELS), boring=frozenset(_BORING_FEATURES),
                providers=(),
            )]
        return _CORE[1]

    @classmethod
    def build(cls, registry: "LayerRegistry") -> "FeatureSpace":
        """The space of one registry. With no layer feature it is the core
        alone, and no weights file is read."""
        if not registry.features:
            return cls.core()
        from .. import service as _svc

        learned, fitted_against = learned_extension(
            [f"{bound.name}.{spec.name}" for bound, provider in registry.features
             for spec in provider.specs])
        ext_names: List[str] = []
        ext_weights: List[float] = []
        labels: Dict[str, str] = dict(FEATURE_LABELS)
        boring = set(_BORING_FEATURES)
        providers: List[BoundProvider] = []
        declared: Dict[str, set] = {}  # layer -> the full names of its features
        for bound, provider in registry.features:
            specs = tuple(provider.specs)
            offset = len(ext_names)
            for spec in specs:
                full = f"{bound.name}.{spec.name}"
                # The precedence, lowest first.
                weight = spec.default_weight
                if full in bound.settings.weights:
                    weight = bound.settings.weights[full]
                if full in learned:
                    weight = learned[full]
                ext_names.append(full)
                ext_weights.append(float(weight))
                labels[full] = spec.label
                if spec.boring:
                    boring.add(full)
            declared.setdefault(bound.name, set()).update(ext_names[offset:])
            providers.append(BoundProvider(bound, provider, offset, len(specs)))
        for bound in registry.layers:
            unknown = sorted(set(bound.settings.weights) - declared.get(bound.name, set()))
            if unknown:
                logger.warning(
                    f"layers config: {bound.name}.weights names {', '.join(unknown)},"
                    " which the layer does not provide; ignored")
            fitted = fitted_against.get(bound.name)
            if fitted is not None and fitted != bound.version:
                logger.warning(
                    f"the weights file was fitted against {bound.name} {fitted};"
                    f" {bound.version} is running — the weights are applied anyway")
        return cls(
            core_names=tuple(_svc.FEATURE_NAMES),
            ext_names=tuple(ext_names),
            core_weights=tuple(_svc.HEURISTIC_ACTIVE_LIST),
            ext_weights=tuple(ext_weights),
            labels=labels,
            boring=frozenset(boring),
            providers=tuple(providers),
        )


def learned_extension(ext_names: Sequence[str]) -> Tuple[Dict[str, float], Dict[str, str]]:
    """What the learned weights file says about the layers: its weights for
    the enabled layers' features, by full name, and the `layers` field —
    the layer versions it was fitted against.

    Nothing when no weights file is active. A dotted name that no enabled
    layer provides is dropped with a warning: the core's names are read
    at import of `service`, and are not this function's business."""
    if os.getenv("CINE_REC_SCORER", os.getenv("REC_SCORER", "heuristic")) != "learned":
        return {}, {}
    custom = os.getenv("CINE_REC_WEIGHTS", "").strip()
    path = Path(custom) if custom else Path(__file__).resolve().parents[1] / "weights.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        raw = data["weights"]
    except (OSError, ValueError, KeyError, TypeError) as e:
        logger.warning(
            f"learned weights unavailable for the layers ({e}) — config and defaults are used")
        return {}, {}
    known = set(ext_names)
    weights: Dict[str, float] = {}
    for name, value in raw.items():
        name = str(name)
        if name not in known:
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            number = math.nan
        if math.isfinite(number):
            weights[name] = number
        else:
            logger.warning(f"the weights file has {name} = {value!r}, which is not a"
                           " finite number — ignored")
    dropped = sorted(str(name) for name in raw if "." in str(name) and str(name) not in known)
    if dropped:
        logger.warning(
            f"the weights file sets {', '.join(dropped)}: no enabled layer provides"
            " them; ignored")
    versions = data.get("layers")
    fitted = {str(k): str(v) for k, v in versions.items()} if isinstance(versions, dict) else {}
    return weights, fitted


_CORE: List[Any] = []  # [the active weight list, the core space built from it]
