"""The layer config file: `CINE_REC_LAYERS_CONFIG`, one JSON object keyed by layer name.

    {
      "person_dna": {
        "timeout_ms": 40,
        "weights": {"director_style": 2.5, "cast_persona": 1.0},
        "config": {"min_credits": 3},
        "db_role": "cine_rec_layer_person_dna"
      }
    }

JSON, like CINE_REC_SCHEMA_MAP: Python 3.10, the package floor, has no
tomllib. Every key is optional, and a section for a layer that is not
enabled is never read.

- timeout_ms — the layer's budget per hook; the stage default when absent.
- weights — deployment defaults per feature, by local or full name. A
  learned weights file (CINE_REC_WEIGHTS) overrides them.
- config — the layer's own settings, passed as they are to `setup()`, to
  the layer's context and to its jobs.
- db_role — a role `ctx.fetch` switches to before each query.

A file that cannot be read, or that has a wrong shape, is a `LayerError`
at startup: like a wrong table map, a typo here must fail loudly.
"""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional

from .api import COMPONENT_NAME, LAYER_NAME, LayerError

__all__ = [
    "ENV_CONFIG",
    "RESERVED_KEYS",
    "LayerSettings",
    "from_env",
    "load_settings",
    "parse_section",
]

ENV_CONFIG = "CINE_REC_LAYERS_CONFIG"

RESERVED_KEYS = ("timeout_ms", "weights", "config", "db_role")

# Interpolated unquoted into SET LOCAL ROLE, so lower-case only.
_ROLE = re.compile(r"[a-z_][a-z0-9_]*")


@dataclass(frozen=True)
class LayerSettings:
    """One layer's section of the config file, parsed."""

    timeout_ms: Optional[float] = None  # None: the default of the stage
    weights: Mapping[str, float] = field(default_factory=dict)  # by FULL feature name
    config: Mapping[str, Any] = field(default_factory=dict)
    db_role: Optional[str] = None


def _number(where: str, value: Any) -> float:
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value)):
        raise LayerError(f"layers config: {where} must be a finite number, got {value!r}")
    return float(value)


def parse_section(layer: str, raw: Any) -> LayerSettings:
    """Validate one layer's section. Weight names come out as full names:
    "director_style" and "person_dna.director_style" mean the same thing
    inside the `person_dna` section; another layer's feature is refused."""
    if not isinstance(raw, dict):
        raise LayerError(f"layers config: {layer!r} must be an object, got {type(raw).__name__}")
    unknown = sorted(set(raw) - set(RESERVED_KEYS))
    if unknown:
        raise LayerError(
            f"layers config: unknown keys in {layer!r}: {', '.join(unknown)}"
            f"; valid keys are {', '.join(RESERVED_KEYS)}"
        )

    timeout = raw.get("timeout_ms")
    if timeout is not None:
        timeout = _number(f"{layer}.timeout_ms", timeout)
        if timeout <= 0:
            raise LayerError(f"layers config: {layer}.timeout_ms must be > 0, got {timeout}")

    weights: Dict[str, float] = {}
    raw_weights = raw.get("weights", {})
    if not isinstance(raw_weights, dict):
        raise LayerError(f"layers config: {layer}.weights must be an object")
    for name, value in raw_weights.items():
        owner, dot, local = str(name).partition(".")
        if not dot:
            owner, local = layer, str(name)  # a local name
        if owner != layer or not COMPONENT_NAME.fullmatch(local):
            raise LayerError(
                f"layers config: {layer}.weights has {name!r}; a section sets its own"
                " layer's features, by local name or full name"
            )
        weights[f"{layer}.{local}"] = _number(f"{layer}.weights[{name!r}]", value)

    config = raw.get("config", {})
    if not isinstance(config, dict):
        raise LayerError(f"layers config: {layer}.config must be an object")

    role = raw.get("db_role")
    if role is not None and (not isinstance(role, str) or not _ROLE.fullmatch(role)):
        raise LayerError(
            f"layers config: {layer}.db_role must be a lower-case role name, got {role!r}"
        )

    return LayerSettings(timeout_ms=timeout, weights=weights, config=config, db_role=role)


def load_settings(path: Optional[str]) -> Dict[str, LayerSettings]:
    """Read the file at `path`; an empty or missing path means no settings."""
    if not path:
        return {}
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError) as e:
        raise LayerError(f"cannot load layer config {path!r}: {e}") from e
    if not isinstance(data, dict):
        raise LayerError(
            f"layer config {path!r} must be a JSON object keyed by layer name"
        )
    out: Dict[str, LayerSettings] = {}
    for layer, raw in data.items():
        if not isinstance(layer, str) or not LAYER_NAME.fullmatch(layer):
            raise LayerError(
                f"layer config {path!r}: section {layer!r} is not a layer name"
                " (lower-case letters and underscores)"
            )
        out[layer] = parse_section(layer, raw)
    return out


def from_env() -> Dict[str, LayerSettings]:
    """The file `CINE_REC_LAYERS_CONFIG` names, read at call time."""
    return load_settings(os.environ.get(ENV_CONFIG, "").strip() or None)
