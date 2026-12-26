"""In-process serving metrics (RFC M3 §5): recall-channel coverage,
request latency histogram, cache hit rate, the per-stage timings of the
find_similar pipeline, how the layer hooks fare (errors, timeouts,
skips), and — when asked with the registry — which layers are loaded and
which of their hooks a breaker has switched off.

Plain counters on the serving event loop — no locks, no allocation
beyond the dicts, no I/O; a scrape reads a consistent-enough snapshot.
The engine observes cache outcomes and channel contribution; the HTTP
layer observes request latency. Degrade never fail applies: metrics
must never break a request, so every observe* is exception-safe by
construction (no external calls).
"""

from __future__ import annotations

import time
from typing import Any, Dict

from . import vector_status

# latency bucket upper bounds in ms (last is +inf)
_LATENCY_BUCKETS_MS = (5, 10, 25, 50, 100, 250, 500, 1000, float("inf"))

_requests: Dict[str, dict] = {}      # path -> {count, total_ms, buckets[]}
_cache = {"hit": 0, "miss": 0, "store": 0}
_channels: Dict[str, list] = {}      # name -> [with_candidates, total]
_stages: Dict[str, dict] = {}        # name -> {count, total_ms, buckets[]}
_layers: Dict[tuple, dict] = {}     # (layer, hook) -> {count, total_ms, outcomes{}}

_started = time.time()


def observe_request(path: str, elapsed_ms: float) -> None:
    s = _requests.get(path)
    if s is None:
        s = _requests[path] = {
            "count": 0, "total_ms": 0.0,
            "buckets": [0] * len(_LATENCY_BUCKETS_MS),
        }
    s["count"] += 1
    s["total_ms"] += elapsed_ms
    for i, ub in enumerate(_LATENCY_BUCKETS_MS):
        if elapsed_ms <= ub:
            s["buckets"][i] += 1
            break


def observe_cache(outcome: str) -> None:
    """outcome: 'hit' | 'miss' | 'store'."""
    if outcome in _cache:
        _cache[outcome] += 1


def observe_channel(name: str, contributed: int) -> None:
    """One recall-channel execution; contributed = candidates it
    returned (coverage = with_candidates / total)."""
    s = _channels.get(name)
    if s is None:
        s = _channels[name] = [0, 0]
    s[1] += 1
    if contributed > 0:
        s[0] += 1


def observe_stage(name: str, elapsed_ms: float) -> None:
    """One run of a pipeline stage (resolve, recall, score, ...), in the
    same buckets as the request latency."""
    s = _stages.get(name)
    if s is None:
        s = _stages[name] = {
            "count": 0, "total_ms": 0.0,
            "buckets": [0] * len(_LATENCY_BUCKETS_MS),
        }
    s["count"] += 1
    s["total_ms"] += elapsed_ms
    for i, ub in enumerate(_LATENCY_BUCKETS_MS):
        if elapsed_ms <= ub:
            s["buckets"][i] += 1
            break


#: How one layer hook call ended. `ok` is the only good one; `budget` and
#: `open` mean the hook was skipped before it ran.
LAYER_OUTCOMES = ("ok", "error", "timeout", "overrun", "shape", "budget", "open")


def observe_layer(layer: str, hook: str, outcome: str, elapsed_ms: float = 0.0) -> None:
    """One layer hook call, or one skip. hook is 'channel:<name>',
    'enricher:<name>', 'reranker:<name>' or 'features'."""
    if outcome not in LAYER_OUTCOMES:
        return
    s = _layers.get((layer, hook))
    if s is None:
        s = _layers[(layer, hook)] = {
            "count": 0, "total_ms": 0.0, "outcomes": {o: 0 for o in LAYER_OUTCOMES},
        }
    s["count"] += 1
    s["total_ms"] += elapsed_ms
    s["outcomes"][outcome] += 1


def snapshot() -> dict:
    def path_stats(s):
        n = s["count"] or 1
        return {
            "count": s["count"],
            "mean_ms": round(s["total_ms"] / n, 1),
            "buckets_ms": [b for b in _LATENCY_BUCKETS_MS],
            "bucket_counts": list(s["buckets"]),
        }

    hits, misses = _cache["hit"], _cache["miss"]
    return {
        "uptime_s": round(time.time() - _started, 1),
        "requests": {p: path_stats(s) for p, s in _requests.items()},
        "cache": {
            **_cache,
            "hit_rate": round(hits / (hits + misses), 3) if hits + misses else None,
        },
        "channels": {
            n: {"coverage": round(w / t, 3) if t else None,
                "contributed": w, "total": t}
            for n, (w, t) in _channels.items()
        },
        "stages": {n: path_stats(s) for n, s in _stages.items()},
        "layers": {
            layer: {
                hook: {
                    "calls": s["count"],
                    "mean_ms": round(s["total_ms"] / s["count"], 3),
                    **s["outcomes"],
                }
                for (name, hook), s in _layers.items() if name == layer
            }
            for layer in sorted({name for name, _ in _layers})
        },
    }


def render_prometheus(registry: Any = None) -> str:
    """Minimal text/exposition format — scrape-ready without deps.

    With a layer registry, also one `cine_rec_layer_loaded` per loaded
    layer and one `cine_rec_layer_circuit_open` per hook a breaker has
    switched off right now."""
    lines = []
    snap = snapshot()
    lines.append("# cine_rec uptime seconds")
    lines.append(f"cine_rec_uptime_seconds {snap['uptime_s']}")
    for path, s in snap["requests"].items():
        label = path.replace('"', "'")
        lines.append(f'cine_rec_requests_total{{path="{label}"}} {s["count"]}')
        lines.append(f'cine_rec_request_ms_sum{{path="{label}"}} '
                     f'{round(s["mean_ms"] * s["count"], 1)}')
        for ub, c in zip(s["buckets_ms"], s["bucket_counts"]):
            le = "+Inf" if ub == float("inf") else str(ub)
            lines.append(f'cine_rec_request_ms_bucket{{path="{label}",le="{le}"}} {c}')
    c = snap["cache"]
    lines.append(f'cine_rec_cache_hits_total {c["hit"]}')
    lines.append(f'cine_rec_cache_misses_total {c["miss"]}')
    lines.append(f'cine_rec_cache_stores_total {c["store"]}')
    hr = c["hit_rate"]
    lines.append(f'cine_rec_cache_hit_rate {hr if hr is not None else "NaN"}')
    for stage, s in snap["stages"].items():
        lines.append(f'cine_rec_stage_runs_total{{stage="{stage}"}} {s["count"]}')
        lines.append(f'cine_rec_stage_ms_sum{{stage="{stage}"}} '
                     f'{round(s["mean_ms"] * s["count"], 3)}')
        for ub, c in zip(s["buckets_ms"], s["bucket_counts"]):
            le = "+Inf" if ub == float("inf") else str(ub)
            lines.append(f'cine_rec_stage_ms_bucket{{stage="{stage}",le="{le}"}} {c}')
    for name, ch in snap["channels"].items():
        cov = ch["coverage"]
        lines.append(f'cine_rec_channel_contributed_total{{channel="{name}"}} {ch["contributed"]}')
        lines.append(f'cine_rec_channel_requests_total{{channel="{name}"}} {ch["total"]}')
        lines.append(f'cine_rec_channel_coverage{{channel="{name}"}} '
                     f'{cov if cov is not None else "NaN"}')
    for layer, hooks in snap["layers"].items():
        for hook, s in hooks.items():
            labels = f'layer="{layer}",hook="{hook}"'
            for outcome in LAYER_OUTCOMES:
                lines.append(f'cine_rec_layer_calls_total{{{labels},outcome="{outcome}"}} '
                             f'{s[outcome]}')
            lines.append(f'cine_rec_layer_ms_sum{{{labels}}} '
                         f'{round(s["mean_ms"] * s["calls"], 3)}')
    for what in vector_status.off():
        lines.append(f'cine_rec_vectors_off{{column="{what}"}} 1')
    if registry is not None:
        for bound in registry.layers:
            lines.append(f'cine_rec_layer_loaded{{layer="{bound.name}",'
                         f'version="{bound.version}"}} 1')
        for layer, hook in registry.runtime.open_circuits():
            lines.append(f'cine_rec_layer_circuit_open{{layer="{layer}",hook="{hook}"}} 1')
    return "\n".join(lines) + "\n"


def reset() -> None:
    """Test hook — counters are process-global."""
    _requests.clear()
    _cache.update(hit=0, miss=0, store=0)
    _channels.clear()
    _stages.clear()
    _layers.clear()
