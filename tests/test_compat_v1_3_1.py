"""Backward compatibility with 1.3.1: a caller who enables no layer sees
the engine 1.3.1 was.

Every expected value under tests/fixtures/compat_v1_3_1/ was recorded by
THIS file running against the v1.3.1 tag, never against the code it now
checks:

    git worktree add /tmp/cre-v1.3.1 v1.3.1
    PYTHONPATH=/tmp/cre-v1.3.1 CINE_REC_COMPAT_RECORD=1 \\
        pytest tests/test_compat_v1_3_1.py
    git worktree remove /tmp/cre-v1.3.1

(`pytest`, not `python -m pytest`: the latter imports this checkout.)

Recording refuses to run on any version but 1.3.1. Each check measures
the code the same way the recording did, then compares under the rule
of a compatible release: what 1.3.1 had is still there, unchanged, and
what is new is only added.

What is covered, one test per promise:

- find_similar: the 24 cases of the full-output snapshot
  (tests/test_find_similar_snapshot.py, same fake catalog, same fake
  per-user passes, a compute and a cache hit each) give 1.3.1's rows in
  1.3.1's order with 1.3.1's scores, and 1.3.1's calls to the per-user
  passes; and no statement reads a layer's table. Three answers differ
  on purpose — fixes in the 1.4.0 changelog — and a fourth since 1.4.0
  (a series that shares a movie's TMDB id is its own candidate, with its
  own data); their tests below pin the difference to exactly what the
  fix says. The fake catalog holds such a series only in the cases about
  it: 1.3.1 mixed its data into the movie, so elsewhere the recorded
  answers are 1.3.1's without one.
- The public Python surface: every public module of 1.3.1, and every
  function, class, method and constant such a module defines or lists
  in `__all__`, is still importable from where it was, and every
  signature still accepts every call 1.3.1's accepted (same positions,
  same defaults; a new parameter always has a default). Every name a
  module made importable, the ones it only imported included
  (`from cine_rec_engine.find_similar import MMR_LAMBDA`), still is.
- The scoring contract: FEATURE_NAMES, HEURISTIC_WEIGHTS, the bundled
  weights.json, the golden feature vectors, the embedding spaces of
  REC_MODELS and the logical table names, as 1.3.1 had them.
- Configuration: every environment variable 1.3.1 read is still read,
  and with none of them set every default in config.py is 1.3.1's.
- HTTP: every route, method and query parameter of 1.3.1's OpenAPI
  document is still there, none newly required; over an injected engine
  each route answers with 1.3.1's status code and at least 1.3.1's
  fields.
- The database: the schema files `cine-rec init` applies are 1.3.1's,
  byte for byte, so a database made by 1.3.1 is what 1.4.0 expects; and
  with no layer enabled the service starts without a layer table.
"""

from __future__ import annotations

import ast
import hashlib
import importlib
import inspect
import json
import os
import pkgutil
import re
import subprocess
import sys
from pathlib import Path

import pytest

import cine_rec_engine

FIXTURES = Path(__file__).parent / "fixtures" / "compat_v1_3_1"
RECORD = os.environ.get("CINE_REC_COMPAT_RECORD") == "1"
PACKAGE_DIR = Path(cine_rec_engine.__file__).parent
SOURCE_ROOT = PACKAGE_DIR.parent.resolve()  # the checkout the package was imported from

# The three find_similar answers that 1.4.0 changes on purpose; each has
# its own test below. (case, run) — run 2 is the cache hit.
INTENDED = {
    ("seed_weights", 2),                  # cached re-weighting was empty
    ("user_context_without_exclude", 2),  # a cache hit explored, a compute did not
    ("cinematic_by_media_type", 1),       # a table shape 1.3.1 did not read
    ("cinematic_by_media_type", 2),
    # Unreleased: candidates are (id, media_type) — the one case whose
    # pool holds a movie and a series sharing an id
    ("cross_media_keys", 1),
    ("cross_media_keys", 2),
}


@pytest.fixture(autouse=True)
def _no_layers(monkeypatch):
    """The promise is for a caller who enables no layer."""
    for var in list(os.environ):
        if var.startswith("CINE_REC_LAYER"):
            monkeypatch.delenv(var, raising=False)


def _check_or_record(name: str, got):
    """Write `got` when recording (1.3.1 only), else return what 1.3.1
    recorded under `name`."""
    path = FIXTURES / f"{name}.json"
    got = json.loads(json.dumps(got, default=list))
    if RECORD:
        assert cine_rec_engine.__version__ == "1.3.1", (
            "the expected values are 1.3.1's — record them from the v1.3.1 tag")
        assert SOURCE_ROOT != Path(__file__).resolve().parents[1], (
            "the package was imported from this checkout, not from the tag")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(got, indent=1, sort_keys=True) + "\n",
                        encoding="utf-8")
    assert path.exists(), f"{path.name} is missing — see the module docstring"
    return json.loads(path.read_text(encoding="utf-8")), got


# --- find_similar ---------------------------------------------------------

_LAYER_TABLE = re.compile(r"cine_rec_layer|\bext_")


def _find_similar_cases():
    import test_find_similar_snapshot as snap
    return snap


async def _both_runs(monkeypatch, case: str) -> list[dict]:
    snap = _find_similar_cases()
    from cine_rec_engine import cache as cache_mod

    ttl_cache = cache_mod._TTLCache()
    runs = [await snap._run_once(monkeypatch, snap.CASES[case], ttl_cache)
            for _ in range(2)]
    keep = ("results", "user_calls", "semantic_calls", "sync_calls", "factory_calls")
    runs = json.loads(json.dumps(runs))
    # what the fake catalog was asked: no layer enabled, no layer table read
    touched = [q for run in runs for q in run["queries"] if _LAYER_TABLE.search(q)]
    assert not touched, touched
    return [{k: run[k] for k in keep} for run in runs]


def _same_rows(old: list[dict], new: list[dict], where: str, tol: float = 1e-9) -> None:
    assert [(r["tmdb_id"], r["media_type"]) for r in new] == [
        (r["tmdb_id"], r["media_type"]) for r in old], (where, "rows or order")
    for o, n in zip(old, new):
        assert abs(o["score"] - n["score"]) <= tol, (where, "score", o, n)
        assert {k: v for k, v in o.items() if k != "score"} == {
            k: v for k, v in n.items() if k != "score"}, (where, "fields", o, n)


def _case_names() -> list[str]:
    return sorted(_find_similar_cases().CASES)


@pytest.mark.parametrize("case", _case_names())
async def test_find_similar_as_in_1_3_1(case, monkeypatch):
    old, new = _check_or_record(f"find_similar/{case}", await _both_runs(monkeypatch, case))
    assert len(old) == len(new) == 2
    for i, (o, n) in enumerate(zip(old, new), start=1):
        if (case, i) in INTENDED:
            continue
        where = f"{case} (run {i})"
        _same_rows(o["results"], n["results"], where)
        for key in ("user_calls", "semantic_calls", "sync_calls", "factory_calls"):
            assert o[key] == n[key], (where, key)


def _recorded(case: str) -> list[dict]:
    return json.loads((FIXTURES / "find_similar" / f"{case}.json").read_text("utf-8"))


@pytest.mark.skipif(RECORD, reason="checks 1.4.0's intended changes")
async def test_cached_reweighting_is_the_fix_and_nothing_more(monkeypatch):
    """1.4.0 Fixed: re-weighting a cached list by `seed_weights` returned an
    empty list. 1.3.1's compute is the answer; its cache hit was empty."""
    old = _recorded("seed_weights")
    new = await _both_runs(monkeypatch, "seed_weights")
    assert old[1]["results"] == []
    _same_rows(old[0]["results"], new[0]["results"], "compute")
    # the cache keeps scores to three decimals, and the hit re-weights those
    _same_rows(old[0]["results"], new[1]["results"], "hit answers as the compute",
               tol=5e-4)


@pytest.mark.skipif(RECORD, reason="checks 1.4.0's intended changes")
async def test_hit_without_exclude_explores_no_more(monkeypatch):
    """1.4.0 Changed: a user context with no `exclude` runs no exploration
    on either path. 1.3.1's hit explored where its compute did not."""
    old = _recorded("user_context_without_exclude")
    new = await _both_runs(monkeypatch, "user_context_without_exclude")
    assert any(call[0] == "explore" for call in old[1]["user_calls"])
    assert not any(call[0] == "explore" for run in new for call in run["user_calls"])
    _same_rows(old[0]["results"], new[0]["results"], "compute")
    _same_rows(old[0]["results"], new[1]["results"], "hit answers as the compute")


@pytest.mark.skipif(RECORD, reason="checks 1.4.0's intended changes")
async def test_cinematic_media_type_changes_only_that_table_shape(monkeypatch):
    """1.4.0 Fixed: tags match on (id, media_type) when the private
    cinematic table carries media_type. Without that column — the shipped
    contract — the same seed answers as 1.3.1 did."""
    snap = _find_similar_cases()
    spec = dict(snap.CASES["cinematic_by_media_type"], cinematic_media_type=False)
    monkeypatch.setitem(snap.CASES, "cinematic_id_only", spec)
    old = _recorded("cinematic_by_media_type")
    new = await _both_runs(monkeypatch, "cinematic_id_only")
    for i in (0, 1):
        _same_rows(old[i]["results"], new[i]["results"], f"id-only run {i + 1}")


@pytest.mark.skipif(RECORD, reason="checks intended changes after 1.3.1")
async def test_a_series_sharing_a_movies_id_is_the_only_new_row(monkeypatch):
    """Unreleased, Fixed: the pool dedups by (id, media_type), so movie 155
    and tv 155 are two candidates. In `cross_media_keys` (seeds movie 27205
    and tv 1396) tv 155 used to collapse into movie 155. Now it is one new
    row; every other row is 1.3.1's, in 1.3.1's order with 1.3.1's score,
    on the compute and on the cache hit."""
    old = _recorded("cross_media_keys")
    new = await _both_runs(monkeypatch, "cross_media_keys")
    for i, where in ((0, "compute"), (1, "hit")):
        keys = [(r["tmdb_id"], r["media_type"]) for r in new[i]["results"]]
        assert keys.count((155, "tv")) == 1, where
        assert keys.count((155, "movie")) == 1, where
        assert (155, "tv") not in [(r["tmdb_id"], r["media_type"])
                                   for r in old[i]["results"]], where
        rest = [r for r in new[i]["results"]
                if (r["tmdb_id"], r["media_type"]) != (155, "tv")]
        _same_rows(old[i]["results"], rest, where)
        for key in ("user_calls", "semantic_calls", "sync_calls", "factory_calls"):
            assert old[i][key] == new[i][key], (where, key)


# --- the public Python surface --------------------------------------------

_SIMPLE = (type(None), bool, int, float, str)


def _default(p: inspect.Parameter):
    if p.default is inspect.Parameter.empty:
        return None
    value = p.default
    if isinstance(value, _SIMPLE) or (
            isinstance(value, tuple) and all(isinstance(v, _SIMPLE) for v in value)):
        return ["value", repr(value)]
    return ["object", type(value).__name__]


def _params(fn) -> list | None:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return None
    return [[p.name, p.kind.name, _default(p)] for p in sig.parameters.values()]


def _describe(obj, module_name: str):
    if inspect.isclass(obj):
        methods = {}
        for name in vars(obj):
            if name.startswith("_") and name != "__init__":
                continue
            fn = getattr(obj, name)  # as a caller reaches it: no `cls` once bound
            if callable(fn) and not inspect.isclass(fn):
                methods[name] = _params(fn)
        return {"kind": "class", "methods": methods}
    if inspect.isfunction(obj) or inspect.isbuiltin(obj):
        return {"kind": "function", "params": _params(obj)}
    return {"kind": "value"}


def _public_modules() -> list[str]:
    names = ["cine_rec_engine"]
    for info in pkgutil.walk_packages(cine_rec_engine.__path__, "cine_rec_engine."):
        if any(part.startswith("_") for part in info.name.split(".")):
            continue
        names.append(info.name)
    return sorted(names)


def _assigned_here(mod) -> set[str]:
    """Names a module assigns at its top level — its own constants, as
    opposed to the ones it imported for its own use."""
    try:
        tree = ast.parse(inspect.getsource(mod))
    except (OSError, TypeError):
        return set()
    names = set()
    for node in tree.body:
        targets = node.targets if isinstance(node, ast.Assign) else (
            [node.target] if isinstance(node, ast.AnnAssign) else [])
        names.update(t.id for t in targets if isinstance(t, ast.Name))
    return names


def _module_surface(name: str) -> dict:
    """A module's own public names: what it defines or lists in __all__.
    What it imports for its own use (`from .config import MMR_LAMBDA`) is
    the other module's surface, checked there."""
    mod = importlib.import_module(name)
    exported = set(getattr(mod, "__all__", ()))
    assigned = _assigned_here(mod)
    out = {}
    for attr, obj in vars(mod).items():
        if attr.startswith("_") and attr not in exported:
            continue
        if inspect.ismodule(obj):
            continue
        if inspect.isclass(obj) or inspect.isfunction(obj) or inspect.isbuiltin(obj):
            defined_here = getattr(obj, "__module__", None) == name
        else:
            defined_here = attr in assigned
        if not (defined_here or attr in exported):
            continue
        if not (inspect.isclass(obj) or callable(obj) or attr.isupper() or attr in exported):
            continue
        out[attr] = _describe(obj, name)
    return out


def _importable(name: str) -> list[str]:
    """Every public name `from <module> import X` reaches in the engine's
    modules, imported ones included: a caller cannot tell which a module
    defined and which it only imported. Names from outside the package
    (typing, logging, …) are left out."""
    mod = importlib.import_module(name)
    exported = set(getattr(mod, "__all__", ()))
    out = []
    for attr, obj in vars(mod).items():
        if (attr.startswith("_") and attr not in exported) or inspect.ismodule(obj):
            continue
        if inspect.isclass(obj) or inspect.isfunction(obj) or inspect.isbuiltin(obj):
            if not str(getattr(obj, "__module__", "")).startswith("cine_rec_engine"):
                continue
        elif not (attr.isupper() or attr in exported):
            continue
        out.append(attr)
    return sorted(out)


def test_every_importable_name_as_in_1_3_1():
    """`from cine_rec_engine.find_similar import MMR_LAMBDA` worked in
    1.3.1, though the module only imported it from config. It still
    works: what a module made importable stays importable."""
    old, _ = _check_or_record(
        "importable", {name: _importable(name) for name in _public_modules()})
    missing = [f"{module_name}.{attr}" for module_name, names in old.items()
               for attr in names
               if not hasattr(importlib.import_module(module_name), attr)]
    assert not missing, missing


def _api_surface() -> dict:
    return {name: _module_surface(name) for name in _public_modules()}


_POSITIONAL = {"POSITIONAL_ONLY", "POSITIONAL_OR_KEYWORD"}


def _signature_problems(where: str, old: list | None, new: list | None) -> list[str]:
    if old is None or new is None:
        return []
    problems = []
    new_by_name = {p[0]: (i, p) for i, p in enumerate(new)}
    old_names = {p[0] for p in old}
    new_kinds = {p[1] for p in new}
    for i, (name, kind, default) in enumerate(old):
        if kind in ("VAR_POSITIONAL", "VAR_KEYWORD"):
            if kind not in new_kinds:
                problems.append(f"{where}: lost *{name}")
            continue
        if name not in new_by_name:
            if "VAR_KEYWORD" not in new_kinds or kind != "KEYWORD_ONLY":
                problems.append(f"{where}: lost parameter {name}")
            continue
        j, (_, nkind, ndefault) = new_by_name[name]
        if kind in _POSITIONAL and (j != i or nkind not in _POSITIONAL):
            problems.append(f"{where}: {name} moved from position {i}")
        if kind == "POSITIONAL_OR_KEYWORD" and nkind == "POSITIONAL_ONLY":
            problems.append(f"{where}: {name} is positional only")
        if default != ndefault:
            problems.append(f"{where}: default of {name} {default} -> {ndefault}")
    for name, kind, default in new:
        if name not in old_names and kind not in ("VAR_POSITIONAL", "VAR_KEYWORD") \
                and default is None:
            problems.append(f"{where}: new required parameter {name}")
    return problems


def test_public_api_as_in_1_3_1():
    old, _ = _check_or_record("api", _api_surface())
    problems = []
    for module_name, members in old.items():
        try:
            mod = importlib.import_module(module_name)
        except ImportError:
            problems.append(f"{module_name}: no longer importable")
            continue
        for attr, desc in members.items():
            if not hasattr(mod, attr):
                problems.append(f"{module_name}.{attr}: gone")
                continue
            now = _describe(getattr(mod, attr), module_name)
            where = f"{module_name}.{attr}"
            if desc["kind"] != now["kind"]:
                problems.append(f"{where}: was a {desc['kind']}, is a {now['kind']}")
            elif desc["kind"] == "function":
                problems += _signature_problems(where, desc["params"], now["params"])
            elif desc["kind"] == "class":
                obj = getattr(mod, attr)
                for meth, params in desc["methods"].items():
                    member = getattr(obj, meth, None)
                    if member is None:
                        problems.append(f"{where}.{meth}: gone")
                        continue
                    problems += _signature_problems(f"{where}.{meth}", params,
                                                    _params(member))
    assert not problems, "\n".join(problems)


# --- the scoring contract -------------------------------------------------

def _sha256(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def _scoring_contract() -> dict:
    from cine_rec_engine import model_spaces, service, tables

    return {
        "feature_names": list(service.FEATURE_NAMES),
        "heuristic_weights": dict(service.HEURISTIC_WEIGHTS),
        "rec_models": model_spaces.REC_MODELS,
        "logical_tables": sorted(tables.LOGICAL_TABLES),
        "weights_json_sha256": _sha256(PACKAGE_DIR / "weights.json"),
        "golden_vectors_sha256": _sha256(
            SOURCE_ROOT / "tests" / "golden_feature_vectors.json"),
        "version": cine_rec_engine.__version__,
    }


def test_scoring_contract_as_in_1_3_1():
    old, new = _check_or_record("scoring", _scoring_contract())
    assert new["feature_names"] == old["feature_names"]
    assert new["heuristic_weights"] == old["heuristic_weights"]
    assert new["weights_json_sha256"] == old["weights_json_sha256"]
    assert new["golden_vectors_sha256"] == old["golden_vectors_sha256"]
    for key, space in old["rec_models"].items():
        assert new["rec_models"].get(key) == space, key
    assert set(old["logical_tables"]) <= set(new["logical_tables"])


# --- configuration --------------------------------------------------------

_ENV_NAME = re.compile(r"[\"']((?:CINE_)?REC_[A-Z0-9_]*[A-Z0-9]|DATABASE_URL|TMDB_API_KEY"
                       r"|ENABLE_[A-Z0-9_]+|REDIS_URL)[\"']")


def _env_vars() -> list[str]:
    found = set()
    for path in PACKAGE_DIR.rglob("*.py"):
        found.update(_ENV_NAME.findall(path.read_text(encoding="utf-8")))
    return sorted(found)


_CONFIG_DUMP = """
import json
from cine_rec_engine import config
out = {}
for name, value in vars(config).items():
    if name.isupper():
        try:
            out[name] = json.loads(json.dumps(value))
        except TypeError:
            pass
print(json.dumps(out))
"""


def _config_defaults() -> dict:
    """config.py reads its environment at import: import it in a fresh
    interpreter with none of the engine's variables set, from wherever
    this process imported the package."""
    env = {k: v for k, v in os.environ.items() if not _ENV_NAME.fullmatch(f'"{k}"')}
    env["PYTHONPATH"] = os.pathsep.join(
        [str(SOURCE_ROOT)] + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p])
    done = subprocess.run([sys.executable, "-c", _CONFIG_DUMP], env=env, cwd=SOURCE_ROOT,
                          capture_output=True, text=True, check=True)
    return json.loads(done.stdout.strip().splitlines()[-1])


def test_environment_variables_as_in_1_3_1():
    old, new = _check_or_record("env_vars", _env_vars())
    assert not set(old) - set(new), sorted(set(old) - set(new))


def test_config_defaults_as_in_1_3_1():
    old, new = _check_or_record("config_defaults", _config_defaults())
    changed = {k: (v, new.get(k, "<gone>")) for k, v in old.items() if new.get(k, "<gone>") != v}
    assert not changed, changed


# --- HTTP -----------------------------------------------------------------

class _Engine:
    """The same injected engine for 1.3.1 and for now: what each route
    returns over it is the shape a client parses."""

    def __init__(self):
        self.pool = _Pool()

    async def explain_results(self, results, seed):
        return {"why": {"111": ["same director"]},
                "why_scores": {"111": {"director_match": 3.0}}}

    async def find_similar(self, seeds, **kwargs):
        return [{"tmdb_id": 111, "score": 1.0, "title": "A", "title_en": "A",
                 "media_type": "movie", "rating": 8.0, "genres": ["Drama"],
                 "poster_path": None},
                {"tmdb_id": 112, "score": 0.9, "title": "A2", "title_en": "A2",
                 "media_type": "tv", "rating": 7.5, "genres": ["Crime"],
                 "poster_path": None}]

    async def recommend_for_user(self, user_id, **kwargs):
        return {"results": [{"tmdb_id": 111, "score": 1.0, "title": "A",
                             "title_en": "A", "media_type": "movie", "rating": 8.0,
                             "genres": ["Drama"], "poster_path": None}],
                "reason": "cold_start", "seeds": [], "vector_used": False, "why": {}}


class _Pool:
    async def fetchval(self, *args, **kwargs):
        return 1


REQUESTS = [
    ("GET", "/health", None),
    ("GET", "/v1/similar?seed=155", None),
    ("GET", "/v1/similar?seed=155:movie,1396:tv&limit=5&include_why=true", None),
    ("GET", "/v1/similar?seed=155&user_id=42&year_min=1995&genres=80", None),
    ("GET", "/v1/similar?seed=155&model=no_such_model", None),
    ("GET", "/v1/similar?seed=155,1396:tv", None),
    ("GET", "/v1/for-user/42?include_why=true&limit=12", None),
    ("GET", "/v1/for-user/abc", None),
    ("GET", "/v1/gorse/recommend/42?limit=12", None),
    ("GET", "/v1/page?user_id=42&rows=top_picks,because:155", None),
    ("GET", "/v1/by-text?q=like+Inception+but+darker", None),
    ("POST", "/v1/feedback", {"token": "not-a-token", "outcome": "watch", "tmdb_id": 111}),
]


def _shape(value, prefix: str = "") -> set[str]:
    """The key paths of a JSON answer: `results[].tmdb_id`. A dict keyed by
    title ids ("111") is a map, and its keys are not part of the shape."""
    paths = {prefix or "."}
    if isinstance(value, dict):
        is_map = bool(value) and all(k.isdigit() for k in value)
        for k, v in value.items():
            step = "{id}" if is_map else k
            paths |= _shape(v, f"{prefix}.{step}" if prefix else step)
    elif isinstance(value, list):
        for v in value:
            paths |= _shape(v, f"{prefix}[]")
    return paths


def _http_answers() -> dict:
    from fastapi.testclient import TestClient

    from cine_rec_engine.serve import create_app

    out = {}
    with TestClient(create_app(service=_Engine()), raise_server_exceptions=False) as c:
        for method, url, body in REQUESTS:
            r = c.request(method, url, json=body)
            try:
                shape = sorted(_shape(r.json()))
            except ValueError:
                shape = None
            out[f"{method} {url}"] = {"status": r.status_code, "shape": shape}
    return out


def test_http_answers_as_in_1_3_1(monkeypatch):
    monkeypatch.delenv("CINE_REC_API_KEYS", raising=False)
    old, new = _check_or_record("http_answers", _http_answers())
    for request, was in old.items():
        now = new[request]
        assert now["status"] == was["status"], (request, was["status"], now["status"])
        if was["shape"] is not None and now["status"] < 300:
            missing = set(was["shape"]) - set(now["shape"] or ())
            assert not missing, (request, sorted(missing))


def _openapi() -> dict:
    from cine_rec_engine.serve import create_app

    doc = create_app(service=_Engine()).openapi()
    out = {}
    for path, methods in doc["paths"].items():
        for method, op in methods.items():
            out[f"{method.upper()} {path}"] = sorted(
                [p["name"], p["in"], bool(p.get("required"))]
                for p in op.get("parameters", []))
    return out


def test_http_routes_and_parameters_as_in_1_3_1(monkeypatch):
    monkeypatch.delenv("CINE_REC_API_KEYS", raising=False)
    old, new = _check_or_record("openapi", _openapi())
    for route, params in old.items():
        assert route in new, f"{route} is gone"
        now = {p[0]: p for p in new[route]}
        for name, where, required in params:
            assert name in now, (route, f"lost parameter {name}")
            assert now[name][1] == where, (route, name, "moved")
            assert now[name][2] == required, (route, name, "required changed")
        was = {p[0] for p in params}
        newly_required = [p[0] for p in new[route] if p[0] not in was and p[2]]
        assert not newly_required, (route, newly_required)


# --- the database ---------------------------------------------------------

SCHEMA_FILES = ("cine_rec_engine/sql/schema.sql", "cine_rec_engine/sql/user_data.sql",
                "docs/schema.sql", "docs/user_data.sql")


def _schema() -> dict:
    return {f: _sha256(SOURCE_ROOT / f) for f in SCHEMA_FILES}


def test_schema_files_as_in_1_3_1():
    """`cine-rec init` applies cine_rec_engine/sql/*; docs/ holds the same
    files for psql. Byte-identical to 1.3.1: a database 1.3.1 made is the
    one 1.4.0 expects, with nothing to migrate."""
    old, new = _check_or_record("schema", _schema())
    assert new == old


class _RecordingPool:
    """Answers every statement with nothing and remembers it: what does a
    service with no layer touch at startup?"""

    def __init__(self):
        self.sql: list[str] = []

    def acquire(self):
        return _Conn(self)

    async def fetch(self, sql, *args, **kwargs):
        self.sql.append(sql)
        return []

    async def fetchrow(self, sql, *args, **kwargs):
        self.sql.append(sql)
        return None

    async def fetchval(self, sql, *args, **kwargs):
        self.sql.append(sql)
        return None

    async def execute(self, sql, *args, **kwargs):
        self.sql.append(sql)
        return "OK"


class _Conn:
    def __init__(self, pool):
        self.pool = pool

    async def __aenter__(self):
        return self.pool

    async def __aexit__(self, *exc):
        return False


@pytest.mark.skipif(RECORD, reason="a 1.4.0 property: 1.3.1 had no layers")
async def test_no_layer_means_no_layer_table(monkeypatch):
    """With CINE_REC_LAYERS unset the service loads no layer and starts
    without reading or creating a layer's tables (cine_rec_layer_*, ext_*),
    so a 1.3.1 database needs nothing new."""
    from cine_rec_engine import RecommendationService

    async def register_vector(_conn):
        return None

    monkeypatch.setattr("pgvector.asyncpg.register_vector", register_vector,
                        raising=False)
    pool = _RecordingPool()
    svc = RecommendationService()
    try:
        await svc.initialize(pool)
    except Exception:
        pass  # an empty fake catalog; what matters is what was asked of it
    touched = [s for s in pool.sql if _LAYER_TABLE.search(s)]
    assert not touched, touched
    assert svc.layers.empty and svc.layers.names == ()
    assert svc.layers.feature_space.ext_names == ()
