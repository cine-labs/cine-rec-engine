# RFC — Layers: injected extension points and the find_similar pipeline

Status: proposed (2026-12-20) · scope: next minor · the implementation
guide ships with the code as `docs/layers.md`.

## Summary

`find_similar` becomes a pipeline of nine stages with defined extension
points, and next to the 28 fixed core features there is a separate
**extension vector** that layers fill. The core, the golden files and
the Rust extension do not move, so all of this is buildable without
breaking an existing test.

Five kinds of components cover every layer you might want to add:

- **FeatureProvider** — a new per-pair (seed, candidate) feature, for
  example "similar directing style".
- **RecallChannel** — a new source of candidates, for example "directors
  with a similar profile".
- **Enricher** — extra data for seeds or candidates before scoring, one
  query for the whole list.
- **Reranker** — an ordering or diversity pass after scoring, for
  example a penalty on a lead actor that returns too often.
- **EmbeddingSpace** — a new vector space; the generalization of
  `REC_MODELS`.

Decisions, adopted as the original spec recommended:

1. **How an external feature enters the score.** Outside the core:
   `score = core + Σ wᵢ·fᵢ`. Widening the 28 features themselves would
   force a Rust port and a golden regeneration for every addition.
2. **How much to trust a layer.** A layer runs in-process as plain
   Python with no sandbox, but is loaded only when its name is on an
   explicit list (`CINE_REC_LAYERS`). A layer that belongs to someone
   else runs behind `RemoteLayer` (HTTP, no code on your side).
3. **How much person data to store.** The profile matrices need more
   than 5 cast members and 5 crew jobs per title, so the ingest gets two
   knobs: `CINE_REC_CAST_TOP_N` (default 5) and
   `CINE_REC_CREW_JOBS_EXTRA`. The core cuts to 5 on every path, in
   Python and in Rust, so today's scores do not change.

Standing principles every part inherits: **zero-cron**, **seed-primary
personalization**, **user-agnostic shared cache**, **degrade, never
fail**, and **published weights only** — a layer never becomes a reason
to publish tuning data or methodology.

## 1. Today

The engine already has seams, each limited to changing parameters —
none lets you add logic.

| Seam | Where | You can | You cannot |
|---|---|---|---|
| Embedding spaces | `model_spaces.REC_MODELS` | register a `vector` column on `tmdb_media` and a cosine weight | a space that is not on the catalog tables, or a space of people |
| Weights file | `CINE_REC_WEIGHTS` + `CINE_REC_SCORER=learned` | change the weight of any of the 28 features | add a feature: `_load_learned_weights` drops every name outside `FEATURE_NAMES` |
| Outside candidates | `extra_candidates` / `extra_factory` | inject candidate rows into the pool, with `via` to bypass the genre gate | a channel the engine knows, measures and merges on its own; only the caller can pass them |
| Private table | `tmdb_cinematic` | fill the 5 reserved features (narrative, pacing, arc) | anything beyond the fixed columns |
| Table map | `tables.py`, `CINE_REC_SCHEMA_MAP` | map a logical name to a physical one | a new logical table: `LOGICAL_TABLES` is a fixed frozenset |

What locks the engine:

- `FEATURE_NAMES` and `HEURISTIC_WEIGHTS` are fixed in `service.py`;
  `_py_score_pair_fast` is a dot product with hard indices `w[0]`…`w[27]`.
- The optional Rust extension replaces the hot loop at runtime
  (`_scoring_accel.install` rebinds `_entity_profile`, `_score_pair_fast`
  and `feature_vector`; Python ≥ 3.12 only). A feature inside that loop
  is a Rust port.
- Two parity locks. `tests/golden_feature_vectors.json` pins
  `feature_vector` exactly and the fast path to ≤ 1 ULP. `rust/service`
  is a full port of the compute path, checked against Python in CI
  (`tests/integration/test_service_rs_parity.py`); runtime Python never
  calls it.
- `find_similar` is one function of 753 lines, with nine numbered steps
  and two recall channels as nested functions.
- `eval/tune_weights.py` builds 22-dimensional rows from the bundled
  `feature_names`; `explain.py` zips `FEATURE_NAMES` with the vector.
- The ingest keeps 5 cast members (`CAST_TOP_N`) and 5 crew jobs
  (`CREW_JOBS`); `tmdb_people` carries only `id` and `name`.

## 2. Principles

1. **The core does not move.** The 28 features, `HEURISTIC_WEIGHTS`, the
   golden files and the Rust extension stay exactly as they are. A layer
   never touches them.
2. **Extension vector.** Every (seed, candidate) pair has a core vector
   of 28 values and an extension vector of variable length that the
   layers fill. The score is `core(w_core) + Σ w_ext·f_ext`.
3. **Degrade, never fail — for layers too.** A layer that raises,
   overruns its budget or misses a table switches only itself off, is
   logged and counted, and the request continues.
4. **Every key is `(id, media_type)`.** Every layer-facing type uses
   `MediaKey`, so the TMDB id collision never repeats in new code.
5. **No global state.** Everything a request needs travels in one
   object (`SimilarState`), not in the locals of a giant function.
6. **Whatever can be turned on can be turned off.** A layer loads only
   when it is on the explicit list, and every layer enters the cache key
   with its version.

## 3. The pipeline

Each stage is a small async function that takes a `SimilarState` and
updates it. Where the table says *extension point*, the layers run too.

| # | Stage | What it does | Extension point |
|---|---|---|---|
| 1 | **resolve** | normalize seeds, media types, the 20-seed cap, validation of filters / explore / sync mode, cache key | — |
| 2 | **cache_lookup** | on a hit, jump straight to stage 9 | — |
| 3 | **load_seeds** | seed info, cinematic tags, TMDB sync | Enricher, `scope="seed"` |
| 4 | **recall** | the four core channels plus every layer channel, in parallel; then the merge and dedup in a fixed order | RecallChannel; the KNN channel reads a selected EmbeddingSpace on the layer's own table |
| 5 | **prefilter** | session filters and `optimize_candidate_selection` | — |
| 6 | **enrich** | `enrich_candidates_batch`, semantic similarity, outside candidates | Enricher, `scope="candidate"`; EmbeddingSpace |
| 7 | **score** | the core score (Python or Rust) plus the extension vector | FeatureProvider |
| 8 | **rerank** | same-story dedup, auteur decay, genre-mismatch decay, MMR; then rounding and the cache store | Reranker, `stage="pre_cache"` |
| 9 | **personalize** | watched filter, tilt, exploration or media-type balance, noise | Reranker, `stage="post_cache"` |

```
cine_rec_engine/
  find_similar.py          # shim: re-exports the old names, find_similar calls the pipeline
  similar/
    state.py               # SimilarRequest (frozen input), SimilarState (mutable state)
    resolve.py             # stage 1 + build_cache_key
    cache_io.py            # stages 2 and the store, incl. _reweight_from_raw
    seeds.py               # stage 3
    recall.py              # the four core RecallChannels + assemble_pool
    enrich.py              # stages 5–6
    score.py               # stage 7: the scoring loop, core + extension
    rerank.py              # stage 8: dedup, auteur, genre, MMR as Reranker stages
    personalize.py         # stage 9: one function for both paths
    shaping.py             # pure list shaping: balance, noise, seed weights
    seam.py                # call-time lookups of the names tests and benchmarks patch
    pipeline.py            # find_similar itself
  layers/
    api.py                 # the protocols and dataclasses
    registry.py            # loading: entry points, env, code, paths
    config.py              # the JSON config file
    features.py            # FeatureSpace: names, weights, labels
    spaces.py              # Embedding spaces: binding, the startup check, a layer table's queries
    storage.py             # layer tables and migrations; what startup asks of them
    jobs.py                # build jobs: their order, the watermark, the record of every run
    tokens.py              # what the layers add to the cache key; the data tokens it read
    runtime.py             # budgets, error isolation, breaker, metrics
    hooks.py               # how the pipeline calls the layers: one function per extension point
    remote.py              # RemoteLayer
    testing.py             # the contract test kit
```

`find_similar.py` stays as a shim: `service.py`, `user_context.py`,
`bench_e2e` and the tests import names from it, and the tests patch
`_get_cache`, `_dispatch_seed_sync`, `_balance_by_media_type`,
`_apply_noise`, `_mmr_order` and `_dedup_same_story` there. The pipeline
resolves those names through the shim at call time.

## 4. The layer API

A layer is one `Layer` object that returns any combination of the five
component kinds. The interfaces are `typing.Protocol`s, so a layer does
not inherit from an engine class. `LayerBase` implements every method
as empty; a layer with one feature writes only `features()`.

```python
MediaKey = tuple[int, str]        # (tmdb_id, media_type) — always both

@dataclass(frozen=True)
class LayerContext:
    pool: asyncpg.Pool
    request: SimilarRequest       # seeds, filters, model_key — read-only
    config: Mapping[str, Any]     # the layer's "config" object from the config file
    cache: CacheClient | None
    deadline: float               # time.monotonic() by which the hook must finish
    table: Callable[[str], str]   # logical name -> physical name
    fetch: Callable[..., Awaitable[list]]   # read-only, statement_timeout-bounded

@dataclass(frozen=True)
class Entity:                     # one side of a pair (seed or candidate)
    key: MediaKey
    info: Mapping[str, Any]       # the core's fields (genres, cast_ids, ...) — read-only
    ext: Mapping[str, Mapping[str, Any]]   # ext[layer_name]: what the Enrichers wrote
    via: str | None               # the channel that recalled the candidate

class Layer(Protocol):
    name: str                     # unique, ^[a-z][a-z_]*$
    version: str                  # semver — enters the cache key
    api_version: int              # the layer API the layer was written against (1)
    reads_user_data: bool         # default False: user_id is None in the context

    def features(self) -> Sequence[FeatureProvider]: ...
    def channels(self) -> Sequence[RecallChannel]: ...
    def enrichers(self) -> Sequence[Enricher]: ...
    def rerankers(self) -> Sequence[Reranker]: ...
    def spaces(self) -> Sequence[EmbeddingSpace]: ...
    def migrations(self) -> Sequence[Migration]: ...
    def jobs(self) -> Sequence[Job]: ...
    async def setup(self, pool, config) -> None: ...   # once, at initialize
    async def cache_token(self, pool) -> str: ...      # data version, e.g. max(updated_at)
    def describe(self, seed: Entity, cand: Entity,     # optional: a line for the why
                 feature: FeatureSpec) -> str | None: ...
```

`describe` is optional like `tables()`, and for the same reason: a layer
written without it stays a `Layer`. When a list or a pair is explained
and one of the layer's features is among the reasons, the engine asks
the layer what it has to say about it for that pair, and shows the line
in place of the feature's label — "same directing themes: revenge,
heist". `None` or an empty line keeps the label; so does a failure.

`ctx.pool` is not the service's pool. It is a read-only facade with the
same `fetch`, `fetchrow` and `fetchval` an asyncpg pool has, so a layer
written against a pool works unchanged — every query still runs inside
a read-only transaction with a statement timeout (section 7).

**Names.** A layer name is lower-case letters and underscores, without
digits: its tables become `{t_<layer>__<table>}` placeholders, and the
placeholder grammar (`\{t_([a-z_]+)\}`, mirrored byte for byte by the
Rust table map) admits nothing else. Component names (features,
channels, rerankers) may contain digits.

### FeatureProvider

```python
@dataclass(frozen=True)
class FeatureSpec:
    name: str                 # local, e.g. "director_style"; full name "person_dna.director_style"
    label: str                # for the why: "similar directing style"
    default_weight: float     # the weight when no weights file says otherwise
    boring: bool = False      # hidden from the why, like the core's near-constant features
    lo: float = -1.0          # declared range: out-of-range values are clipped, NaN becomes 0
    hi: float = 1.0

class FeatureProvider(Protocol):
    specs: Sequence[FeatureSpec]
    requires: frozenset[str]          # ext keys it reads, e.g. {"person_dna.director_vec"}
    needs_core_vector: bool = False   # the engine also passes the 28 core values (expensive)
    offload: bool = False             # run compute_batch in a worker thread
    def compute_batch(self, seeds: Sequence[Entity], cands: Sequence[Entity],
                      pair: PairInputs) -> Array: ...    # shape (S, C, len(specs))
```

- The interface is per matrix, not per pair, because this is the hot
  part: 20 seeds × up to 300 candidates. `Array` is a nested list or an
  ndarray — the engine's own math is pure Python, numpy stays a
  dependency of the layer that wants it. `PairwiseFeature` is a
  convenience wrapper for `compute(seed, cand) -> list[float]`.
- `PairInputs` carries `overview_sim` for every pair (already computed
  in stage 6) and the core vector when `needs_core_vector` is set.
- The core's genre gate applies to the extension as well: a pair the
  core gate rejects gets no extension features.

### RecallChannel

```python
class RecallChannel(Protocol):
    name: str                 # full name: "<layer>.<name>"
    gate_exempt: bool         # True = the candidates bypass the genre gate
    order: int                # position in the merge; the core channels are 0–3, layers start at 100
    max_per_seed: int = 60
    async def recall(self, ctx: LayerContext,
                     seeds: Sequence[Entity]) -> Sequence[Sequence[Recalled]]: ...

@dataclass(frozen=True)
class Recalled:
    key: MediaKey
    score: float | None = None    # kept in ext[layer]["recall_score"] for FeatureProviders
```

- A channel returns one list per seed, in the order of `seeds`. An item
  is a `Recalled`, a `(key, score)` pair, or a bare key. Anything else —
  another count of lists, something that is not a list, a key that is
  not a pair, a score that is not a finite number — is a failure of
  shape (`as_recalled` raises `LayerValueError`): the channel adds
  nothing and is counted under `channel:<name>`.
- At most `max_per_seed` items are read per seed, the seeds themselves
  are dropped, and a key recalled by several seeds is one row carrying
  its best score.
- A channel returns keys only. The engine completes the rows (title,
  genres, votes, …) with one query, `hydrate_candidates`, for every
  channel at once, so a layer never needs the shape of `tmdb_media`.
  Hydrated rows that do not exist in the catalog are dropped. Should
  that query fail, it is the engine's own failure: nothing is added and
  the layer is not blamed.
- The channels run in parallel with the core's four. Their columns join
  the merge after the core's, by `order` and then by registry order, and
  the core's row wins an id that both recalled. Each appears under its
  full name in the `channels` section of the metrics.
- `via` for a layer candidate is `"ext:<layer>.<name>"` when
  `gate_exempt`, else `None`. The prefix avoids a collision with
  `"tmdb"`, `"director"` and `"writer"`, which have a meaning to the core.
- **Reserved intake.** The core's prefilter keeps at most 105
  via-tagged rows, and layer rows arrive last in that list. `prefilter`
  therefore runs the core selection on the core rows unchanged and then
  appends, per layer channel, up to `recall_reserve` rows (default 30,
  `RECALL_RESERVE`) that pass the rating floor — and, for a channel
  that is not `gate_exempt`, the genre gate, since the scorer would
  answer 0 for the others. With no layer channel the result is
  identical to today.

### Enricher

```python
class Enricher(Protocol):
    name: str
    scope: Literal["seed", "candidate", "both"]
    provides: frozenset[str]      # the keys it writes to ext[layer]
    async def enrich(self, ctx: LayerContext,
                     keys: Sequence[MediaKey]) -> Mapping[MediaKey, Mapping[str, Any]]: ...
```

One call per request with all the keys together. A seed Enricher runs in
stage 3. A candidate Enricher runs in stage 6 over the **final** pool —
after the outside candidates are merged — so a candidate that arrived
late still gets its data.

### Reranker

```python
class Reranker(Protocol):
    name: str
    stage: Literal["pre_cache", "post_cache"]
    order: int                      # where it runs among the engine's steps
    replaces: str | None = None     # an engine step it stands in for
    def rerank(self, ctx: LayerContext, rows: list[ResultRow]) -> list[ResultRow]: ...
```

- May change scores, reorder and drop rows. May not add a row that was
  not in the list: it has no core score and no `raw_per_seed` entry.
- It is handed copies of the rows, and the list it returns replaces
  them; editing the rows in place and returning them, or returning
  `None`, counts the same. A row that was not handed, a row twice over,
  or a score that is not a finite number is a failure of shape: the
  list stays as it was, edits included.
- `pre_cache` runs in stage 8, among the engine's own steps, by
  `order` — `CORE_RERANK_PARTS`: dedup 100, auteur decay 200, genre
  mismatch 300, MMR 400. Equal orders keep the engine's step first,
  then the registry's order. Its result is stored in the shared cache,
  so it must be deterministic and must not depend on the user.
- `post_cache` runs in stage 9: after the user's own pass (the watched
  filter and the tilt) and before the limit is applied, so the limit
  keeps its meaning — on every request a cache hit answers too, since
  what it does is never stored. It sees the user only when the layer
  declares `reads_user_data`.
- To stand in for an engine step (another MMR, for example) a
  `pre_cache` reranker declares `replaces="core.mmr"`: that step does
  not run and the reranker takes its place, whatever its own `order`.
  Only `pre_cache` can replace. The engine refuses a `replaces` that
  names no engine step, and two layers that replace the same step.
- One limit, older than the layers: a cache hit that is re-weighted
  (`seed_weights` given) recomputes every score from the raw per-seed
  ones, and what stage 8 multiplied in is not in them — the engine's
  decays and a reranker's alike.

### EmbeddingSpace

```python
@dataclass(frozen=True)
class EmbeddingSpace:
    key: str                         # registered as "<layer>.<key>" in the layer space registry
    column: str
    table: str = "tmdb_media"        # logical name; the layer's own table is allowed
    key_columns: tuple[str, str] = ("id", "media_type")
    cosine_weight: float | None = 10.0
    dim: int | None = None           # checked against the column at setup
```

The generalization of `REC_MODELS`, with one deliberate difference: a
layer space is **not** registered in `REC_MODELS`. `REC_MODELS` keys are
selectable through `/set_model` and `vector_space=`, and the user-vector
path resolves those keys to columns on the catalog tables — a space that
lives in a layer table would break it. Layer spaces sit in the layer
registry under their full name, and `find_similar` is what takes one:
`rec_model="<layer>.<key>"` over HTTP as `GET /v1/similar?model=<layer>.<key>`.
The user-vector row (`/v1/recommend`, `recommend_for_user`) does not
take a layer space: it builds its vector from the catalog's own columns,
and answers 400 when asked for one.

Selected, a space does what a registered model does. The KNN channel
recalls in it, the cosine feature is computed in it, and
`cosine_weight` is that feature's weight — `None` leaves it unscored
(recall runs, the feature counts 0). The request's cache key carries
the space's name. A space that startup switched off is not selected:
the engine's own space answers, as it does for an unknown name.

Where the column lives decides who reads it:

- **On the catalog** — `table` is `tmdb_media`, `tmdb_movies` or
  `tmdb_tv` — the engine's own queries read it under its column, exactly
  as they read a registered model's. `generate_knn_candidates` and
  `semantic_overview_similarity_batch` do not change. The cosine query
  unions both fact tables, so the column has to be on both.
- **On any other table, the layer's own included**, keyed by
  `key_columns` — the two queries in `layers/spaces.py` read it: the
  titles nearest to a seed, and the cosine of every (seed, candidate)
  pair. They return keys and similarities; the rows come from the
  catalog through `hydrate_candidates`, so the layer's table needs
  nothing but its key and its vectors. A seed is read from that table
  too: a vector given in `seed_vectors` (the by-text seed) is not
  consulted there.

A space of people (a director embedding, for example) is not an
EmbeddingSpace: it is internal layer data that the layer's
FeatureProvider reads.

### Storage, migrations, jobs

```python
@dataclass(frozen=True)
class Migration:
    id: str                       # "0001_init", lexicographic order
    sql: str | Callable[[asyncpg.Connection], Awaitable[None]]

@dataclass(frozen=True)
class Job:
    name: str                     # "build_profiles"
    run: Callable[..., Awaitable[JobReport]]
    depends_on: tuple[str, ...] = ()   # jobs of the same layer that run first
```

The engine calls `run(pool, since, config)`: the real pool — a job is
the only place a layer writes — the time of the previous successful run
(`None` on a full build) and the layer's `config` object.

### A layer over HTTP

`RemoteLayer(url, manifest)` is an endpoint as a layer: no code of it
runs in the engine's process. `manifest` is what the endpoint serves —
its Enrichers, recall channels, FeatureProviders and Rerankers, each
with the attributes the registry checks — as an object or as the path of
a JSON file; `RemoteLayer.discover(url)` asks the endpoint for it.

| Request | Body | Answer |
|---|---|---|
| `GET {base}/manifest` | — | the manifest |
| `GET {base}/token` | — | `{"token": "…"}`; 404 when it has none |
| `POST {base}/enrich` | `{"enricher": name, "keys": [[tmdb_id, media_type], …]}` | one payload or `null` per key |
| `POST {base}/recall` | `{"channel": name, "seeds": [[tmdb_id, media_type], …]}` | per seed, a list of `[tmdb_id, media_type, score?]` |
| `POST {base}/features` | `{"provider": index, "seeds": [entity], "cands": [entity], "overview_sim": [[…]], "core_vectors": [[…]] or null}` | `[seed][candidate][spec]` |
| `POST {base}/rerank` | `{"reranker": name, "rows": [row, …]}` | the rows, reranked |

An `entity` is `{"key", "ext", "via", "info"}`; `info` holds only the
fields of the core's row that the provider declares in the manifest's
`info` — a provider reads what it says it reads.

Every call runs under the same budget and breaker as a local layer's,
and one the engine gives up on is taken off the wire too. What the
endpoint answers is checked as a local layer's answer would be: a wrong
shape is a failure of shape, a status that is not success a failure. The
token enters the cache key like any layer's.

At `setup` the endpoint is asked for its manifest and compared with the
engine's copy: one that serves another layer — another version, another
feature in another order — fails the layer, since its answers would be
read wrong. An endpoint that cannot be reached at all does not: the
layer loads, and its hooks fail and recover behind the breaker.

Nothing else crosses the wire: no SQL, no request context, no user — a
remote layer is never shown one. Tables, migrations, jobs and embedding
spaces are the endpoint's own business, and `describe` is not offered. A
token is sent as a bearer token; neither it nor custom headers are
logged.

## 5. Registration and configuration

A layer is installed as an ordinary pip package and declared through an
entry point, but it loads only if its name is in `CINE_REC_LAYERS`.
Anyone can publish a layer without touching this repo, and installing
one runs no code.

Three ways to register:

1. **A package** (the normal way):
   ```toml
   [project.entry-points."cine_rec_engine.layers"]
   person_dna = "cine_rec_person_dna:LAYER"
   ```
2. **From code.** `RecommendationService(layers=[MyLayer()])`, or
   `layers.register(MyLayer())` before `initialize`. For notebooks,
   tests and embedders that use the engine as a library.
3. **A local file.** `CINE_REC_LAYER_PATHS=/opt/layers/mood.py:LAYER`,
   for development and for private layers. The file makes the layer
   *available*; its name still has to be in `CINE_REC_LAYERS`, so one
   switch decides what is on. A file wins over an installed package of
   the same name — it is the development override.

| Variable | Meaning |
|---|---|
| `CINE_REC_LAYERS` | comma-separated layer names to enable; the order breaks merge ties; `*` loads everything installed and is for development only |
| `CINE_REC_LAYERS_CONFIG` | path to the JSON config file |
| `CINE_REC_LAYER_PATHS` | comma-separated `path.py:NAME` entries; each layer still needs its name in `CINE_REC_LAYERS` |
| `CINE_REC_LAYERS_STRICT` | `1` (default): an explicitly enabled layer that fails validation stops startup; `0`: warn and skip the layer |
| `CINE_REC_LAYERS_AUTO_MIGRATE` | `1`: run pending layer migrations at startup |
| `CINE_REC_LAYERS_BUDGET_MS` | total layer budget per request (default 40) |

The config file is JSON, like `CINE_REC_SCHEMA_MAP` (Python 3.10, the
package floor, has no `tomllib`). Each layer gets its own section:

```json
{
  "person_dna": {
    "timeout_ms": 40,
    "weights": {"director_style": 2.5, "cast_persona": 1.0},
    "config": {"min_credits": 3},
    "db_role": "cine_rec_layer_person_dna"
  }
}
```

`weights` here are the deployment default. A learned weights file
(`CINE_REC_WEIGHTS`) overrides them.

**Without a request.** The offline tools — the public tuner, the
benchmark — build the registry a server builds, with its validation, and
pass two things of their own:
`build_registry(..., default_settings=…, request_budget_ms=…)` stands
in for a layer the config file says nothing about, and for what the
layers may take together, so that a fit or a measurement is never cut
short for being slow. The tuner keeps a server's strictness; the
benchmark runs as under `CINE_REC_LAYERS_STRICT=0`, since one layer must
not stop the measurement of the rest.

**Validation at startup.** The registry is built in
`RecommendationService.initialize`, never at import — the module-level
weight globals are computed before anything can know which features
exist. Startup checks:

- layer, feature and channel names are unique and well-formed;
- `api_version` is supported;
- every key in `requires` has an Enricher that provides it;
- no two layers replace the same core component;
- the layer's migrations have run (section 7).

An embedding space is checked against the database at the same moment
and is the one thing that does **not** fail a layer: a space whose table
or column is missing, whose column is not a `vector`, or whose dimension
differs from the declared one is switched off with a warning. The layer
loads, and a request that selects the space gets the engine's own.
`person_dna` declares its `crew` space unconditionally while the column
exists only when its build wrote it (section 15).

A layer that was enabled explicitly and fails validation stops startup,
exactly like a wrong table map in `init_db.check_schema`.
`CINE_REC_LAYERS_STRICT=0` turns that into a warning and skips the
layer. A runtime error never stops a request.

Enabled *explicitly* means: given in code, or named in
`CINE_REC_LAYERS`. A layer that came in through `*` is never explicit —
its failure is a warning even in strict mode, and `*` must not be able
to stop a startup. A name in `CINE_REC_LAYERS` that matches no installed
layer counts as a failed explicit layer. A config file that cannot be
read is always fatal, whatever the strictness, like a wrong table map.
When one layer is dropped, the rest are checked again: a feature that
needed that layer's Enricher is reported too.

**CLI and HTTP.**

- `cine-rec layers list [--all] [--json]` — what is installed, what is
  enabled, version and status. No database is opened, and a layer that
  is not enabled is not imported — installed is not enabled — unless
  `--all` asks to see the rest too. The exit code is 1 when an enabled
  layer cannot stand on its own.
- `cine-rec layers check [--json]` — the startup validation, without a
  server: discovery, each layer's `setup`, and the migrations' verdict.
  Unlike a server in strict mode it does not stop at the first layer
  that cannot load: every one is reported with why, and the exit code
  is 1 when one was skipped.
- `cine-rec layers migrate [name]` and `cine-rec layers drop <name>`
  (`--yes` required).
- `cine-rec layers build <name> [--full]` — runs the layer's jobs in
  dependency order.
- `cine-rec layers explain <seed> <cand>` — one pair, feature by
  feature: the core's 28 and the layers', each with its value, weight
  and what it adds. A title is an id, or `id:tv`. `--json` prints the
  report; `--all` lists the core's features that add nothing too.
- `cine-rec layers new <name>` — a project template.
- `/health` lists the layers and their status: each loaded one is `ok`,
  or `degraded` with the hooks a breaker has switched off, and each one
  skipped at startup appears with why. A layer never changes the
  probe's status code — it degrades the answers, not the service.
  `/metrics` adds, per layer and hook, the calls by outcome and their
  time, `cine_rec_layer_loaded` for each loaded layer and
  `cine_rec_layer_circuit_open` for each hook switched off right now,
  next to the existing channel coverage.

## 6. Features and weights

The feature space becomes an object, `FeatureSpace`, built at startup
from the 28 core names plus the extension names of the enabled layers.
`FEATURE_NAMES` stays as it is and describes only the core.

```python
@dataclass(frozen=True)
class FeatureSpace:
    core_names: tuple[str, ...]        # FEATURE_NAMES, 28, never changes
    ext_names: tuple[str, ...]         # "person_dna.director_style", ... in a fixed order
    core_weights: list[float]          # exactly today's HEURISTIC_ACTIVE_LIST
    ext_weights: list[float]
    labels: Mapping[str, str]          # FEATURE_LABELS + the FeatureSpec labels
    boring: frozenset[str]             # the core's near-constant features + boring specs
    providers: tuple[BoundProvider, ...]   # provider + its index range in the extension
```

The order of `ext_names` follows the layer order in `CINE_REC_LAYERS`,
then the spec order inside each layer. The order is part of the
contract: a weights file and a layer's own golden file depend on it.
Offline callers of the scoring functions get a module-level core-only
`FeatureSpace`, so `_score_candidate_vs_seed` and the evaluation tools
keep working without a service instance.

### Scoring

```
score(s, c) = core(s, c) + Σ_j w_ext_j · f_ext_j(s, c)
```

- `core` is what `_score_pair_fast` returns today, in Python or in Rust,
  unchanged.
- The genre gate is evaluated once in Python before scoring
  (`gate_passes`, the same logic as the core scorer). A pair that fails
  the gate gets no extension. Without this, "failed the gate" and "core
  score 0" are indistinguishable — both return `0.0`.
- `score > 0` stays, on the full score. `raw_per_seed` keeps the full
  score, so `_reweight_from_raw` keeps working on a cache hit.
- The stage takes the extension as one number per pair —
  `SimilarState.ext_scores`, shape (seeds, candidates): the features
  in range, times their weights, summed, and 0 where the genre gate said
  no. `layers.hooks.compute_features` builds it right before the loop,
  so the hot loop itself adds one float. Without it the stage does not
  change at all, not even the order of its float operations.
- When every extension weight is 0 the providers do not run: the sum is
  0 whatever they would return, and a layer at its default weights costs
  nothing. Nor does a provider whose `requires` no entity carries — an
  Enricher that failed leaves its features at 0, which is what it would
  compute from nothing.
- With no layers the extension is empty and the addition never runs:
  the float operation order is identical to today.

### Weight precedence

For every extension feature, highest first:

1. the learned weights file (`CINE_REC_WEIGHTS` with
   `CINE_REC_SCORER=learned`);
2. the layer's `weights` in the config file;
3. `FeatureSpec.default_weight`.

Core weights continue exactly as today, including `REC_ENSEMBLE_CONFIG`
and the per-request model's `cosine_weight`.

### The weights file

- `weights` and `feature_names` accept dotted names:
   `"person_dna.director_style": 2.1`.
- A new `"layers": {"person_dna": "1.2.0"}` field records the layer
  versions the file was fitted against. A different version at runtime
  logs a warning and still applies the weights.
- The core's part of the file is read where it always was, at import of
  `service`, and loads exactly as today for a file without dotted names —
  the `weights.json` compatibility rule in `docs/stability.md`. The
  layers' part is read when the registry is built, which is the first
  moment the extension names are known: a dotted name no enabled layer
  provides is dropped with a warning, and so is a weight that is not a
  finite number.
- `eval/tune_weights.py` grows a `--layers` flag (default: whatever
  `CINE_REC_LAYERS` says), runs the layer Enrichers over the judgment
  file's titles, appends the extension features to every row, and writes
  the full names plus the `layers` field. The tool stays generic: your
  judgments and your fitted numbers stay out of this repo. As settled
  when it was built:
  - `--no-layers` fits the core alone, whatever the environment
    enables. `--tune-blend` and layers take separate runs: one fits the
    core's blend, the other the layers' features.
  - The layers load as a server loads them — the same validation, the
    same strictness — but without a budget: a fit is not a request, and
    nothing is cut short for being slow.
  - The extension is computed through the pipeline's own hooks, for
    every seed × candidate pair the judgments name, with the genre gate
    applied: a pair it refuses gets nothing from the layers, as in a
    score.
  - The layers' features start at weight 0, after the public 22, and
    the report sets the fit beside the core fitted alone on the same
    split — "the layers: +0.03" is what they are worth on those
    judgments.
  - A layer that brings no feature changes nothing, and the report says
    so. One that cannot load ends the run as it would end a server's
    start. A hook that fails while the features are computed is a
    warning: its pairs carry zeros, and no weight is fitted from zeros.
    So is a layer whose features are 0 on every pair — what a layer is
    before its build ran, or without the key its Enricher provides.

### The why

- `explain_features` and `explain_contributions` take a `FeatureSpace`
  (optional; without one, the core alone) and zip its `names` against
  `core_vec + ext_vec`. Labels and the "boring" list come from the
  space; `explain.weights_of(space)` is every feature's weight by name —
  the core's as `ACTIVE_WEIGHTS` has them, the extension's from the
  space. The picks are the features that add most, the core's and the
  layers' together.
- `explain_results(pool, results, seed, layers=None)` runs the layer
  Enrichers over the seed and the results and computes the extension for
  each pair with the providers — one call per Enricher and per provider
  over the whole list, as the pipeline does, each under its budget.
  `RecommendationService.explain_results` passes its registry; the
  module-level three-argument call keeps working and is the core alone.
- A layer whose every weight is 0 is not computed for a result list: a
  zero is never among the picks. For one pair it is.
- The extension enters the why as it entered the score: a pair the genre
  gate refused gets nothing from the layers.
- The HTTP response's `why` gains the layer contributions, keyed by the
  full name — an additive field, not a breaking change. The label of a
  layer's feature is its `FeatureSpec.label`, or the line its layer's
  `describe` wrote for that pair.
- `explain_pair(pool, seed, cand, layers=None)` is one pair, feature by
  feature: the two titles, whether the genre gate let the pair through,
  what the core's features add up to and what the layers' do, and every
  feature with its value, weight and contribution, the largest first. It
  computes a layer at weight 0 like any other — this is where a layer
  being fitted is looked at. `cine-rec layers explain` prints it
  (`format_pair`), leaving out the core's features that add nothing
  unless asked for all of them.

## 7. Storage and schema

Each layer owns its tables in its own Postgres schema, with its own
migrations, and reads them on the request path only. The heavy
computation happens outside the request, in build jobs.

**A fourth, layer-derived data layer.** The three write-disjoint layers
of `AGENTS.md` stay; a layer's tables are a fourth:

- A layer reads the catalog and its own tables. A layer that needs user
  data declares `reads_user_data=True`.
- A layer writes only its own tables, and only from a build job.
- On the request path `ctx.fetch` — and `ctx.pool`, the read-only
  facade a layer is handed — runs each statement in its own READ ONLY
  transaction with a `statement_timeout` set from the hook's budget, and
  returns rows as dicts: a layer cannot write during a request, not even
  by mistake.

**Table names.**

- A layer names its tables with `tables()`: the local names it uses for
  them. The engine registers each before the layer's `setup` runs
  (`tables.register_layer_tables`); a layer without `tables()` has none
  the engine knows about, and its SQL addresses them as it always did.
- Default schema: `ext_<layer>`, e.g. `ext_person_dna.director_profile`.
- Each becomes the logical name `<layer>__<table>`, next to the fixed
  core `LOGICAL_TABLES` — which stays the engine's own.
- The SQL placeholder is `{t_<layer>__<table>}` (double underscore), in a
  migration, in `setup`, and on the request path: `ctx.fetch` and
  `ctx.pool` resolve it as every engine statement's.
- The tables can be remapped in `CINE_REC_SCHEMA_MAP` — or
  `CINE_REC_TABLE_<LAYER>__<TABLE>` — like the core tables. The map may
  name a layer's table before any layer is registered, so one map serves
  every layer a deployment might enable, and `check_schema` verifies a
  mapped one the same way as a core table's.

**Migrations.**

- One tracker table for all layers:
  `cine_rec_layer_migrations(layer, migration_id, checksum, applied_at)`.
- Each migration runs in one transaction and is recorded as it commits.
  A string runs as a statement batch with no arguments; a callable gets
  the connection. They run in the lexicographic order of their ids, under
  one advisory lock, so two processes bringing up one deployment cannot
  apply the same step.
- The checksum is the SHA-256 of the SQL — of a callable's source. A
  migration that ran with another checksum is refused and nothing is
  applied for that layer: put back the SQL that ran and add a new
  migration for the change.
- `cine-rec layers migrate` runs them, for the enabled layers. At
  startup the engine only checks: a layer with a migration that has not
  run, or one that changed since, is a layer that failed to load — which
  stops startup when the layer was enabled explicitly. With
  `CINE_REC_LAYERS_AUTO_MIGRATE=1` startup applies them instead.
- `cine-rec layers drop <name> --yes` removes a layer's declared tables
  and its record, where the map put them. The layer's default schema
  goes only when nothing is left in it: what a layer kept without
  declaring it is not the engine's to remove.

**Build jobs.**

- `Layer.jobs()` returns the jobs; `cine-rec layers build [name]
  [--full] [--job NAME]` runs them in dependency order — each as soon as
  what it depends on has run, and in the layer's declared order wherever
  that leaves a choice.
- `run(pool, since, config)` gets the real pool (a job is the one place
  a layer writes, and its tables are reachable there by placeholder),
  the layer's `config` from the config file, and `since`: the watermark
  of what the job has already seen. It is the **start** of the job's own
  last successful run — a start, not an end, so rows that changed while
  it ran are seen again. `None` on a first run and with `--full`. What a
  job depends on does not move it: those run first in the same build,
  and its own last start already covers everything it has not seen.
- Every run is recorded in `cine_rec_layer_jobs` — layer, job, started,
  finished, `ok`, and what the job reported (or raised). A job that
  fails ends the build there: what depends on it would be built on
  nothing. Two builds of one layer do not overlap.
- Scheduling stays outside the engine (cron, a systemd timer, or right
  after `ingest refresh`), exactly like the ingest works today.
  Incremental updates follow `updated_at`, which the catalog fact tables
  already carry.
- At the end of a successful job the layer updates the value that
  `cache_token()` returns, so stale results leave the cache on their own.

## 8. Rust and parity

Layers run in Python only; the Rust extension keeps computing the core.

**`_scoring_rs`** (active at runtime) does not change. It still receives
28 weights and returns a core score.

- Never append extension weights to `HEURISTIC_ACTIVE_LIST`:
  `_scoring_accel` caches the scorer by the identity of that list
  object, and `PairScorer` requires exactly 28 entries.
- Stage 7 first computes `ext_scores` — one (S, C) matrix per request —
  and the existing loop then adds `ext_scores[si][ci]` to the core score.
- With no layers the addition never runs.
- A layer that needs compiled speed ships its own pyo3 extension inside
  `compute_batch`. The engine does not need to know.

**`rust/service`** (CI only) is a port of the compute path.

- Its stage functions are `recall_pool`, `assemble_pool`,
  `optimize_candidate_selection`, `enrich_pool`, `score_candidates`
  (which covers the scoring, the dedup and the auteur decays),
  `dedup_same_story`, `mmr_order` and `balance_by_media_type`. The
  Python stages take those names where the boundary is one-to-one.
- `test_service_rs_parity.py` always runs with `CINE_REC_LAYERS` empty,
  and its fixture asserts that.
- If `rust/service` ever becomes the runtime path, it must refuse to run
  with a layer enabled and fall back to Python.

**What is not done.** No feature is added to the 28 core features to
support layers. A feature that proves itself as a layer can join the
core deliberately in a minor release, with a regenerated golden file in
the same commit, as `AGENTS.md` requires.

## 9. Cache and performance

Every enabled layer enters the cache key, and every layer gets a time
budget beyond which it is skipped.

**The cache key** keeps its `:v=3` and gains one part, only when layers
are enabled: `:ly=<hash>`, 12 hex characters of a SHA-1 over each
layer's name, version, `cache_token()`, extension weights and config
hash. Without layers the key is identical to today, and the existing
cache keeps working after the upgrade.

- `cache_token()` is called at most once every 60 seconds per layer and
  kept in memory, so a finished build job empties the cache of stale
  results within a minute, with no query per request. A read runs on the
  request path under its own short budget: one that raises or is too
  slow keeps the previous token and is logged — a token is freshness,
  never a reason to fail or hold a request. A layer without the hook has
  the empty token.
- A result produced with a layer that failed or timed out in that
  request is *degraded* and is stored with a 60-second TTL instead of an
  hour, so the problem never sticks in the cache.
- The stored payload keeps its shape. Whatever a layer adds to a result
  row goes under `row["ext"][layer]` — except a key that a
  FeatureProvider `requires`: that is scoring input, and it reaches the
  scoring and nothing else, not the result list and not the cache.
  **The cache is JSON**: everything a
  layer writes there, and every `Recalled.score`, goes through a JSON
  round trip at runtime; a value that does not survive it is a layer
  error, not a silent string.

**Budgets** (defaults; `docs/performance.md` has the baseline — 47 ms
for a cold single-seed request, 74 ms for five seeds — calibrate
against `benchmarks/`):

| Layer stage | Default | On overrun |
|---|---|---|
| RecallChannel | 30 ms per channel | the channel is skipped for this request; the others continue |
| Enricher | 20 ms per call | its keys are missing; features that depend on them score 0 |
| FeatureProvider | 10 ms per `compute_batch` | its features score 0 for every pair |
| Reranker | 5 ms | the list stays as it was before it |
| All layers together | 40 ms of hook time per request | layers that have not run yet are skipped |

**How a budget is enforced.**

- Async hooks (channel recall, Enrichers, setup, jobs) run under
  `asyncio.wait_for` with their budget.
- `compute_batch` and `rerank` are synchronous and cannot be
  interrupted. With `offload=True` the hook runs in a worker thread
  under `wait_for`, and a late result is discarded. Without offload the
  budget is measured after the fact: an overrun zeroes the output and
  counts as a failure. The contract test kit checks the budget at test
  time, where it can be enforced.
- A layer that fails five times in a row, or more than 20% of at least
  20 calls within five minutes, is switched off for five minutes (a
  circuit breaker per layer and hook). After the five minutes one call
  is a trial: a failed trial reopens the breaker, a successful one
  closes it. A skipped hook is neither a success nor a failure.
- The request's budget is what the layers' hooks take together — not
  time on the wall. A hook that ran is charged what it took; the core's
  own work between two hooks is not charged, and a cache hit or a
  request that needs no layer work pays nothing. (A clock running from
  the first hook was tried first: the core recalls for 50 ms and more
  between the seeds' Enrichers and the candidates', and every hook after
  it — candidate Enrichers, FeatureProviders, Rerankers — came out
  `budget`, so on a real catalog a layer with a seed-side Enricher or a
  recall channel never scored.)
- A hook that was skipped — open breaker, nothing left of the budget —
  marks the answer degraded like a failure does: the result lacks a
  layer, so it is not kept for an hour.

Per-layer `timeout_ms` in the config file and
`CINE_REC_LAYERS_BUDGET_MS` override the defaults — that is where "no
hard ceiling" holds: a heavy layer gets a bigger budget.

**Measuring.**

- `pipeline.py` times every stage into a histogram in `/metrics`, with
  or without layers, so the cost of the decomposition itself is visible.
- `benchmarks/bench_e2e.py` takes `--layers NAMES` (or follows
  `CINE_REC_LAYERS`) and reports the stage timings. Its database is
  one-shot, so there the layers' migrations are applied with the schema
  and their tables are dropped with it; `--build-layers` runs their jobs
  once, in full, first. The report says which layer loaded (`LAYERS:`)
  and what each hook cost, with the calls that timed out or were skipped
  for the request's budget (`LAYER HOOKS:`). A layer that cannot load is
  skipped with its reason — the bench runs as under
  `CINE_REC_LAYERS_STRICT=0` — and the exit code is 1, so the numbers
  are never silently without a layer.
- `/metrics` reports, per layer and hook, `cine_rec_layer_calls_total`
  with `outcome="ok|error|timeout|overrun|shape|budget|open"` and
  `cine_rec_layer_ms_sum`; `cine_rec_layer_loaded` per loaded layer and
  `cine_rec_layer_circuit_open` per hook a breaker has switched off.

## 10. Tests, template, versioning, security

**Engine-side tests.**

1. **Zero layers.** The same request with an empty registry and with a
   `NoopLayer` (a zero-weight feature, a channel that returns empty
   lists, a Reranker that returns the list unchanged) must return an
   identical result.
2. **Faults.** Fake layers that raise, overrun, return NaN, return a
   wrong shape or add a row in a Reranker: the result is identical to
   the no-layer result, and the error metrics go up.
3. **The snapshot of the decomposition** — section 11.

**The contract kit.** `cine_rec_engine.layers.testing` gives a layer
author a base class:

```python
from cine_rec_engine.layers.testing import LayerContract
from cine_rec_person_dna import LAYER

class TestPersonDna(LayerContract):
    layer = LAYER
    fixtures = "demo"           # or "synthetic", the default, without a database
    budget_ms = 10              # what compute_batch may take over the whole matrix
    golden = "golden_ext.json"  # the layer's own record of its extension vectors, or None
```

It checks that names are well-formed and unique, that every `requires`
key is provided, that `compute_batch` returns the declared shape, in its
declared range (before the engine would clip it), and the same answer
twice, that a channel returns a list per seed with `(id, media_type)`
keys, that an Enricher answers only the keys it was asked for, that a
Reranker adds no row and a `pre_cache` one gives the same answer with a
user on the request, that the migrations apply and apply again as
nothing (with a database), and that `compute_batch` stays inside its
budget on 20 seeds × 150 candidates — the best of three calls. A check
with nothing to check is skipped and says so. A hook that reaches for
the database in a run that has none skips its check the same way.

With `fixtures = "demo"` the titles are the catalog's best-rated ones,
read through a `pool` fixture the layer's suite may replace with a
database of its own. `synthetic` needs nothing: the titles are made up,
so a layer can keep a golden file of its extension vectors there, in the
format of `tests/golden_feature_vectors.json` (`golden`), rewritten with
`CINE_REC_LAYER_GOLDEN_REGEN=1`.

Every check is also a plain function — `check_well_formed`,
`check_enricher`, `check_channels`, `check_providers`, `check_budget`,
`check_rerankers`, `check_pre_cache_rerankers_see_no_user`,
`check_migrations`, `check_golden` — for a suite that would rather call
one.

**Template.** `cine-rec layers new <name> [--dir DIR]` writes a project:
a `pyproject.toml` with the entry point, `<name>/layer.py` on
`LayerBase` with one feature that reads the titles themselves,
`<name>/migrations/0001_init.sql` with a table of the layer's own,
`tests/test_contract.py` on the kit, and a README with the steps. It
installs nothing and runs nothing. `examples/layers/same_language/` is
the smallest layer that changes a score, as a whole project: one feature
read off the titles, the contract kit as its tests, and nothing to
migrate or build. It is not copied from the template — the template is
a starting point with a table of its own in place; the example is the
least there is. (`person_dna` is not duplicated here: it lives in its
own repository, `cine-rec-person-dna`.)

**Versioning.** `cine_rec_engine.layers.API_VERSION = 1`; a layer whose
`api_version` is unsupported does not load. `layers.api` joins the
public API list in `docs/stability.md` as **provisional**: a breaking
change raises `API_VERSION`, and the engine supports 1 and 2 for two
minor releases, per the existing deprecation policy. A layer's own
version enters the cache key and the weights file.

**Security.** A layer that runs in-process is fully trusted code: it
sees the pool, the environment and the whole memory. Nothing can be
hidden from it, so the security is in what you enable.

- **Explicit list only.** Nothing installed loads on its own; `*` logs a
  warning at every startup.
- **Database rights.** A layer can declare `db_role` in the config file;
  `ctx.fetch` runs `SET LOCAL ROLE` before each query, and the role gets
  SELECT on the catalog and the layer's schema only. That protects
  against mistakes, not against hostile code.
- **User data.** With `reads_user_data=False` (the default) the layer's
  context carries `user_id=None`, so a layer never sees users without
  declaring that it will.
- **Someone else's layer.** `RemoteLayer` turns an HTTP endpoint into a
  layer: JSON in the request, a timeout, and no code running on your
  side (section 4, "A layer over HTTP"). It is the right shape for a
  layer that someone else runs.
- **Installing.** In `deploy/`, install layers with
  `pip install --require-hashes`, so a version cannot be swapped
  silently.

## 11. Decomposing find_similar

The decomposition comes first, in steps that each leave the behavior
unchanged; the layers are added after it. The first step is a safety
net, because today no offline test locks the full output of
`find_similar`.

Line numbers refer to `find_similar.py` at `3a53902`.

| Lines today | What it is | New function | File |
|---|---|---|---|
| 184–242 | per-user model, filters, explore, sync mode, seed normalization, the 20-seed cap | `resolve_request` | `resolve.py` |
| 244–269 | the cache key | `build_cache_key` | `resolve.py` |
| 270–284 | the per-user prefetch | `start_user_prefetch` | `personalize.py` |
| 286–353 | cache hit, the re-weight and the per-user pass | `cache_lookup` + `personalize` | `cache_io.py` |
| 357–386 | seed info | `load_seed_infos` | `seeds.py` |
| 388–410 | seed cinematic tags | `attach_seed_cinematic` | `seeds.py` |
| 416–423 | TMDB sync | `_dispatch_seed_sync` (stays, tests patch it) | shim |
| 425–554 | the four recall channels and the merge | `recall_pool` + `assemble_pool` | `recall.py` |
| 556–573 | session filters and the prefilter | `prefilter` | `enrich.py` |
| 575–623 | enrich, semantic similarity, outside candidates | `enrich_pool` | `enrich.py` |
| 625–690 | the scoring loop | `score_candidates` | `score.py` |
| 692–755 | dedup, auteur decay, genre-mismatch decay, MMR | four Reranker stages | `rerank.py` |
| 756–784 | rounding, log, cache store | `cache_store` | `cache_io.py` |
| 786–823 | per-user pass, balance, noise | `personalize` | `personalize.py` |

```python
async def find_similar(svc, tmdb_id, **kw) -> list[dict]:
    await svc._ensure_initialized()
    req = resolve_request(tmdb_id, **kw)              # ValueError on bad input, as today
    key = build_cache_key(svc, req)                   # gains the layers with the registry
    prefetch = start_user_prefetch(svc, req)

    cache = await get_cache()                         # the seam: tests replace _get_cache
    if cache:
        hit = await cache_lookup(cache, key, req)
        if hit is not None:
            return await personalize(svc, req, prefetch, hit.results, hit.movie_ratio)

    st = SimilarState(req=req, cache=cache)
    if not await load_seed_infos(svc, st):
        return []
    await attach_seed_cinematic(svc, st.seed_infos)   # then the TMDB sync, via the seam
    await recall_pool(svc, st)                        # core channels; layer channels join here
    assemble_pool(st)                                 # seed-major merge, dedup, knn_sim harvest
    if not st.candidates or not await prefilter(svc, st):
        return []
    await enrich_pool(svc, st)
    score_candidates(st)
    rerank(st)                                        # layer Rerankers join by stage
    finalize_scores(st)                               # round to 3 decimals + log
    await cache_store(svc, cache, key, st)
    return await personalize(svc, req, prefetch, st.results, st.movie_ratio)
```

Every stage above runs under `_Timed`, its wall time into the
`cine_rec_stage_*` histogram in `/metrics`.

**Order of work.**

1. **Safety net.** `tests/test_find_similar_snapshot.py` runs the real
   function against a fake query layer with frozen rows and stores the
   output as JSON. The matrix: one seed, five seeds, cross-media,
   `seed_weights`, filters, a solo model, `extra_candidates`, `limit`
   with MMR, a user with `exclude`, `randomness > 0` with a fixed seed.
   Every case runs twice, to cover the cache-hit path too. The same
   matrix runs against the demo database under `pytest -m integration`.
2. **State objects.** `SimilarRequest` and `SimilarState`; lines
   184–269 move into `resolve_request` and `build_cache_key`.
3. **One `personalize`.** The two copies of the per-user pass become
   one. They differ in one thing — see below.
4. **`cache_io`.** `cache_lookup`, `cache_store` and `_reweight_from_raw`.
5. **Seeds.** Lines 357–423.
6. **Recall.** The four channels become `CoreChannel` objects with
   `order` 0–3, genre / KNN / TMDB-recs / director. The batch-to-per-seed
   fallback stays inside the class. The merge stays seed-major ×
   channel-minor: it decides who wins the dedup.
7. **Prefilter and enrich.** Lines 556–623.
8. **Score.** Lines 625–690. `gate_passes` lands here as a separate
   function, still unused.
9. **Rerank.** Steps 7–7d become the four Reranker stages; each
   re-sorts by itself, as today.
10. **The orchestrator.** `pipeline.py` takes `find_similar`;
    `find_similar.py` stays the shim.

After every step: the snapshot is identical, the offline suite is green,
and `bench_e2e` shows no rise. Only after step 10 does the empty layer
registry land, and then the extension points one at a time: Enricher,
FeatureProvider, RecallChannel, Reranker, EmbeddingSpace.

**The difference between the hit path and the compute path.** On a
cache hit, `tilt_ctx` used to come from `user_context` even when
`exclude` was `None`; on the compute path it was `{}` then. So a call
with a `user_id` and a `user_context` that carries affinities but no
`exclude` got exploration only when the answer came from the cache.
Every in-repo caller passes `exclude=set()` with a `user_id`, so
nothing here felt it; an external caller could. The decomposition
adopts the compute-path behavior — no pass, no exploration, without an
exclusion set — in its own commit, with a CHANGELOG line and a snapshot
case that first recorded the difference and then recorded its removal.

**Cinematic tags.** Both cinematic lookups (seeds and candidates)
matched on `media_id` alone, against invariant 4 in `AGENTS.md`. The
private `tmdb_cinematic` table has no `media_type` in its contract, so
the fix is conditional. Both lookups go through one function,
`queries.fetch_cinematic_tags`: when the table carries `media_type` and
the caller knows each title's medium, the match is on
`(media_id, media_type)`; otherwise the old behavior stays. Whether the
column exists is probed once per process and table (`pg_attribute`; a
missing table counts as "no"). `rust/db` keeps the id-only lookup, so a
table with the column is outside parity coverage until the port follows
— no shipped schema has it.

## 12. Worked example: `person_dna`

`person_dna` builds five vectors for every director, actor and crew
member that describe their profile, and adds 6 features, one recall
channel and one Reranker to the engine. It is a separate package; the
engine knows it only through `CINE_REC_LAYERS=person_dna`.

**The five matrices.**

| Matrix | From | How | Dim |
|---|---|---|---|
| Genres | the genres of all credits | weighted counts (cast: `1/(1+cast_order)`), TF-IDF, L2 | number of canonical genres |
| Topics | keywords | TF-IDF over person × keyword, then NMF | 32 |
| Style axes | fields that already exist | normalized means (below) | 9 |
| Overviews | the active embedding column on the catalog | the mean of the credits' overview vectors, normalized | the column's dim |
| Collaborations | cast + crew of the same title | person × title, then truncated SVD | 64 |

The nine style axes, each averaged over the credits and z-scored against
everyone in the same role: darkness (share of dark genres), audience
(share of youth genres), rating (a Bayesian mean of `vote_average`),
popularity (mean of `log(vote_count)`), franchises (share of titles in
a collection), television (share of tv credits), internationality
(share of titles not in the person's most common language), pacing
(mean z-score of runtime against the title's genre; movies only), and
style consistency (1 minus the spread of the title topic vectors).
People with fewer than three credits get a profile only when
`config.min_credits` allows it; otherwise their features score 0 — a
profile built on two titles is noise.

**Tables** (schema `ext_person_dna`): `person_profile(person_id, role,
n_credits, genre_vec, topic_vec, style_vec, overview_vec, collab_vec)`,
`title_dna(media_id, media_type, director_vec, cast_vec, crew_vec,
collab_vec, dir_overview, lead_ids)` — the pre-aggregated row per title
and the only table read on the request path — and `topic_terms` for the
why.

**Jobs:** `export_credits` (one query into sparse matrices), `fit_topics`
(NMF over person × keyword), `build_profiles` (the five matrices per
(person, role), written with COPY), `build_title_dna` (the aggregation
per title, then the cache token update). numpy, scipy and scikit-learn
are dependencies of the layer's package, not of the engine; the request
path needs numpy at most.

**Components.**

- **Enricher `title_dna`** (`scope="both"`): one query with
  `unnest($1::bigint[], $2::text[])`, written to `ext["person_dna"]`.
- **FeatureProvider** with 6 features, all matrix products of (S × d)
  by (d × C): `director_dna` (cosine of the directors' vectors),
  `director_style` (1 minus the normalized distance over the 9 axes),
  `cast_persona` (cosine of the cast vectors), `crew_signature` (cosine
  of the crew vectors), `collab_circle` (cosine of the collaboration
  vectors), `auteur_overview` (cosine of the directors' overview
  vectors).
- **RecallChannel `kindred_directors`** (`gate_exempt=True`, `order=100`,
  up to 40 per seed): for every director of a seed, the 10 nearest
  directors by `topic_vec` (an HNSW index), and their notable titles —
  candidates no core channel finds.
- **Reranker `lead_actor_decay`** (`pre_cache`, `order=250`): the third
  and later title with the same lead actor decays.
- **Optional `describe(seed, cand, feature)`**: a why-text such as
  "same directing themes: revenge, heist, betrayal", from `topic_terms`.

**Weights.** Every feature starts at `default_weight = 0`: the layer
runs, shows up in `layers explain`, and changes no order. Fit the
weights with the public tuner on your own judgments, and keep a layer
whose features do not improve them at zero. Feedback outcomes
(`POST /v1/feedback`) are a source of judgments that needs no manual
labeling. None of the fitted numbers, judgments or comparisons belong in
this repo.

**Ingest knobs.** `CINE_REC_CAST_TOP_N` (default 5) and
`CINE_REC_CREW_JOBS_EXTRA` (a comma-separated list; for the layer:
Screenplay, Novel, Story, Editor, Producer, Casting, Production Design)
in `ingest/loader.py`. The core scores do not change: every query that
feeds `cast_sim` limits to 5 by `cast_order` (`get_movie_info_batch`,
`enrich_candidates_batch`, `rust/db/src/info.rs`), and `writer_match`
reads only `job = 'Writer'`. Both knobs are read as each title is
ingested, and a depth that is not a positive whole number is a warning
and the default. The cost is more rows in the cast and crew tables, with
no extra API calls (the credits already arrive complete) and a one-time
refresh of existing titles. One query reads a title's whole cast before
cutting to 5 in code — the candidates' (`enrich_candidates_batch`, and
the Rust service's) — so a deeper cast costs it: about 2.8 ms at depth 5
and 5.5 ms at depth 20 for 150 candidates, on the synthetic catalog.
Cutting in SQL was measured and left alone: a per-title `LATERAL` top-5
is slower at any depth, and badly so over the view `{t_tmdb_cast}`
resolves to (48 ms at depth 20); a window function gained no more than
the run-to-run noise. Person details
(`/person/{id}`) are an optional job of the layer, on the existing token
bucket; the matrices do not need them.

## 13. Amendments to the original spec

The spec this RFC implements was written from a code reading; a second
review against the code found these gaps and slips. Each is corrected
above.

1. **Layer recall channels were dropped before scoring.** The core
   prefilter keeps 105 via-tagged rows and layer rows arrive last, so
   with two or more seeds a layer channel contributed nothing. Hence the
   reserved intake (section 4, RecallChannel).
2. **Time budgets for synchronous hooks were not enforceable.**
   `asyncio.wait_for` cannot interrupt `compute_batch` or `rerank`.
   Hence the offload rule and the after-the-fact measurement (section 9).
3. **Stage 6 order.** Outside candidates merge after the core enrichment
   and the semantic similarity, so layer candidate Enrichers must run
   over the final pool or every late candidate scores zero (section 4,
   Enricher). The core's own order for those candidates is unchanged —
   see section 14.
4. **`EmbeddingSpace` in `REC_MODELS` broke the user-vector path.**
   Hence the separate registry (section 4, EmbeddingSpace).
5. **The cache is JSON.** Layer outputs are normalized through a
   round trip at runtime (section 9).
6. **Layer names with digits never resolved.** The placeholder grammar
   has no digits and is mirrored in Rust, so layer names have no digits
   (section 4).
7. **`explain_results` had no access to the registry**, and the offline
   scoring callers had no `FeatureSpace`: hence the optional parameters
   and the module-level core-only space (section 6).
8. **The snapshot needs a tolerance.** `sum()` over floats changed in
   Python 3.12 and CI runs 3.10–3.13, once with the Rust extension
   active, so the snapshot compares the order exactly and the scores
   within `1e-9`.
9. **The config file is JSON, not TOML**: Python 3.10 has no `tomllib`
   and the existing config files are JSON.
10. **Facts corrected.** The dark/light/youth genre sets live in
    `scoring.py`, not `config.py`. Rust's `score_candidates` covers
    steps 6–8 including the dedup and the auteur decays, so the
    one-to-one naming holds only where the boundary is the same.
    `optimize_candidate_selection` returns up to 300 candidates, not
    150. `AUTEUR_DECAY_FACTORS` is `(1.0, 1.0, 1.0)` — the auteur decay
    is off by default, so a layer decay modelled on it is a bigger
    intervention than it looks. `tmdb_cinematic` has no `media_type` in
    its contract, and the candidate-side lookup has the same id-only
    match as the seed-side one.

## 14. Fixed alongside, and one open decision

**Fixed alongside the decomposition.** Each one is a behavior change in
its own commit, with a regression test.

- `_reweight_from_raw` returned an empty list on a cache hit: both cache
  backends are JSON, so the int keys of `raw_per_seed` came back as
  strings. Keys are normalized on read.
- Redis mode never stored anything: `get_cache()` returned the raw
  client, which has no `set_nx`, takes no `ttl` and rejects dict values,
  and every write failed inside the callers' `try/except`. A JSON
  adapter with the engine's cache surface now sits in front of the
  client.
- `/by-text` queries shared one cache entry. The virtual seed has the
  same id (0) for every query, and the key held only the *count* of the
  extra candidates — so for the whole TTL, every text query after the
  first was answered from that one's list. The key now carries a digest
  of the caller-supplied seed: the query and, with an encoder, its
  embedding.

**Found by the live twin, left as they are.** The offline snapshot
models both, so the decomposition cannot change them by accident.

- *The KNN channel returns rows for a seed with no stored vector.* The
  seed's vector comes from a subquery inside the statement; when the
  seed has none, every distance is NULL, the `ORDER BY` has nothing to
  sort by, and up to `limit` rows arrive in the scan's order — tagged
  `via="knn"`, so exempt from the genre gate, with the cosine read as
  0. `generate_knn_candidates` documents an empty list for this case.
  `/by-text`'s virtual seed always hits it; a catalog title whose
  embedding is missing hits it too. The same statement serves the Rust
  port (`rust/db/src/recall.rs`).
- *`/by-text` answers, but barely by the query.* The virtual seed has
  no genres, no TMDB recommendations and no director, so everything the
  other three channels return for it is empty. What reaches the scorer
  is the unordered KNN rows above — enriched, and with an encoder given
  the semantic similarity to the query's embedding — plus the real
  recall (the encoder's nearest rows, or the popular slice without an
  encoder), which arrives as outside candidates: no enrichment, no
  semantic cosine. On the demo catalog without an encoder, three
  unrelated queries returned the same titles in nearly the same order,
  each computed on its own.

**Open — needs the owner's decision.** Merge outside candidates before
the core enrichment and the semantic similarity, harvest their
`knn_similarity`, and let the KNN arm return nothing for a seed with no
vector. Then the user-vector ANN candidates of `recommend_for_user` and
the anchor candidates of `/by-text` score on their real cosine, with
enrichment, and `/by-text` stops depending on rows no channel ranked.
The empty-pool check has to move after the merge, or `/by-text` returns
nothing. It is a ranking change for both paths and for every seed that
lacks an embedding; it needs a matching change in `rust/service` and
`rust/db`, regenerated parity fixtures and a snapshot update. Until it
is decided, the core order stays as it is and only the layer Enrichers
cover the final pool.

## 15. Settled against the first layer

The `person_dna` layer was written against this RFC before the engine
had the seam. Loading it for the first time settled four points in its
favor — the layer does not change, the engine does:

- **`Job` is a dataclass.** The RFC had a method, `run(self, pool,
  since)`; the layer builds `Job(name="build", run=build_job)`. The
  engine calls `run(pool, since, config)`.
- **`ctx.pool` is read-only too.** The layer's Enricher and channel read
  through `ctx.pool`, not `ctx.fetch`, so the guarantee of section 7 has
  to cover the pool a layer is handed, or it protects nothing.
- **A FeatureProvider has no name.** It is known by its specs — the
  RFC's interface has none either — and validation asks for none.
- **A file is not a switch of its own.** `CINE_REC_LAYER_PATHS` makes a
  layer available; `CINE_REC_LAYERS` alone decides what is on.
- **A zero-weight layer is not computed.** Every `person_dna` feature
  starts at weight 0. Running its providers would spend the budget, and
  a failing one would mark answers degraded, for a sum that is 0 by
  construction. `layers explain` computes a vector on demand instead.
- **Scoring input stays off the rows.** The layer's Enricher writes five
  vectors per title. Carried onto the result rows they would multiply
  the cached payload for data only the scoring reads. A key a
  FeatureProvider declares in `requires` is therefore scoring input —
  it reaches `compute_batch` and nothing else — and everything else a
  layer writes goes on the row, where its Reranker finds `lead_ids`.
- **The layers' weights are read twice, deliberately.** The core's part
  of a weights file is read at import, as it always was; the layers' part
  cannot be, because no layer is known at import. It is read when the
  registry is built, and a mismatch with the recorded layer versions is a
  warning, not a refusal.
- **Its migrations are the engine's to run.** The layer's own CLI
  creates its schema; under the layer API that is
  `cine-rec layers migrate`, which also records what ran. Until it has,
  an explicitly enabled layer does not start — by the rule above, since
  the alternative is serving from tables that are not there.
- **An optional column is a switched-off space, not a failed layer.**
  The layer declares its `crew` space unconditionally, but
  `embedding_crew` exists only when its build ran with
  `--embedding-column`. A missing column therefore switches the space
  off, with a warning at startup; the layer itself loads.
- **A Reranker may edit in place.** The layer's `lead_actor_decay`
  multiplies `row["score"]` on the rows it was handed, sorts them and
  returns the same list. The engine therefore hands every reranker
  copies and adopts the list that comes back — `None` included, as "the
  rows as I left them" — so the contract holds for both styles, and a
  reranker that fails after editing has touched nothing.
