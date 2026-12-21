# Layers

A layer adds to the engine without changing it: features that join the
score, candidates the engine's own channels do not find, data fetched
for the seeds and the candidates, a rerank, a vector space of its own.
The core — its 28 features, its weights, its golden vectors, its
compiled paths — stays as it is, and with no layer enabled nothing runs
and no answer changes.

A layer runs in-process, as plain Python, with no sandbox. That is why
nothing loads unless it is asked for by name — and a layer that belongs
to someone else can run behind an HTTP boundary instead
([below](#a-layer-over-http)).

How to use layers is this page. Why they are shaped as they are is
[the RFC](rfc-layers.md). The layer API is
[provisional](stability.md#provisional-the-layer-api).

## Quick start

The repository ships the smallest layer there is,
[`examples/layers/same_language/`](../examples/layers/same_language/):
one feature — two titles made in the same language — with nothing to
migrate and nothing to build.

```bash
export CINE_REC_LAYERS=same_language
export CINE_REC_LAYER_PATHS=$REPO/examples/layers/same_language/same_language/layer.py:LAYER

cine-rec layers check                 # what a server would load, and why not
cine-rec layers explain 27205 155     # the feature on one pair, next to the core's
```

```
layers      same_language 0.1.0

feature                        label                                  value   weight      adds
…
same_language.same_language    made in the same language             1.0000   0.0000    0.0000
```

The feature is computed, named under its layer, and adds nothing: every
layer's features start at weight 0, so enabling a layer changes no
order. Give it one and it counts —
[weights](#weights):

```json
{"same_language": {"weights": {"same_language": 1.5}}}
```

```bash
export CINE_REC_LAYERS_CONFIG=/etc/cine-rec/layers.json
cine-rec layers explain 27205 155     # now: value 1.0000, weight 1.5, adds 1.5
```

## Where a layer comes from

| It is | Then |
|---|---|
| an installed package with an entry point in the group `cine_rec_engine.layers` | name it in `CINE_REC_LAYERS` |
| a file | `CINE_REC_LAYER_PATHS=/opt/layers/mood.py:LAYER` — and name it too |
| given in code | `RecommendationService(layers=[LAYER()])`, or `layers.register(LAYER())` once — that alone enables it |

```toml
[project.entry-points."cine_rec_engine.layers"]
mood = "mood.layer:LAYER"
```

A file makes a layer available; `CINE_REC_LAYERS` alone decides what is
on. A file wins over an installed package of the same name — it is the
development override. `CINE_REC_LAYERS=*` enables every installed layer;
that is for development, and a layer that came in through `*` never
stops a startup. Nothing is imported until it is enabled: a package that
is installed and switched off runs no code.

## What a layer can add

Each is optional; a layer returns its parts from hooks of the same name.

| Hook | What it adds | Where it runs |
|---|---|---|
| `features()` | **FeatureProviders** — one number per pair per feature, joined to the score | once over the whole seeds × candidates matrix, before the core loop |
| `channels()` | **RecallChannels** — candidates the core does not find | in parallel with the core's four |
| `enrichers()` | **Enrichers** — data for the seeds, the candidates or both | over the seeds, then over the final candidate pool |
| `rerankers()` | **Rerankers** — reorder or re-score the list | before the cache, after it, or both |
| `spaces()` | **EmbeddingSpaces** — a vector column of the layer's own | selected per request |
| `migrations()` with `tables()` | tables in a schema of the layer's own | `cine-rec layers migrate` |
| `jobs()` | **Jobs** — the work that fills those tables | `cine-rec layers build` |
| `setup(pool, config)` | whatever the layer needs once | at startup |
| `cache_token(pool)` | what changes when the layer's data does | read at most once a minute |
| `describe(seed, cand, feature)` | a line for the *why* in place of a feature's label | with the results |

A feature's full name is `<layer>.<feature>` — that is how a weights
file, the config file and the *why* name it. The score of a pair is the
core score plus `Σ weight × value` over the layers, computed outside the
core's vector; a pair the genre gate refuses gets nothing from the
layers. A layer's EmbeddingSpace is chosen with
`find_similar(..., rec_model="<layer>.<key>")`, never through the
model list.

## Configuration

| Variable | Default | What it controls |
|---|---|---|
| `CINE_REC_LAYERS` | off | comma-separated names of the layers to enable; `*` = every installed one |
| `CINE_REC_LAYER_PATHS` | off | comma-separated `path.py:NAME` — layers as files |
| `CINE_REC_LAYERS_CONFIG` | off | path to the JSON config file (below) |
| `CINE_REC_LAYERS_STRICT` | `1` | `0`: a layer that cannot load is warned about and skipped |
| `CINE_REC_LAYERS_AUTO_MIGRATE` | off | `1`: apply the layers' pending migrations at startup |
| `CINE_REC_LAYERS_BUDGET_MS` | 40 | what the layers' hooks may take together, per request |

The config file is JSON, with a section per layer:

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

| Key | What it does |
|---|---|
| `timeout_ms` | the layer's own budget for every one of its hooks, in place of the per-kind defaults |
| `weights` | the deployment default for its features, by short name |
| `config` | the layer's own object: what its `setup`, its jobs and its hooks get as `ctx.config` |
| `db_role` | a database role each of its queries runs as on the request path (`SET LOCAL ROLE`) — how a layer gets grants of its own |

**Loading.** The layers are discovered, validated and set up when
`RecommendationService.initialize` runs — never at import. A layer that
was enabled explicitly (in code, or by name) and cannot load stops the
startup with the reason; under `CINE_REC_LAYERS_STRICT=0` it is warned
about and skipped, and the rest go on. A config file that cannot be read
is always fatal. Until a layer's migrations have run it does not load:
run `cine-rec layers migrate` first, or set
`CINE_REC_LAYERS_AUTO_MIGRATE=1`. A vector space whose column is missing
is switched off with a warning; the layer itself loads.

`cine-rec layers check` is that validation without a server, and it
reports every layer that was skipped with the reason:

```bash
cine-rec layers list [--all] [--json]    # installed, enabled, and whether it loads
cine-rec layers check [--json]           # what a server would start with
```

`list` does not open a database, and it does not import a layer that is
not enabled — installed is not enabled — unless `--all` asks for it.

## The commands

```bash
cine-rec layers migrate [name]                   # apply pending migrations, recorded with a checksum
cine-rec layers build [name] [--full] [--job NAME]   # run the layer's jobs in dependency order
cine-rec layers drop <name> --yes                # its declared tables and its migration record
cine-rec layers explain <seed> <cand> [--all] [--json]
cine-rec layers new <name> [--dir DIR]           # a layer project to start from
```

A title is an id, or `id:tv`. `explain` shows one pair feature by
feature — the core's and the layers', each with its value, its weight
and what it adds — which is how to see what a layer does before trusting
it. `build` runs each job with the start of its own last successful run
as its watermark; `--full` rebuilds from nothing. A job that fails stops
that layer's build there. Scheduling is not built in: a timer, or
`ingest refresh`, calls the command.

## Weights

An extension weight comes, highest first, from the learned weights file
(`CINE_REC_SCORER=learned` and `CINE_REC_WEIGHTS`), the layer's
`weights` in the config file, or `FeatureSpec.default_weight` — which is
0 unless the layer says otherwise. A layer whose features are all at
weight 0 is not computed at all: it cannot move a score.

A weights file names a layer's features under their layer, and records
the versions it was fitted against:

```json
{
  "feature_names": ["cosine_sim", "…", "mood.same_mood"],
  "weights": {"cosine_sim": 9.5, "…": 0.0, "mood.same_mood": 1.25},
  "layers": {"mood": "1.2.0"}
}
```

A file without dotted names loads exactly as it always did. A dotted
name no enabled layer provides is dropped with a warning, and so is a
layer at another version than the file records — the weights still
apply.

To fit the weights on your own preference judgments, the public tuner
takes the same flag:

```bash
CINE_REC_LAYERS=mood python eval/tune_weights.py \
    --dsn postgresql://… --judgments mine.jsonl --out my-weights.json
CINE_REC_SCORER=learned CINE_REC_WEIGHTS=/abs/my-weights.json cine-rec serve
```

The layers' features follow the public 22 on every row and start at 0.
The report sets the fit beside the core fitted alone on the same split,
so "the layers" is what they are worth on those judgments. Your judgments
and your fitted numbers are yours: they do not belong in this repository.

## Budgets and failure

Every hook runs under a budget, and a slow or failing layer switches
itself off — it never takes a request or the service down with it.

| Hook | Budget |
|---|---|
| RecallChannel | 30 ms per channel |
| Enricher | 20 ms per call |
| FeatureProvider | 10 ms per `compute_batch` |
| Reranker | 5 ms |
| `describe` | 5 ms |
| All the layers together | 40 ms of hook time per request |

Only what the hooks take is counted, not the engine's own time between
them. A hook that comes after the budget is spent is skipped. Synchronous
hooks (`compute_batch`, `rerank`) cannot be interrupted: with
`offload = True` the provider or reranker runs in a worker thread under
its budget and a late result is discarded; without it the overrun is
measured after the fact and the output is dropped. On the request path a
layer's database access is read-only — `ctx.pool` and `ctx.fetch` run
every statement in a READ ONLY transaction with a statement timeout.

A hook that fails five times in a row, or more than 20% of at least 20
calls within five minutes, is switched off for five minutes; then one
call is a trial.

**Degraded, never wrong.** A result computed while a layer failed or was
skipped lacks that layer's part, so it is cached for a minute instead of
an hour, and the answer says so:

- `/health` lists every layer: `ok`, or `degraded` with the hooks a
  breaker has switched off, and each one skipped at startup with why. A
  layer never changes the probe's status code.
- `/metrics` counts every call per layer and hook by outcome
  (`ok`, `error`, `timeout`, `overrun`, `shape`, `budget`, `open`) with
  its time, plus `cine_rec_layer_loaded` and `cine_rec_layer_circuit_open`.
- A result list carries what a layer wrote for its rows as
  `ext[<layer>]` — everything except the keys its FeatureProviders read,
  which are scoring input and stay off the rows and out of the cache.

## Writing one

Start from the example, or from the template:

```bash
cine-rec layers new mood --dir ~/layers     # a package, a layer, a migration, the tests
cd ~/layers/mood && pip install -e ".[dev]" && pytest
```

`pytest` runs the engine's contract with the layer — the kit in
`cine_rec_engine.layers.testing`, which a suite inherits as
`class TestMyLayer(LayerContract): layer = LAYER`. It checks that the
layer is well formed and every key a provider `requires` is provided;
that `compute_batch` returns its declared shape, in its declared range
and the same answer twice; that a channel answers one list per seed, an
Enricher only the keys it was asked, a Reranker no row it was not given;
that the migrations apply and apply again as nothing; and that
`compute_batch` stays inside its budget. With `fixtures = "demo"` it
runs over the catalog's own titles.

A few rules that are easy to get wrong:

- A provider's `requires` names `"<layer>.<key>"`: the layer's name, and
  a key one of its Enrichers `provides`. A layer whose provider requires
  what no Enricher provides does not load.
- Values are clipped to the spec's declared range and NaN becomes 0; a
  wrong shape counts as a failure of the layer, and its features score 0.
- A `pre_cache` Reranker that depends on who is asking fails the
  contract: what it does is stored in the shared cache, so its answer
  must be the same whatever the request carries. A `post_cache` one runs
  on every request, cache hit included, and sees the user only when the
  layer declares `reads_user_data = True`.
- Storage: `tables()` names the layer's tables, `migrations()` their
  SQL, and `{t_<layer>__<table>}` reaches them wherever the table map
  puts them — `ext_<layer>` by default. A migration that ran never
  changes: add the next one. Only a job writes.
- Raise `version` when what a feature means changes: the version enters
  the cache key, and the weights file records it.

A larger layer — profiles of directors, cast and crew, four jobs, six
features, a recall channel and a reranker — lives in its own repository,
[`cine-rec-person-dna`](https://github.com/cine-labs/cine-rec-person-dna).
It needs more credits than the scorer reads; the ingest keeps as many as
you ask it to ([the data contract](data.md#the-built-in-ingest-recommended)).

## A layer over HTTP

`cine_rec_engine.layers.RemoteLayer` runs a layer's code on another
service: the engine holds a `RemoteLayer(url, manifest)` — the endpoint's
manifest as a parsed object or as the path of its JSON file, or
`RemoteLayer.discover(url)` to ask the endpoint for it — given in code
like any layer, and every hook call is one JSON request to
`POST /enrich`, `/recall`, `/features` or `/rerank`, under the same
budget and breaker a local layer's runs under. `GET /manifest` says what
the endpoint serves, and it is compared with the engine's copy at
startup — a different layer fails it, an unreachable one only warns. No
SQL, no request context and no user crosses the wire. Tables, migrations
and jobs are the remote service's own; the engine does not offer them
over HTTP.
