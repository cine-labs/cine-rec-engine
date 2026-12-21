# Stability policy

cine-rec-engine moves fast but predictably. This page defines what you
can depend on, how a change is announced, and for how long old behavior
stays available. In effect from 0.14.0.

## What is public API

- **HTTP** — the `/v1/*` routes (`/v1/similar`, `/v1/page`,
  `/v1/by-text`, `POST /v1/feedback`, `/v1/for-user/{user_id}`,
  `/v1/gorse/recommend/{user_id}`) plus `/health` and `/metrics`, with
  their documented query/body parameters and response fields. Additive
  response fields and optional parameters are not breaking changes.
- **Python** — `RecommendationService` (`initialize`, `find_similar`,
  `recommend_for_user`), `create_app`, `record_event`,
  `record_feedback`, the table registry (`cine_rec_engine.tables`), and
  every name exported by `cine_rec_engine.__init__`. The layer API is
  public too, one version at a time — see below.
- **CLI** — `cine-rec init | check | serve`, the `cine-rec layers`
  commands (`list | check | migrate | build | explain | drop | new`),
  and their flags.
- **Artifacts** — the `weights.json` schema: artifacts produced by an
  older `eval/tune_weights.py` keep loading in later minors. A file may
  carry a layer's features under dotted names and a `layers` field; both
  are additive, and a file without them loads as it always did.
- **Environment** — every `CINE_REC_*` variable in the README table.
  Removing or repurposing a documented variable is a breaking change.

Everything else — private modules and helper functions, SQL text, the
demo dataset, internals of the ingest, the stage modules under
`cine_rec_engine.similar` — may change in any release.

## Provisional: the layer API

`cine_rec_engine.layers` is public, held to a version of its own.

- **What is covered** — `layers.api`: `Layer` and `LayerBase`,
  `FeatureProvider`, `RecallChannel`, `Enricher`, `Reranker`,
  `EmbeddingSpace`, and what they are handed — `FeatureSpec`, `Entity`,
  `Recalled`, `PairInputs`, `PairwiseFeature`, `LayerContext`,
  `Migration`, `Job`; the registry behind `CINE_REC_LAYERS`
  (`layers.registry`, `layers.register`), `layers.hooks`, the contract
  kit a layer's tests inherit (`layers.testing`), `layers.template`
  behind `cine-rec layers new`, and `layers.RemoteLayer`.
- **How it may change** — within one `API_VERSION` (now `1`) only
  additively: an optional hook, a field with a default, a command. A
  change a layer would have to follow — a hook's signature, what a hook
  may read, the shape of what it returns — raises
  `cine_rec_engine.layers.API_VERSION`, and the engine then supports the
  old and the new for **two minor releases**. A layer states the version
  it was written against in `api_version`, and one that speaks a version
  the engine does not know does not load.
- **The core does not move for a layer** — a layer's features join a
  score from outside the 28-feature vector; `FEATURE_NAMES`, the golden
  vectors and the compiled scoring paths are the stability rule for
  scoring, layers or no layers.

## Deprecation

1. A feature slated for removal is marked deprecated in a **minor**
   release: a `Deprecated` section in the CHANGELOG, the `deprecated`
   flag in OpenAPI, and `Deprecation: true` +
   `X-Deprecated-Removal: 1.0` HTTP headers on affected routes.
2. Deprecated behavior keeps working for **at least two minor
   releases**, and in any case until 1.0.
3. Live example: the bare data routes (`/similar`, `/page`, `/by-text`,
   `/feedback`, `/for-user/{id}`) were deprecated aliases of their
   `/v1/*` counterparts from 0.14.0 and were removed in 1.0.0 as
   promised; `/v1/*` are the only data paths.

## Breaking changes

Pre-1.0 a breaking change may land in a minor bump (0.x SemVer allows
it), but it must: bump the **minor** (never disguise one as a patch),
document the migration path under a `Breaking` heading in the
CHANGELOG, and keep a deprecation shim where technically possible.

## Supported versions

The latest minor receives all fixes. The previous minor receives
security fixes until the next minor after it. Security reports:
SECURITY.md.
