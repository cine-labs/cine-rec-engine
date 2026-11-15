"""Compare sentence encoders on a catalog similarity task — generic tool.

Bring your own catalog (JSONL), your own holdout exclusions, your own
cross-lingual queries. Measures, for every pair of encoders:

  * genre overlap (Jaccard@k) between each title and its k nearest
    neighbors — a content-similarity proxy that needs only genres;
  * paired bootstrap differences between encoders over the same titles
    (the fair way to compare two encoders on one catalog);
  * optional query probe: free-text queries (any language) and the rank
    of their intended target title.

Example — two encoders, one holdout file of TMDB ids, one queries file::

    python eval/compare_encoders.py catalog.jsonl \
        --model 'mine=org/my-encoder:Title: {title} ({year})\nOverview: {overview}' \
        --model 'base=sentence-transformers/all-mpnet-base-v2:{title}: {overview}' \
        --exclude-ids holdout_to_drop.json --k 5

Catalog JSONL rows need ``title``, ``overview``, ``genres`` (list of
names); ``year`` and ``collection_id`` are optional. ``--exclude-ids``
takes a JSON list of ids (field ``id``) to drop from BOTH queries and
candidates — use it to hold out anything your encoders trained on.
Queries file rows: ``{"query": "...", "target_title": "..."}``.

Deterministic: fixed bootstrap seed. CPU-friendly; encoders are loaded
one at a time.
"""

from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations

import numpy as np

SEED = 42


def load_catalog(path: str, exclude: set[str] | None) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in filter(None, (ln.strip() for ln in f)):
            r = json.loads(line)
            if exclude and str(r.get("id", "")) in exclude:
                continue
            if not (r.get("title") or "").strip() or not (r.get("overview") or "").strip():
                continue
            rows.append(
                {
                    "title": r["title"].strip(),
                    "year": r.get("year"),
                    "overview": r["overview"].strip(),
                    "genres": {str(g) for g in r.get("genres") or []},
                }
            )
    if len(rows) < 20:
        sys.exit(f"catalog too small after filters: {len(rows)} usable rows")
    return rows


def render(template: str, t: dict) -> str:
    return template.format(
        title=t["title"], year=t["year"] if t["year"] else "-", overview=t["overview"]
    )


def encode_all(model, texts: list[str]) -> np.ndarray:

    return np.asarray(
        model.encode(texts, normalize_embeddings=True, show_progress_bar=False),
        dtype=np.float32,
    )


def per_title_jaccard(E: np.ndarray, titles: list[dict], k: int) -> np.ndarray:
    """Mean genre-Jaccard between each title and its k nearest neighbors."""
    genres = [t["genres"] for t in titles]
    out = np.empty(len(titles), dtype=np.float32)
    for i in range(len(titles)):
        sims = E @ E[i]
        sims[i] = -np.inf
        vals = []
        for j in np.argsort(-sims)[:k]:
            u = genres[i] | genres[j]
            vals.append(len(genres[i] & genres[j]) / len(u) if u else 0.0)
        out[i] = np.mean(vals)
    return out


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n: int = 10_000) -> tuple[float, float, float]:
    rng = np.random.default_rng(SEED)
    d = a - b
    boots = rng.choice(d, size=(n, len(d)), replace=True).mean(axis=1)
    return float(d.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def parse_model(spec: str) -> tuple[str, str, str, str]:
    """Parse 'label=repo:template[||query_prefix]' (templates contain colons)."""
    label, _, rest = spec.partition("=")
    repo, _, tail = rest.partition(":")
    if "||" in tail:
        template, _, qprefix = tail.partition("||")
    else:
        template, qprefix = tail, ""
    return label, repo, template, qprefix


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("catalog", help="catalog JSONL (title/overview/genres[/year/id])")
    ap.add_argument("--model", action="append", required=True,
                    metavar="LABEL=REPO:TEMPLATE[||QPFX]", help="repeatable")
    ap.add_argument("--exclude-ids", help="JSON list of ids to hold out from eval")
    ap.add_argument("--queries", help="JSONL of {query, target_title} for the query probe")
    ap.add_argument("--k", type=int, default=5, help="neighbors per title (default 5)")
    args = ap.parse_args()

    exclude = set(json.load(open(args.exclude_ids))) if args.exclude_ids else None
    titles = load_catalog(args.catalog, exclude)
    queries = (
        [json.loads(ln) for ln in open(args.queries, encoding="utf-8")] if args.queries else []
    )
    print(f"eval set: {len(titles)} titles, k={args.k}"
          f"{f', {len(queries)} queries' if queries else ''}")

    from sentence_transformers import SentenceTransformer

    scores: dict[str, np.ndarray] = {}
    ranks: dict[str, list[int]] = {}
    for spec in args.model:
        label, repo, template, qprefix = parse_model(spec)
        model = SentenceTransformer(repo)
        E = encode_all(model, [render(template, t) for t in titles])
        scores[label] = per_title_jaccard(E, titles, args.k)
        print(f"{label:32s} genre-Jaccard@{args.k} = {scores[label].mean():.3f}"
              f" ± {scores[label].std() / np.sqrt(len(titles)):.3f}")
        if queries:
            idx = {t["title"]: i for i, t in enumerate(titles)}
            rs = []
            for q in queries:
                i = idx.get(q["target_title"])
                if i is None:
                    continue
                qe = encode_all(model, [qprefix + q["query"]])[0]
                rs.append(int((E @ qe > (E @ qe)[i]).sum()) + 1)
            ranks[label] = rs
            arr = np.array(rs)
            if len(arr):
                print(f"{'':32s} query probe: median rank {int(np.median(arr))},"
                      f" top-10 {int((arr <= 10).sum())}/{len(arr)}")
        del model

    print("\npaired differences (bootstrap 95% CI, * = significant):")
    for a, b in combinations(scores, 2):
        m, lo, hi = paired_bootstrap(scores[a], scores[b])
        print(f"  {a} - {b}: {m:+.3f} [{lo:+.3f}, {hi:+.3f}] {'*' if lo > 0 or hi < 0 else ''}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
