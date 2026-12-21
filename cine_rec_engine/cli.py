"""cine-rec — deployment helper: init the schema, check the setup, serve.

    cine-rec init    [--dsn ...] [--catalog-only]   apply the schema (idempotent)
    cine-rec check   [--dsn ...]                    verify DSN, schema, table map
    cine-rec serve   [--host H] [--port P]          run the HTTP API (uvicorn)
    cine-rec layers migrate [name]                  apply the layers' pending migrations
    cine-rec layers build [name] [--full]           run the layers' jobs in dependency order
    cine-rec layers drop <name> --yes               drop a layer's tables and their record
    cine-rec layers explain <seed> <cand> [--json]   one pair, feature by feature
    cine-rec layers list [--all] [--json]            what is installed, what is enabled, status
    cine-rec layers check [--json]                   the startup validation, without a server
    cine-rec layers new <name> [--dir DIR]           a layer project: package, layer, tests

Every subcommand takes --dsn, defaulting to DATABASE_URL then
CINE_REC_DATABASE_URL — same resolution order as the serving layer.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from typing import List, Optional, Tuple

from . import init_db, tables
from .config import env_int


def _dsn(args: argparse.Namespace) -> Optional[str]:
    dsn = args.dsn or os.getenv("DATABASE_URL") or os.getenv("CINE_REC_DATABASE_URL")
    if not dsn:
        print("error: no database — pass --dsn or set DATABASE_URL",
              file=sys.stderr)
        sys.exit(2)
    return dsn


async def cmd_init(args: argparse.Namespace) -> int:
    import asyncpg

    dsn = _dsn(args)
    conn = await asyncpg.connect(dsn)
    try:
        result = await init_db.apply_schema(conn, full=not args.catalog_only)
    finally:
        await conn.close()
    print(f"catalog schema: applied ({(dsn or '?').split('@')[-1]})")
    if result["user_layer"]:
        print("user layer: applied (events, stats, vectors)")
    elif result["user_layer_error"]:
        print(f"user layer: SKIPPED — {result['user_layer_error']}\n"
              "  (needs the pgvector extension; find_similar still works)")
    return 0


async def cmd_check(args: argparse.Namespace) -> int:
    import asyncpg

    dsn = _dsn(args)
    if err := tables.load_error():
        print(f"schema map: ERROR — {err}", file=sys.stderr)
        return 2
    conn = await asyncpg.connect(dsn)
    try:
        await conn.fetchval("SELECT 1")
        print(f"connect: ok ({(dsn or '?').split('@')[-1]})")
        mapped = tables.active_map()
        print(f"table map: {len(mapped)} remapped"
              + (f" — {', '.join(f'{k}->{v}' for k, v in sorted(mapped.items()))}"
                 if mapped else ""))
        problems = await init_db.check_schema(conn)
        for p in problems:
            print(f"ERROR: {p}", file=sys.stderr)
        for w in await init_db.core_report(conn):
            print(f"warning: {w}")
        if problems:
            return 1
        print("schema: ok")
        from .service import SCORER_SOURCE
        print(f"scorer: {SCORER_SOURCE}")
        return 0
    finally:
        await conn.close()


async def _pool(args: argparse.Namespace):
    """A small pool for a command that talks to the database directly."""
    import asyncpg

    return await asyncpg.create_pool(_dsn(args), min_size=1, max_size=4)


def _components_line(counts: dict) -> str:
    """`features 6, channels 1, …` — what a layer brought, kind by kind."""
    return ", ".join(f"{kind} {n}" for kind, n in counts.items())


def cmd_layers_list(args: argparse.Namespace) -> int:
    """Every layer this process can reach: where it comes from, whether
    CINE_REC_LAYERS turns it on, and — for the ones it does, or with
    --all — its version and what it brings. No database is opened, and a
    layer that is not enabled is not imported unless --all asks for it.
    The exit code says whether every enabled layer stands on its own."""
    from .layers import LayerError, registry

    try:
        rows = registry.inventory(import_all=args.all)
    except LayerError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(rows, indent=2, ensure_ascii=False))
    elif not rows:
        print("no layer is installed, given in code, or enabled")
    else:
        print(f"{'layer':<16} {'version':<9} {'api':<4} {'source':<12} {'enabled':<20} status")
        for row in rows:
            enabled = f"yes ({row['how']})" if row["enabled"] else "no"
            version = row["version"] or "-"
            api = "-" if row["api_version"] is None else str(row["api_version"])
            if row["problem"]:
                status = row["problem"]
            elif not row["imported"]:
                status = "not enabled, not imported"
            else:
                status = _components_line(row["counts"]) or "no components"
            source = row["source"] + (" (also installed)" if row.get("also_installed") else "")
            print(f"{row['name'] or '?':<16} {version:<9} {api:<4} {source:<12} {enabled:<20}"
                  f" {status}")
    return 1 if any(row["enabled"] and row["problem"] for row in rows) else 0


async def cmd_layers_check(args: argparse.Namespace) -> int:
    """The startup validation without a server: the layers are found and
    enabled as a server would, each one's setup runs, and its migrations
    are asked whether it may serve. Every layer that was skipped is
    reported with why — where a server in strict mode stops at the
    first — and the exit code says whether one was."""
    from .layers import LayerError, registry

    pool = await _pool(args)
    try:
        try:
            loaded = await registry.build_registry(pool, strict=False)
        except LayerError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
    finally:
        await pool.close()
    report = registry.check_report(loaded)
    skipped = report["skipped"]
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    elif not report["loaded"] and not skipped:
        print("no layer is enabled (CINE_REC_LAYERS is empty)")
    else:
        for layer in report["loaded"]:
            print(f"{layer['name']} {layer['version']} ({layer['source']}): ok")
            brought = _components_line(layer["counts"])
            print(f"  {brought or 'nothing to run'}")
            if layer["tables"]:
                print(f"  tables: {', '.join(layer['tables'])}")
            for off in layer["spaces_off"]:
                print(f"  switched off: {off}")
            if layer["timeout_ms"] is not None:
                role = f", db_role {layer['db_role']}" if layer["db_role"] else ""
                print(f"  timeout: {layer['timeout_ms']:g} ms{role}")
        for one in skipped:
            print(f"{one['name']} ({one['source']}): SKIPPED — {one['message']}",
                  file=sys.stderr)
        print(f"layers: {len(report['loaded'])} loaded, {len(skipped)} skipped; the layers may"
              f" take {report['request_budget_ms']:g} ms per request")
    return 1 if skipped else 0


def cmd_layers_new(args: argparse.Namespace) -> int:
    """Write a layer project: a package with its entry point, a layer on
    LayerBase with one feature, a migration, the contract kit's tests and
    a README. Nothing is installed and nothing is run — the next steps
    are printed."""
    from pathlib import Path

    from .layers import LayerError, template

    into = Path(args.dir or ".").resolve()
    try:
        template.check_name(args.name)
    except LayerError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if (into / args.name).exists():
        print(f"error: {into / args.name} already exists", file=sys.stderr)
        return 2
    try:
        folder = template.scaffold(args.name, into)
    except OSError as e:
        print(f"error: could not write the project: {e}", file=sys.stderr)
        return 2
    print(f"wrote {folder}/")
    for relative in template.FILES:
        print("  " + relative.replace("$layer", args.name))
    print(f"\nnext:"
          f"\n  cd {args.name}"
          f'\n  pip install -e ".[dev]"'
          f"\n  pytest"
          f"\n  CINE_REC_LAYERS={args.name} cine-rec layers migrate"
          f"\n  CINE_REC_LAYERS={args.name} cine-rec layers check")
    return 0


async def cmd_layers_migrate(args: argparse.Namespace) -> int:
    """Apply what the enabled layers have pending, each in its own
    transaction, and record it. A layer is never stopped for a migration
    it is this command's job to run. One layer only when it is named."""
    from .layers import LayerError, registry, storage

    pool = await _pool(args)
    try:
        try:
            loaded = await registry.build_registry(pool, check_migrations=False)
        except LayerError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        chosen = [bound for bound in loaded.layers
                  if getattr(args, "name", None) is None or bound.name == args.name]
        if not loaded.layers:
            print("no layer is enabled (CINE_REC_LAYERS is empty)")
            return 0
        if not chosen:
            print(f"no enabled layer is named {args.name!r}", file=sys.stderr)
            return 1
        failed = False
        for bound in chosen:
            try:
                ran = await storage.migrate(pool, bound.layer)
            except Exception as e:  # noqa: BLE001 — one layer's failure is said, the rest go on
                print(f"{bound.name}: ERROR — {e}", file=sys.stderr)
                failed = True
                continue
            print(f"{bound.name}: " + (f"applied {', '.join(ran)}" if ran else "up to date"))
        for problem in loaded.problems:
            print(f"skipped {problem.name or problem.source}: {problem.message}",
                  file=sys.stderr)
        return 1 if failed else 0
    finally:
        await pool.close()


async def cmd_layers_build(args: argparse.Namespace) -> int:
    """Run the enabled layers' jobs in dependency order and record each
    run. One layer when it is named; with `--job`, only the jobs named —
    what they depend on counts as it stands. A job that fails ends that
    layer's build, and the exit code says so."""
    from .layers import LayerError, jobs, registry

    pool = await _pool(args)
    try:
        try:
            loaded = await registry.build_registry(pool)
        except LayerError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        if not loaded.layers:
            print("no layer is enabled (CINE_REC_LAYERS is empty)")
            return 0
        chosen = [bound for bound in loaded.layers
                  if args.name is None or bound.name == args.name]
        if not chosen:
            print(f"no enabled layer is named {args.name!r}", file=sys.stderr)
            return 1
        failed = False
        for bound in chosen:
            try:
                runs = await jobs.run(pool, bound, full=args.full, only=args.job)
            except Exception as e:  # noqa: BLE001 — said, and the exit code carries it
                print(f"{bound.name}: ERROR — {e}", file=sys.stderr)
                failed = True
                continue
            if not runs:
                what = f"no job is named {', '.join(args.job)}" if args.job else "no job to run"
                print(f"{bound.name}: {what}", file=sys.stderr if args.job else sys.stdout)
                failed = failed or bool(args.job)
                continue
            for one in runs:
                how = f"since {one.since.isoformat()}" if one.since else "full"
                print(f"{bound.name}.{one.name}: {'ok' if one.ok else 'FAILED'}"
                      f" in {one.seconds:.1f}s ({how})"
                      + (f" — {one.detail}" if not one.ok else ""))
            failed = failed or not runs[-1].ok
        return 1 if failed else 0
    finally:
        await pool.close()


async def cmd_layers_drop(args: argparse.Namespace) -> int:
    """Drop the named layer's declared tables and its record in the
    tracker. The layer need not be enabled; when it is not installed
    either, there are no declared tables to drop and only the record
    goes. Nothing else is touched — and nothing at all without `--yes`."""
    from .layers import registry, storage

    if not args.yes:
        print(f"refusing to drop {args.name!r}: its tables and its record go for good"
              " — pass --yes", file=sys.stderr)
        return 2
    pool = await _pool(args)
    try:
        try:
            dropped = await storage.drop(pool, args.name, registry.table_names_of(args.name))
        except Exception as e:  # noqa: BLE001 — said, and the exit code carries it
            print(f"{args.name}: ERROR — {e}", file=sys.stderr)
            return 1
        print(f"{args.name}: " + (f"dropped {', '.join(dropped)}" if dropped
                                  else "no declared tables; its record is gone"))
        return 0
    finally:
        await pool.close()


def _title(arg: str) -> Tuple[int, str]:
    """A title as a command takes it: `155` — a movie, unless said — or
    `155:tv`."""
    id_text, _sep, media = arg.partition(":")
    if media and media not in ("movie", "tv"):
        raise ValueError(f"{arg!r}: the media type is movie or tv, as in 1399:tv")
    if not id_text.isdigit():
        raise ValueError(f"{arg!r}: expected a TMDB id, or id:tv")
    return int(id_text), media or "movie"


async def cmd_layers_explain(args: argparse.Namespace) -> int:
    """One pair, feature by feature: the core's 28 features and the
    layers', each with its value, its weight and what it adds — for
    whoever is fitting a layer's weights. The layers are the ones a
    server would start with; a layer at weight 0 is shown like any
    other."""
    from . import explain
    from .layers import LayerError, registry

    try:
        seed, cand = _title(args.seed), _title(args.cand)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    pool = await _pool(args)
    try:
        try:
            loaded = await registry.build_registry(pool)
        except LayerError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        for problem in loaded.problems:
            print(f"skipped {problem.name or problem.source}: {problem.message}",
                  file=sys.stderr)
        try:
            report = await explain.explain_pair(pool, seed, cand, layers=loaded)
        except Exception as e:  # noqa: BLE001 — said, and the exit code carries it
            print(f"error: {e}", file=sys.stderr)
            return 1
    finally:
        await pool.close()
    if report is None:
        print(f"error: not in the catalog: seed {args.seed} or candidate {args.cand}",
              file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(explain.format_pair(report, everything=args.all))
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    if args.dsn:
        os.environ["DATABASE_URL"] = args.dsn
    try:
        import uvicorn
    except ImportError:
        print("error: serving needs the serve extra — "
              'pip install "cine-rec-engine[serve]"', file=sys.stderr)
        return 2
    uvicorn.run("cine_rec_engine.serve:app",
                host=args.host, port=args.port, log_level=args.log_level)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="cine-rec",
        description="Deploy the recommendation engine: init, check, serve.",
    )
    p.add_argument("--dsn", default=None,
                   help="PostgreSQL DSN (default: DATABASE_URL env)")
    # same flag accepted AFTER the subcommand (SUPPRESS keeps the root's
    # value when the subcommand form isn't used)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--dsn", default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    sub = p.add_subparsers(dest="cmd", required=True)

    pi = sub.add_parser("init", parents=[common],
                        help="apply the schema (idempotent)")
    pi.add_argument("--catalog-only", action="store_true",
                    help="skip the user layer (events/stats/vectors)")
    pi.set_defaults(fn=cmd_init)

    pc = sub.add_parser("check", parents=[common],
                        help="verify DSN, schema, and table map")
    pc.set_defaults(fn=cmd_check)

    ps = sub.add_parser("serve", parents=[common],
                        help="run the HTTP API (uvicorn)")
    ps.add_argument("--host", default=os.getenv("CINE_REC_HOST", "0.0.0.0"))
    ps.add_argument("--port", type=int,
                    default=env_int("CINE_REC_PORT", 8000, lo=1, hi=65535))
    ps.add_argument("--log-level", default="info")
    ps.set_defaults(fn=cmd_serve)

    pl = sub.add_parser("layers", parents=[common],
                        help="the layers and their tables")
    pl_sub = pl.add_subparsers(dest="layers_cmd", required=True)
    pll = pl_sub.add_parser("list", parents=[common],
                            help="what is installed, what is enabled, and whether it loads")
    pll.add_argument("--all", action="store_true",
                     help="import every installed layer, enabled or not, to describe it")
    pll.add_argument("--json", action="store_true", help="the rows as JSON")
    pll.set_defaults(fn=cmd_layers_list)
    plc = pl_sub.add_parser("check", parents=[common],
                            help="the startup validation, without a server")
    plc.add_argument("--json", action="store_true", help="the report as JSON")
    plc.set_defaults(fn=cmd_layers_check)
    pne = pl_sub.add_parser("new", parents=[common],
                            help="write a layer project: package, layer, migration, tests")
    pne.add_argument("name", help="the layer — lower-case letters and underscores")
    pne.add_argument("--dir", default=".", help="where to write it (default: here)")
    pne.set_defaults(fn=cmd_layers_new)
    pm = pl_sub.add_parser("migrate", parents=[common],
                           help="apply the enabled layers' pending migrations")
    pm.add_argument("name", nargs="?", default=None,
                    help="only this layer's (default: every enabled layer's)")
    pm.set_defaults(fn=cmd_layers_migrate)
    pb = pl_sub.add_parser("build", parents=[common],
                           help="run the layers' jobs in dependency order")
    pb.add_argument("name", nargs="?", default=None,
                    help="only this layer's (default: every enabled layer's)")
    pb.add_argument("--full", action="store_true",
                    help="ignore what ran before: every job from the start")
    pb.add_argument("--job", action="append", metavar="NAME",
                    help="only this job; repeat it for several")
    pb.set_defaults(fn=cmd_layers_build)
    pd = pl_sub.add_parser("drop", parents=[common],
                           help="drop a layer's tables and its migration record")
    pd.add_argument("name", help="the layer")
    pd.add_argument("--yes", action="store_true",
                    help="confirm it: the layer's tables and record go for good")
    pd.set_defaults(fn=cmd_layers_drop)
    pe = pl_sub.add_parser("explain", parents=[common],
                           help="one pair, feature by feature: every feature and what it adds")
    pe.add_argument("seed", help="the seed: an id, or id:tv")
    pe.add_argument("cand", help="the candidate: an id, or id:tv")
    pe.add_argument("--all", action="store_true",
                    help="the core's features that add nothing too")
    pe.add_argument("--json", action="store_true", help="the report as JSON")
    pe.set_defaults(fn=cmd_layers_explain)
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if asyncio.iscoroutinefunction(args.fn):
            return asyncio.run(args.fn(args))
        return args.fn(args)
    except tables.TableMapError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
