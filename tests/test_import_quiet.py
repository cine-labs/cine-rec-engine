"""Importing the package writes nothing to the log.

A library that is only imported must stay silent: loguru's default
sink prints every level, DEBUG included, so any log call made while a
module loads reaches the caller's stderr. The scoring backend, which is
chosen at import, is reported by the server instead, in one INFO line
at startup.
"""

import json
import os
import subprocess
import sys

import pytest

# Runs in a fresh interpreter: the modules must not be imported yet.
# Every record from loguru (all levels) and from the standard library's
# logging (DEBUG and up) is collected while every module of
# cine_rec_engine and ingest is imported. A module whose optional
# dependency is not installed is skipped; it is not what this checks.
_PROBE = r"""
import importlib, json, logging, pkgutil, sys
from loguru import logger

records = []
logger.remove()
logger.add(lambda m: records.append(
    f"loguru {m.record['level'].name} {m.record['name']}: {m.record['message']}"
), level=0)

class _Collect(logging.Handler):
    def emit(self, r):
        records.append(f"logging {r.levelname} {r.name}: {r.getMessage()}")

root = logging.getLogger()
root.addHandler(_Collect(level=logging.DEBUG))
root.setLevel(logging.DEBUG)

import cine_rec_engine
import ingest

for pkg in (cine_rec_engine, ingest):
    for mod in pkgutil.walk_packages(pkg.__path__, pkg.__name__ + "."):
        try:
            importlib.import_module(mod.name)
        except ModuleNotFoundError:
            pass

print(json.dumps(records))
"""


@pytest.mark.parametrize("scoring_rs", ["1", "0"])
def test_importing_the_package_logs_nothing(scoring_rs):
    env = dict(os.environ, CINE_REC_SCORING_RS=scoring_rs)
    out = subprocess.run(
        [sys.executable, "-c", _PROBE], env=env, capture_output=True, text=True
    )
    assert out.returncode == 0, out.stderr
    records = json.loads(out.stdout.strip().splitlines()[-1])
    assert records == [], records


def test_fallback_reason_is_kept_not_logged():
    import cine_rec_engine.service as S

    if S.SCORING_RS == "python-fallback":
        assert S.SCORING_RS_REASON
        assert S.SCORING_RS_REASON in S.scoring_backend()
    else:
        assert S.SCORING_RS_REASON == ""
        assert S.scoring_backend() == S.SCORING_RS


def test_server_reports_scoring_backend_once_at_startup():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from loguru import logger

    from cine_rec_engine import __version__
    from cine_rec_engine.serve import create_app
    from cine_rec_engine.service import scoring_backend

    lines = []
    sink = logger.add(
        lambda m: lines.append((m.record["level"].name, m.record["message"])),
        level="INFO",
    )
    try:
        with TestClient(create_app(service=object())):
            pass
    finally:
        logger.remove(sink)

    scoring = [(lvl, msg) for lvl, msg in lines if "scoring" in msg]
    assert scoring == [
        ("INFO", f"cine-rec-engine {__version__}: scoring {scoring_backend()}")
    ]
