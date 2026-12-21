"""Where a layer keeps its tables (`cine_rec_engine/layers/storage.py`,
the registry's use of it, and the two commands): the migrations and
their record, what startup says about the ones that did not run, and
`drop`.

No database here: a connection double holds the tracker and whatever the
migrations made, with transactions that roll back. The real thing runs in
tests/integration/test_layers_storage_live.py."""

from __future__ import annotations

from types import SimpleNamespace

import asyncpg
import pytest

from cine_rec_engine import cli, tables
from cine_rec_engine.layers import FeatureSpec, LayerError, Migration, registry as reg, storage
from cine_rec_engine.layers.runtime import ReadOnlyPool
from layer_stubs import Features, FakeEntryPoint, StubLayer
from test_layers_runtime import FakeConn, FakePool as RecordingPool

TRACKER = storage.TRACKER_TABLE


# --- a database double --------------------------------------------------------------


class Database:
    """What a database remembers across the connections a pool hands out."""

    def __init__(self, tracker: bool = True) -> None:
        self.tracker = tracker            # the tracker table exists
        self.rows: dict = {}              # (layer, migration_id) -> checksum
        self.objects: set = set()         # every table, by its physical name
        self.schemas = {"public"}
        self.locked = False
        self.log: list = []               # (statement, args), in order
        self.refuse: Exception = None     # raised by the statement that is not SQL


class Conn:
    def __init__(self, db: Database) -> None:
        self.db = db

    async def execute(self, sql: str, *args):
        for part in sql.split(";"):  # a batch runs its statements one after another
            if part.strip():
                await self._one(" ".join(part.split()), *args)

    async def _one(self, text: str, *args):
        db = self.db
        db.log.append((text, args))
        words = text.split()
        if text.startswith("SELECT pg_advisory_lock"):
            db.locked = True
        elif text.startswith("SELECT pg_advisory_unlock"):
            db.locked = False
        elif text.startswith(f"CREATE TABLE IF NOT EXISTS {TRACKER}"):
            db.tracker = True
        elif text.startswith(f"INSERT INTO {TRACKER}"):
            db.rows[(args[0], args[1])] = args[2]
        elif text.startswith(f"DELETE FROM {TRACKER}"):
            db.rows = {k: v for k, v in db.rows.items() if k[0] != args[0]}
        elif words[:3] == ["CREATE", "SCHEMA", "IF"]:
            db.schemas.add(words[5].rstrip(";"))
        elif words[:2] == ["CREATE", "TABLE"]:
            db.objects.add(words[5] if words[2] == "IF" else words[2])
        elif words[:2] == ["CREATE", "INDEX"]:
            db.objects.add(f"index:{words[2]}")
        elif words[:4] == ["DROP", "TABLE", "IF", "EXISTS"]:
            db.objects.discard(words[4])
        elif words[:4] == ["DROP", "SCHEMA", "IF", "EXISTS"]:
            db.schemas.discard(words[4])
        elif db.refuse is not None:
            raise db.refuse
        else:
            raise AssertionError(f"not a statement this double knows: {text}")

    async def fetch(self, sql: str, *args):
        text = " ".join(sql.split())
        self.db.log.append((text, args))
        if not self.db.tracker:
            raise asyncpg.UndefinedTableError(f'relation "{TRACKER}" does not exist')
        return [{"migration_id": mid, "checksum": total}
                for (layer, mid), total in self.db.rows.items() if layer == args[0]]

    async def fetchval(self, sql: str, *args):
        text = " ".join(sql.split())
        self.db.log.append((text, args))
        if text.startswith("SELECT to_regclass"):
            return args[0] == TRACKER and self.db.tracker
        schema = args[0]  # how many relations a schema still holds
        return sum(1 for name in self.db.objects if name.startswith(f"{schema}."))

    def transaction(self):
        conn = self

        class _Tx:
            async def __aenter__(self):
                conn._before = (set(conn.db.objects), dict(conn.db.rows))

            async def __aexit__(self, *exc):
                if exc[0] is not None:
                    conn.db.objects, conn.db.rows = set(conn._before[0]), dict(conn._before[1])
                return False

        return _Tx()


class Pool:
    def __init__(self, db: Database) -> None:
        self.db = db

    def acquire(self):
        pool = self

        class _Lease:
            async def __aenter__(self):
                return Conn(pool.db)

            async def __aexit__(self, *exc):
                return False

        return _Lease()

    async def close(self) -> None:
        return None


async def pool_of(args) -> Pool:
    """What `cli._pool` answers in these tests."""
    return Pool(Database())


def statements(db: Database, prefix: str) -> list:
    return [text for text, _ in db.log if text.startswith(prefix)]


VECTORS = Migration(
    "0001_vectors",
    "CREATE SCHEMA IF NOT EXISTS ext_mood;"
    "CREATE TABLE IF NOT EXISTS {t_mood__vectors} (id bigint, v vector(3));",
)
TAGS = Migration("0002_tags", "CREATE TABLE IF NOT EXISTS {t_mood__tags} (id bigint, tag text)")
INDEX = Migration("0003_index", "CREATE INDEX tags_tag ON {t_mood__tags} (tag)")


async def by_hand(conn) -> None:
    conn.db.objects.add("ext_mood.by_hand")


def mood(*migrations: Migration, **more) -> StubLayer:
    """A layer with the two tables its migrations make."""
    return StubLayer("mood", tables=("vectors", "tags"), migrations=migrations, **more)


def recorded(layer_name: str, *migrations: Migration) -> dict:
    """What the tracker holds once those ran."""
    return {(layer_name, m.id): storage.checksum(m) for m in migrations}


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    for var in (reg.ENV_LAYERS, reg.ENV_STRICT, reg.ENV_PATHS, "CINE_REC_LAYERS_CONFIG",
                storage.ENV_AUTO_MIGRATE, "CINE_REC_LAYERS_BUDGET_MS"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(reg, "_entry_points", lambda: [])
    tables.reset()
    yield
    tables.reset()


# --- what identifies a migration ---------------------------------------------------


def test_a_checksum_identifies_the_sql_and_a_callables_source():
    same = storage.checksum(Migration("a", "SELECT 1"))
    assert same == storage.checksum(Migration("b", "SELECT 1"))     # the id is not in it
    assert same != storage.checksum(Migration("a", "SELECT 2"))
    assert storage.checksum(Migration("a", by_hand)) != storage.checksum(Migration("a", len))
    assert storage.checksum(Migration("a", len)) == storage.checksum(Migration("b", len))


def test_the_migrations_run_by_id():
    layer = mood(
        Migration("0002_b", "SELECT 2"), Migration("0010_a", "SELECT 10"),
        Migration("0001", "SELECT 1"), Migration("0010_b", "SELECT 10"))
    assert [m.id for m in storage.steps_of(layer)] == ["0001", "0002_b", "0010_a", "0010_b"]
    assert storage.steps_of(StubLayer("mood")) == ()


def test_what_is_pending_and_what_changed():
    steps = [Migration("a", "SELECT 1"), Migration("b", "SELECT 2"), Migration("c", "SELECT 3")]
    done = {"a": storage.checksum(steps[0]), "c": "what it ran with"}
    assert storage.unapplied_and_changed(steps, done) == (["b"], ["c"])
    assert storage.unapplied_and_changed(steps, {}) == (["a", "b", "c"], [])


@pytest.mark.parametrize("value, on", [("1", True), ("true", True), (" YES ", True),
                                       ("0", False), ("", False), ("off", False)])
def test_the_switch_reads_its_environment(monkeypatch, value, on):
    monkeypatch.setenv(storage.ENV_AUTO_MIGRATE, value)
    assert storage.auto_migrate() is on


# --- migrate -----------------------------------------------------------------------


async def test_migrate_applies_in_order_and_records_each():
    db = Database()
    layer = StubLayer("mood", tables=("vectors", "tags"), migrations=(VECTORS, TAGS))

    assert await storage.migrate(Pool(db), layer) == ["0001_vectors", "0002_tags"]

    assert db.objects == {"ext_mood.vectors", "ext_mood.tags"}  # the placeholders resolved
    assert db.rows == recorded("mood", VECTORS, TAGS)
    assert db.tracker and not db.locked
    # One lock around the whole run: the tracker is made inside it
    assert db.log[0][0].startswith("SELECT pg_advisory_lock")
    assert db.log[1][0].startswith(f"CREATE TABLE IF NOT EXISTS {TRACKER}")
    assert db.log[-1][0].startswith("SELECT pg_advisory_unlock")
    assert [text.split()[2] for text, _ in db.log if text.startswith("INSERT INTO")] == [
        TRACKER, TRACKER]


async def test_a_second_run_has_nothing_to_do_and_a_new_one_runs_alone():
    db = Database()
    pool, layer = Pool(db), mood(VECTORS, TAGS)
    await storage.migrate(pool, layer)
    db.log.clear()

    assert await storage.migrate(pool, layer) == []
    assert not statements(db, "CREATE TABLE IF NOT EXISTS ext_")
    grew = mood(VECTORS, TAGS, INDEX)
    assert await storage.migrate(pool, grew) == ["0003_index"]
    assert db.rows == recorded("mood", VECTORS, TAGS, INDEX)


async def test_a_migration_that_changed_after_it_ran_applies_nothing():
    db = Database()
    db.rows = {("mood", "0001_vectors"): "what it ran with"}
    with pytest.raises(storage.MigrationChanged, match="'0001_vectors' changed after it ran"):
        await storage.migrate(Pool(db), mood(VECTORS, TAGS))
    assert db.objects == set() and db.rows == {("mood", "0001_vectors"): "what it ran with"}
    assert not db.locked  # given back on the way out


async def test_a_failing_migration_rolls_its_own_work_back_and_is_not_recorded():
    db = Database()
    broken = Migration("0003_broken", "THIS IS NOT SQL")
    db.refuse = RuntimeError("syntax error")

    with pytest.raises(RuntimeError, match="syntax error"):
        await storage.migrate(Pool(db), mood(VECTORS, TAGS, broken))

    assert db.rows == recorded("mood", VECTORS, TAGS)  # what came before it stayed
    assert "ext_mood.broken" not in db.objects and not db.locked


async def test_a_callable_migration_gets_the_connection():
    db = Database()
    layer = mood(Migration("0001_by_hand", by_hand),)
    assert await storage.migrate(Pool(db), layer) == ["0001_by_hand"]
    assert "ext_mood.by_hand" in db.objects
    by_hand_again = Migration("0001_by_hand", by_hand)
    assert db.rows == {("mood", "0001_by_hand"): storage.checksum(by_hand_again)}


async def test_a_layer_without_migrations_touches_nothing():
    db = Database()
    assert await storage.migrate(Pool(db), StubLayer("mood")) == []
    assert db.log == []


# --- what startup says -------------------------------------------------------------


async def test_startup_wants_the_migrations_applied():
    db = Database(tracker=False)  # a database that never ran a layer's migrations
    pool, layer = Pool(db), mood(VECTORS, TAGS)
    assert await storage.startup(pool, layer) == (
        "2 migration(s) not applied: 0001_vectors, 0002_tags — run"
        " `cine-rec layers migrate`, or set CINE_REC_LAYERS_AUTO_MIGRATE=1")
    await storage.migrate(pool, layer)
    assert await storage.startup(pool, layer) is None


async def test_startup_names_a_migration_that_changed_after_it_ran():
    db = Database()
    db.rows = {("mood", "0001_vectors"): "what it ran with"}
    verdict = await storage.startup(Pool(db), mood(VECTORS))
    assert verdict == (
        "migration '0001_vectors' changed after it ran — its checksum no longer matches the"
        " record. Put back the SQL that ran and add a new migration for the change; or, in a"
        " database that may be rebuilt, drop the layer's tables (`cine-rec layers drop"
        " mood --yes`) and migrate again")


async def test_startup_applies_the_migrations_itself_when_asked(monkeypatch):
    monkeypatch.setenv(storage.ENV_AUTO_MIGRATE, "1")
    db = Database()
    assert await storage.startup(Pool(db), mood(VECTORS)) is None
    assert db.objects == {"ext_mood.vectors"} and db.rows == recorded("mood", VECTORS)


async def test_a_failed_migration_is_the_answer_not_an_exception(monkeypatch):
    monkeypatch.setenv(storage.ENV_AUTO_MIGRATE, "1")
    db = Database()
    db.refuse = RuntimeError("permission denied")
    verdict = await storage.startup(Pool(db), mood(Migration("0001_broken", "THIS IS NOT SQL")))
    assert verdict == "migration failed: RuntimeError('permission denied')"


async def test_a_tracker_that_cannot_be_read_is_the_answer(monkeypatch):
    class Refusing(Pool):
        def acquire(self):
            raise ConnectionError("connection refused")

    layer = mood(VECTORS)
    assert await storage.startup(Refusing(Database()), layer) == (
        "its migrations could not be read: ConnectionError('connection refused')")


async def test_a_layer_without_migrations_is_never_asked():
    class Refusing(Pool):
        def acquire(self):
            raise AssertionError("no database is needed")

    assert await storage.startup(Refusing(Database()), StubLayer("mood")) is None


# --- drop --------------------------------------------------------------------------


async def test_drop_removes_the_declared_tables_and_the_record():
    db = Database()
    db.objects = {"ext_mood.vectors", "public.tmdb_media"}
    db.rows = {("mood", "0001_vectors"): "x", ("calm", "0001"): "y"}
    db.schemas.add("ext_mood")

    assert await storage.drop(Pool(db), "mood", ["vectors"]) == ["ext_mood.vectors"]

    assert db.objects == {"public.tmdb_media"} and db.rows == {("calm", "0001"): "y"}
    assert "ext_mood" not in db.schemas  # nothing of the layer's is left there
    assert db.log[0][0].startswith("SELECT pg_advisory_lock") and not db.locked


async def test_the_default_schema_stays_while_anything_is_in_it():
    db = Database()
    db.schemas.add("ext_mood")
    db.objects = {"ext_mood.vectors", "ext_mood.kept_quietly"}
    await storage.drop(Pool(db), "mood", ["vectors"])
    assert "ext_mood.kept_quietly" in db.objects and "ext_mood" in db.schemas


async def test_a_table_the_map_sent_elsewhere_is_dropped_where_it_is():
    tables.set_table_map({"mood__vectors": "app.mood_vectors"})
    db = Database()
    db.objects = {"app.mood_vectors"}
    assert await storage.drop(Pool(db), "mood", ["vectors"]) == ["app.mood_vectors"]
    assert db.objects == set()


async def test_without_a_tracker_there_is_no_record_to_delete():
    db = Database(tracker=False)
    await storage.drop(Pool(db), "mood", [])
    assert not statements(db, f"DELETE FROM {TRACKER}") and db.log  # the lock was still taken


# --- the registry ------------------------------------------------------------------


async def test_a_layers_tables_are_registered_before_its_setup_runs():
    seen = {}

    async def setup(pool, config):
        seen["where"] = tables.name("mood__vectors")

    registry = await reg.build_registry(Pool(Database()), [
        StubLayer("mood", tables=("vectors",), setup=setup)])
    assert seen == {"where": "ext_mood.vectors"} and registry.names == ("mood",)
    assert tables.layer_tables() == {"mood__vectors": "ext_mood.vectors"}


async def test_a_layer_whose_migrations_did_not_run_is_a_layer_that_failed_to_load(monkeypatch):
    layer = mood(VECTORS)
    with pytest.raises(LayerError, match=r"migrations: 1 migration\(s\) not applied: 0001_vectors"):
        await reg.build_registry(Pool(Database()), [layer])

    monkeypatch.setenv(reg.ENV_STRICT, "0")
    registry = await reg.build_registry(Pool(Database()), [layer])
    assert registry.layers == () and registry.problems[0].name == "mood"
    assert "not applied: 0001_vectors" in registry.problems[0].message


async def test_a_layer_whose_migrations_ran_loads():
    db = Database()
    db.rows = recorded("mood", VECTORS, TAGS)
    registry = await reg.build_registry(Pool(db), [mood(VECTORS, TAGS)])
    assert registry.names == ("mood",) and not statements(db, "CREATE")


async def test_the_check_is_skipped_for_the_command_that_migrates():
    registry = await reg.build_registry(
        Pool(Database()), [mood(VECTORS)], check_migrations=False)
    assert registry.names == ("mood",)


async def test_with_the_switch_on_startup_applies_the_migrations(monkeypatch):
    monkeypatch.setenv(storage.ENV_AUTO_MIGRATE, "1")
    db = Database()
    registry = await reg.build_registry(Pool(db), [mood(VECTORS)])
    assert registry.names == ("mood",) and db.objects == {"ext_mood.vectors"}


async def test_without_a_database_nothing_is_checked():
    registry = await reg.build_registry(None, [mood(VECTORS)])
    assert registry.names == ("mood",)


async def test_a_table_name_the_map_cannot_hold_fails_the_layer():
    with pytest.raises(LayerError, match="tables: invalid table name 'bad name' for layer 'mood'"):
        await reg.build_registry(Pool(Database()), [StubLayer("mood", tables=("bad name",))])
    assert tables.layer_tables() == {}


async def test_dropping_one_layer_for_its_migrations_may_drop_what_depended_on_it(monkeypatch):
    monkeypatch.setenv(reg.ENV_STRICT, "0")
    quiet = StubLayer("calm", features=(
        Features(FeatureSpec("f", "a feature", 0.0), requires=("mood.vec",)),))
    registry = await reg.build_registry(
        Pool(Database()), [mood(VECTORS), quiet])
    assert registry.layers == ()  # mood did not migrate, and calm needs what mood provides
    assert sorted(p.name for p in registry.problems) == ["calm", "mood"]


def test_the_command_can_ask_a_layer_for_its_tables_even_when_it_is_disabled(monkeypatch):
    entries = [FakeEntryPoint("mood", target=StubLayer("mood", tables=("vectors", "tags"))),
               FakeEntryPoint("calm", target=StubLayer("calm")),
               FakeEntryPoint("broken", error=ImportError("nope"))]
    monkeypatch.setattr(reg, "_entry_points", lambda: entries)
    assert reg.table_names_of("mood") == ("vectors", "tags")
    assert reg.table_names_of("calm") == () and reg.table_names_of("broken") == ()
    assert reg.table_names_of("nobody") == ()
    reg.register(StubLayer("local", tables=("one",)))  # one given from code, not installed
    assert reg.table_names_of("local") == ("one",)


# --- the commands ------------------------------------------------------------------


def test_the_parser_knows_the_two_commands():
    parser = cli.build_parser()
    assert parser.parse_args(["layers", "migrate"]).fn.__name__ == "cmd_layers_migrate"
    assert parser.parse_args(["layers", "migrate", "mood"]).name == "mood"
    args = parser.parse_args(["--dsn", "postgresql://u@h/db", "layers", "drop", "a", "--yes"])
    assert args.fn.__name__ == "cmd_layers_drop"
    assert (args.name, args.yes, args.dsn) == ("a", True, "postgresql://u@h/db")
    assert parser.parse_args(["layers", "--dsn", "x", "migrate"]).dsn == "x"
    assert parser.parse_args(["layers", "migrate", "--dsn", "x"]).dsn == "x"
    for missing in (["layers"], ["layers", "drop"]):  # a command, and a layer's name, are required
        with pytest.raises(SystemExit):
            parser.parse_args(missing)


def commands(monkeypatch, *, layers=(), problems=(), migrate=None, drop=None):
    """The two commands over doubles: `build_registry` as asked, and what
    migrating or dropping does. Returns what `build_registry` was asked
    about the check, per call."""
    asked = []

    async def build(pool=None, code_layers=(), check_migrations=True):
        asked.append(check_migrations)
        return SimpleNamespace(layers=tuple(layers), problems=tuple(problems))

    async def migrating(pool, layer):
        return migrate(layer) if migrate else []

    async def dropping(pool, name, names):
        return drop(name) if drop else []

    monkeypatch.setattr(cli, "_pool", pool_of)
    monkeypatch.setattr(reg, "build_registry", build)
    monkeypatch.setattr(storage, "migrate", migrating)
    monkeypatch.setattr(storage, "drop", dropping)
    return asked


async def test_migrate_applies_and_reports_each_layer(monkeypatch, capsys):
    ran = []

    def migrate(layer):
        if layer.name == "calm":
            raise RuntimeError("permission denied")
        ran.append(layer.name)
        return ["0001_init"] if layer.name == "mood" else []

    def loaded(name):
        return SimpleNamespace(name=name, layer=SimpleNamespace(name=name))

    asked = commands(monkeypatch, layers=(loaded("mood"), loaded("quiet"), loaded("calm")),
                     problems=(SimpleNamespace(name="gone", source="entry_point",
                                               message="no layer by that name is installed"),),
                     migrate=migrate)

    assert await cli.cmd_layers_migrate(SimpleNamespace(dsn=None, name=None)) == 1

    out, err = capsys.readouterr()
    assert out.splitlines() == ["mood: applied 0001_init", "quiet: up to date"]
    assert "calm: ERROR — permission denied" in err
    assert "skipped gone: no layer by that name is installed" in err
    assert ran == ["mood", "quiet"] and asked == [False]  # the check waits for the command


async def test_migrate_says_when_no_layer_is_enabled(monkeypatch, capsys):
    commands(monkeypatch)
    assert await cli.cmd_layers_migrate(SimpleNamespace(dsn=None, name=None)) == 0
    assert capsys.readouterr().out.strip() == "no layer is enabled (CINE_REC_LAYERS is empty)"


async def test_migrate_takes_one_layer_when_it_is_named(monkeypatch, capsys):
    ran = []

    def migrate(layer):
        ran.append(layer.name)
        return ["0001"]

    def loaded(name):
        return SimpleNamespace(name=name, layer=SimpleNamespace(name=name))

    commands(monkeypatch, layers=(loaded("mood"), loaded("calm")), migrate=migrate)

    assert await cli.cmd_layers_migrate(SimpleNamespace(dsn=None, name="mood")) == 0
    assert ran == ["mood"] and capsys.readouterr().out.strip() == "mood: applied 0001"

    assert await cli.cmd_layers_migrate(SimpleNamespace(dsn=None, name="nobody")) == 1
    assert "no enabled layer is named 'nobody'" in capsys.readouterr().err


async def test_migrate_reports_a_layer_that_could_not_load(monkeypatch, capsys):
    async def refusing(pool=None, code_layers=(), check_migrations=True):
        raise LayerError("layers failed to load\n  - mood: api_version 99 is not supported")

    monkeypatch.setattr(cli, "_pool", pool_of)
    monkeypatch.setattr(reg, "build_registry", refusing)
    args = SimpleNamespace(dsn=None, name=None)
    assert await cli.cmd_layers_migrate(args) == 2
    assert "api_version 99 is not supported" in capsys.readouterr().err


async def test_drop_names_what_it_dropped_and_needs_a_layer_to_know_its_tables(
        monkeypatch, capsys):
    asked = []

    def drop(name):
        asked.append(name)
        return ["ext_mood.vectors", "ext_mood.tags"] if name == "mood" else []

    monkeypatch.setattr(reg, "table_names_of",
                        lambda name: ("vectors", "tags") if name == "mood" else ())
    commands(monkeypatch, drop=drop)
    asked = []
    assert await cli.cmd_layers_drop(SimpleNamespace(dsn=None, name="mood", yes=False)) == 2
    assert asked == []  # not a thing is touched without the word
    assert "refusing to drop 'mood'" in capsys.readouterr().err

    assert await cli.cmd_layers_drop(SimpleNamespace(dsn=None, name="mood", yes=True)) == 0
    assert capsys.readouterr().out.strip() == "mood: dropped ext_mood.vectors, ext_mood.tags"

    assert await cli.cmd_layers_drop(SimpleNamespace(dsn=None, name="calm", yes=True)) == 0
    assert capsys.readouterr().out.strip() == "calm: no declared tables; its record is gone"
    assert asked == ["mood", "calm"]


# --- on the request path -----------------------------------------------------------


async def test_a_layers_own_table_reaches_its_sql_by_placeholder(monkeypatch):
    tables.register_layer_tables("mood", ["vectors"])
    log: list = []
    pool = ReadOnlyPool(RecordingPool(FakeConn(log)), None, 0.02)

    await pool.fetch("SELECT v FROM {t_mood__vectors} WHERE id = $1", 7)

    assert ("fetch", "SELECT v FROM ext_mood.vectors WHERE id = $1", (7,), None) in log
