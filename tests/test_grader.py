import sqlite3
from contextlib import closing

import pytest

from queryforge.grader import classify, execute, grade, reward
from queryforge.data import Example


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "small #1.sqlite"
    with closing(sqlite3.connect(path)) as conn:
        conn.executescript("CREATE TABLE t(x); INSERT INTO t VALUES (2),(1),(1),(NULL);")
    return path


@pytest.mark.parametrize("sql", [
    "DELETE FROM t", "DROP TABLE t", "UPDATE t SET x=0", "PRAGMA user_version=2",
    "ATTACH ':memory:' AS other", "SELECT 1; DELETE FROM t", "SELECT 1; SELECT 2",
    "WITH q AS (SELECT 1) DELETE FROM t", "SELECT load_extension('x')",
    "CREATE TEMP TABLE bad(x)", "SELECT FROM", "SELECT missing FROM t",
])
def test_sqlite_guard(db, sql):
    with pytest.raises((ValueError, sqlite3.Error)):
        execute(db, sql, 1)
    assert execute(db, "SELECT COUNT(*) FROM t", 1) == (1, [(4,)])


@pytest.mark.parametrize("sql", [
    "DELETE FROM t", "SELECT 1; SELECT 2", "nonsense", "", "SELECT FROM",
    "WITH q AS (SELECT 1) DELETE FROM t", "PRAGMA table_info(t)", "DROP TABLE t",
])
def test_invalid(db, sql):
    assert grade(sql, "SELECT 1", [db]).reward == 0


def test_compare(db):
    base = "SELECT x FROM t"
    desc = base + " ORDER BY x DESC"
    assert grade(desc, base, [db]).reward == 1
    assert grade(desc, base + " ORDER BY x", [db]).reward == 0.1
    assert grade("SELECT DISTINCT x FROM t", base, [db]).reward == 0.1
    assert grade("SELECT 1,2 WHERE 0", "SELECT 1 WHERE 0", [db]).reward == 0.1
    assert grade("SELECT 0.1+0.2", "SELECT 0.3", [db]).reward == 1
    assert grade("SELECT ';';", "SELECT ';'", [db]).reward == 1
    assert grade(desc, "SELECT * FROM (SELECT x FROM t ORDER BY x)", [db]).reward == 1
    with pytest.raises(sqlite3.Error):
        grade(base, "SELECT absent FROM t", [db])


SLOW = "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n+1 FROM r) SELECT sum(n) FROM r"


def test_progress_handler(db):
    with pytest.raises(TimeoutError):
        execute(db, SLOW, 0.01)


def test_slow(db):
    result = grade(SLOW, "SELECT 1", [db], timeout=0.02)
    assert result.status == "timeout" and result.reward == 0


def test_second_population(db):
    other = db.with_name("other.sqlite")
    with closing(sqlite3.connect(other)) as conn:
        conn.execute("CREATE TABLE t(x)")
    e = Example("a", "synthetic", "t", (db.name, other.name), "", "", "SELECT COUNT(*) FROM t")
    assert grade("SELECT 4", e.sql, [db]).reward == 1
    assert reward("SELECT 4", e, db.parent) == 0.1
    assert reward(e.sql, e, db.parent) == 1


def test_tags():
    assert classify("SELECT 1") == ["simple"]
    assert classify("SELECT t.x, COUNT(*) FROM t JOIN b ON t.x=b.x "
                    "WHERE t.x IN (SELECT x FROM c) GROUP BY t.x ORDER BY t.x") == [
                        "aggregate", "group", "join", "nested", "ordered"]
