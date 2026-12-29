"""Grade a single SQLite SELECT on one or more trusted database files."""
import sqlite3
from collections import Counter
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from time import monotonic


def parse(sql):
    import sqlglot
    from sqlglot import exp
    from sqlglot.errors import SqlglotError

    if len(sql) > 16384 or "\0" in sql:
        raise ValueError("Invalid SQL length or NUL")
    try:
        trees = [t for t in sqlglot.parse(sql, read="sqlite") if t is not None]
    except (SqlglotError, RecursionError) as exc:
        raise ValueError("Malformed SQL") from exc
    if len(trees) != 1 or not isinstance(trees[0], (exp.Select, exp.SetOperation)):
        raise ValueError("Expected one SELECT")
    return trees[0]


def classify(sql):
    from sqlglot import exp

    tree = parse(sql)
    tags = {name for name, kind in (
        ("join", exp.Join), ("group", exp.Group), ("set", exp.SetOperation),
        ("aggregate", exp.AggFunc)
    ) if tree.find(kind)}
    if tree.find(exp.Subquery, exp.CTE, exp.Exists) or any(
        select.find_ancestor(exp.Select) for select in tree.find_all(exp.Select)
    ):
        tags.add("nested")
    if tree.args.get("order"):
        tags.add("ordered")
    return sorted(tags or {"simple"})


def authorize(action, arg, function, database, trigger):
    if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_RECURSIVE):
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_FUNCTION and function.lower() not in {
        "load_extension", "readfile", "writefile", "eval", "fts3_tokenizer"
    }:
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def execute(path, sql, timeout):
    deadline = monotonic() + timeout
    with closing(sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro",
                                 uri=True, timeout=0)) as db:
        db.execute("PRAGMA query_only=ON")
        db.execute("PRAGMA trusted_schema=OFF")
        if hasattr(db, "setlimit"):
            db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 1_000_000)
            db.setlimit(sqlite3.SQLITE_LIMIT_COLUMN, 256)
        db.set_authorizer(authorize)
        db.set_progress_handler(lambda: monotonic() >= deadline, 500)
        rows = []
        size = 0
        try:
            cursor = db.execute(sql)
            if not cursor.description:
                raise ValueError("No result set")
            for row in cursor:
                if monotonic() >= deadline:
                    raise TimeoutError
                size += sum(len(x) if isinstance(x, (bytes, str)) else 8 for x in row)
                if len(rows) >= 50000 or size > 8_000_000:
                    raise ValueError("Result limit exceeded")
                rows.append(tuple(round(x, 6) if isinstance(x, float) else x for x in row))
        except sqlite3.Error as exc:
            if str(exc) == "interrupted":
                raise TimeoutError from exc
            raise
        return len(cursor.description), rows


@dataclass(frozen=True)
class Grade:
    status: str

    @property
    def reward(self):
        return {"correct": 1.0, "wrong": 0.1, "invalid": 0.0, "timeout": 0.0}[self.status]


def grade(candidate, reference, databases, timeout=2.0):
    paths = tuple(databases)
    if not paths:
        raise ValueError("Missing database")
    ordered = parse(reference).args.get("order") is not None
    # Broken gold SQL or missing data is a dataset error, never a model penalty.
    expected = [execute(path, reference, timeout) for path in paths]
    correct = True
    try:
        parse(candidate)
        for path, (width, gold) in zip(paths, expected):
            columns, actual = execute(path, candidate, timeout)
            same = actual == gold if ordered else Counter(actual) == Counter(gold)
            correct &= columns == width and same
    except TimeoutError:
        return Grade("timeout")
    except (ValueError, sqlite3.Error, OverflowError):
        return Grade("invalid")
    return Grade("correct" if correct else "wrong")


def reward(completion, example, root, timeout=2.0):
    if example.source == "synthetic" and len(set(example.databases)) != 2:
        raise ValueError("Synthetic rewards require two populations")
    return grade(completion, example.sql, [Path(root) / p for p in example.databases],
                 timeout).reward
