"""Explain validation failures without calling a model or opening test data."""
import argparse
import json
import random
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

from .difficulty import difficulty
from .evaluate import extract
from .grader import execute, parse
from .validate import CLEAN, RAW, read


def diagnose(row, db):
    sql = extract(row["raw"])
    if row["tokens_out"] == 256:
        return "length_limit"
    if not sql.lstrip().upper().startswith(("WITH", "SELECT")):
        return "non_sql_prefix"
    try:
        execute(db, sql, 2.)
    except sqlite3.Error as exc:
        message = str(exc).lower()
        for prefix in ("no such table", "no such column", "ambiguous column name",
                       "misuse of aggregate", "incomplete input"):
            if message.startswith(prefix):
                return prefix
        return "syntax or execution"
    except (ValueError, TimeoutError):
        return "execution limit"
    try:
        parse(sql)
    except ValueError:
        return "parser rejection"
    return "unreproduced"


def audit(path):
    examples = {e.id: e for e in read(CLEAN / "validation.jsonl")}
    train = json.loads((RAW / "train_spider.json").read_text())
    by_db = defaultdict(Counter)
    by_level = defaultdict(Counter)
    causes = Counter()
    counts = Counter()
    seen = set()
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            e = examples[row["id"]]
            if e.id in seen:
                raise ValueError("Duplicate prediction")
            seen.add(e.id)
            gold = train[int(e.id.removeprefix("spider-train-"))]
            if e.db_id != row["db_id"] or gold["query"].strip() != e.sql:
                raise ValueError("Mismatched validation row")
            by_db[e.db_id][row["status"]] += 1
            by_level[difficulty(gold["sql"])][row["status"]] += 1
            user = row["prompt"].rsplit("<|im_start|>user", 1)[-1]
            if row["truncated"]:
                counts["trimmed"] += 1
                counts["trimmed_with_links"] += int("FK " in user)
                counts["retained_edges"] += user.count("->")
            counts[row["status"]] += 1
            if row["status"] == "invalid":
                causes[diagnose(row, RAW / e.databases[0])] += 1
    if seen != examples.keys():
        raise ValueError("Incomplete validation predictions")
    return dict(counts=counts, invalid_by_cause=causes,
                by_database=by_db, by_difficulty=by_level)


def clustered_intervals(first, second):
    """Resample entire paired validation DBs, retaining all rows and both modes."""
    left, right = first["by_database"], second["by_database"]
    if not left or left.keys() != right.keys():
        raise ValueError("Expected the same validation databases")
    blocks = []
    for db in sorted(left):
        n = sum(left[db].values())
        if not n or n != sum(right[db].values()):
            raise ValueError("Mismatched database sizes")
        blocks.append((n, left[db].get("correct", 0), right[db].get("correct", 0)))
    rng = random.Random(42)
    samples = []
    for _ in range(10000):
        n, a, b = map(sum, zip(*rng.choices(blocks, k=len(blocks))))
        samples.append((a/n, b/n, (b-a)/n))
    return {name: [values[249], values[9749]]
            for name, values in zip(("first", "second", "second_minus_first"),
                                    map(sorted, zip(*samples)))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--paired", action="store_true")
    args = parser.parse_args()
    if args.paired and len(args.files) != 2:
        parser.error("--paired requires two complete validation runs")
    reports = [audit(path) for path in args.files]
    for path, result in zip(args.files, reports):
        print(path, json.dumps(result))
    if args.paired:
        print("Database bootstrap 95%", json.dumps(clustered_intervals(*reports)))
