"""Verify the original release and derive clean, fixed-size training splits."""
from collections import defaultdict
from itertools import combinations
import hashlib
import json
import sqlite3
from pathlib import Path

from .data import Example, save, spider
from .grader import classify, grade
from .prompt import DEMO_IDS

CLEAN = Path("data/clean")
RAW = Path("data/spider")
PREP = Path("data/prepared/spider")


def read(path):
    with path.open() as stream:
        rows = []
        for line in stream:
            item = json.loads(line)
            item["databases"] = tuple(item["databases"])
            rows.append(Example(**item))
        return rows


def question(e):
    return " ".join(e.question.casefold().split())


def check(e):
    try:
        paths = [RAW / p for p in e.databases]
        classify(e.sql)
        result = grade(e.sql, e.sql, paths)
        return None if result.status == "correct" else result.status
    except (sqlite3.Error, ValueError, TimeoutError) as exc:
        return f"{type(exc).__name__}: {exc}"


def verify(groups):
    for a, b in combinations(groups, 2):
        left, right = groups[a], groups[b]
        shared = {e.db_id for e in left} & {e.db_id for e in right}
        if shared:
            raise ValueError(f"Database leakage between {a} and {b}")
        if set(map(question, left)) & set(map(question, right)):
            raise ValueError(f"Question leakage between {a} and {b}")
        print(a, b, len(shared), "shared databases, 0 shared questions")


def allocate(rows, config):
    """Rows are clean and in seeded order. Assign whole DBs before capping rows."""
    by_db = defaultdict(list)
    for e in rows:
        by_db[e.db_id].append(e)
    demos = {e.db_id for e in rows if e.id in DEMO_IDS}
    rule = config["validation"]
    size = rule["per_database"]
    ordered = sorted(by_db, key=lambda db: hashlib.sha256(
        f"{config['seed']}:{db}".encode()).digest())
    held = set()
    for db in ordered:
        if db in demos or not size <= len(by_db[db]) <= rule["max_pool"]:
            continue
        tags = {tag for e in by_db[db][:size] for tag in classify(e.sql)}
        if {"simple", "join", "nested"} <= tags:
            held.add(db)
            if len(held) == rule["databases"]:
                break
    if len(held) != rule["databases"]:
        raise ValueError("Insufficient eligible validation databases")

    supervised = demos.copy()
    capacity = sum(len(by_db[db]) for db in supervised)
    for db in ordered:
        if capacity >= config["sft"]:
            break
        if db not in held | demos:
            supervised.add(db)
            capacity += len(by_db[db])
    reserved = supervised | held
    groups = {
        "validation": [e for db in ordered if db in held for e in by_db[db][:size]],
        "sft": [e for e in rows if e.db_id in supervised][:config["sft"]],
        "grpo": [e for e in rows if e.db_id not in reserved][:config["grpo"]],
    }
    for name in ("sft", "grpo"):
        if len(groups[name]) != config[name]:
            raise ValueError(f"Insufficient capacity for {name}")
    if not set(DEMO_IDS) <= {e.id for e in groups["sft"]}:
        raise ValueError("Missing SFT demonstrations")
    return groups


def main():
    config = json.loads(Path("configs/splits.json").read_text())
    source = spider(RAW, config, full_pool=True)
    # Verify frozen identity without executing test queries.
    if hashlib.sha256((PREP / "test.jsonl").read_bytes()).hexdigest() != (
        "405a7fc4306df21acc8b8977a1c507b823f5431a9baf0b909a73c3d77f73af90"
    ):
        raise ValueError("Frozen Spider test file changed")
    for name in ("sft", "grpo", "test"):
        if read(PREP / f"{name}.jsonl") != source[name]:
            raise ValueError(f"Prepared rows differ from Spider: {name}")
    seen = set()
    rows = []
    for e in source["pool"]:
        if question(e) in seen or check(e):
            continue
        rows.append(e)
        seen.add(question(e))
    print("Usable rows", len(rows), "of", len(source["pool"]))
    groups = allocate(rows, config)
    verify(dict(groups, test=source["test"]))
    save(CLEAN, groups, expected=json.loads(Path("configs/clean.json").read_text()))
    print("Verified", {k: len(v) for k, v in groups.items()})


if __name__ == "__main__":
    main()
