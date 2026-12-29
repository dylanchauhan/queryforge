"""Verify the original release and derive clean, fixed-size training splits."""
import hashlib
import json
import sqlite3
from pathlib import Path

from .data import Example, save, spider
from .grader import classify, grade

CLEAN = Path("data/clean")
RAW = Path("data/spider")
PREP = Path("data/prepared/spider")
HOLDOUT = {"cre_Docs_and_Epenses", "baseball_1", "insurance_fnol", "game_injury"}


def read(path):
    with path.open() as stream:
        return [Example(**json.loads(line)) for line in stream]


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
    for a, b in (("sft", "grpo"), ("sft", "validation"), ("grpo", "validation"),
                 ("sft", "test"), ("grpo", "test"), ("validation", "test")):
        left, right = groups[a], groups[b]
        shared = {e.db_id for e in left} & {e.db_id for e in right}
        if shared and (a, b) != ("sft", "grpo"):
            raise ValueError(f"Database leakage between {a} and {b}")
        if set(map(question, left)) & set(map(question, right)):
            raise ValueError(f"Question leakage between {a} and {b}")
        print(a, b, len(shared), "shared databases, 0 shared questions")


def main():
    config = json.loads(Path("configs/splits.json").read_text())
    pool = spider(RAW, dict(config, grpo=config["grpo"] + 400))
    original = {}
    issues = {}
    for name in ("sft", "grpo", "test"):
        path = PREP / f"{name}.jsonl"
        if name == "test" and hashlib.sha256(path.read_bytes()).hexdigest() != (
            "405a7fc4306df21acc8b8977a1c507b823f5431a9baf0b909a73c3d77f73af90"
        ):
            raise ValueError("Frozen Spider test file changed")
        rows = original[name] = read(path)
        expected = pool[name][:len(rows)]
        if [e.id for e in rows] != [e.id for e in expected] or any(
            (x.question, x.sql, x.schema, x.db_id, tuple(x.databases)) !=
            (y.question, y.sql, y.schema, y.db_id, y.databases)
            for x, y in zip(rows, expected)
        ) or len(rows) != (200 if name == "test" else config[name]):
            raise ValueError(f"Prepared rows differ from Spider: {name}")
        bad = {e.id: error for e in rows if (error := check(e))}
        print(name, len(rows) - len(bad), "correct of", len(rows), bad, flush=True)
        if name == "test" and bad:
            raise ValueError("Invalid test references")
        issues.update(bad)

    groups = {"validation": [], "sft": [], "grpo": [], "test": original["test"]}
    seen = set()
    for name in ("sft", "grpo"):
        for e in original[name]:
            if e.id in issues or question(e) in seen:
                continue
            seen.add(question(e))
            groups["validation" if e.db_id in HOLDOUT else name].append(e)
    reserves = iter(pool["grpo"][config["grpo"]:])
    for name in ("sft", "grpo"):
        while len(groups[name]) < config[name]:
            e = next(reserves)
            if e.db_id in HOLDOUT or question(e) in seen or check(e):
                continue
            groups[name].append(e)
            seen.add(question(e))
    if {e.db_id for e in groups["validation"]} != HOLDOUT:
        raise ValueError("Incomplete validation holdout")
    verify(groups)
    save(CLEAN, {k: v for k, v in groups.items() if k != "test"})
    print("Verified", {k: len(v) for k, v in groups.items()})


if __name__ == "__main__":
    main()
