"""Post-hoc validation only. Choose the first executable saved SQL before grading."""
import json
import sqlite3
import sys
from collections import Counter
from pathlib import Path

from queryforge.grader import execute, grade, parse
from queryforge.validate import CLEAN, RAW, read


def choose(db, candidates):
    for label, sql in candidates:
        try:
            parse(sql)
            execute(db, sql, 2)
        except (sqlite3.Error, ValueError, OverflowError, TimeoutError):
            continue
        return label, sql
    return candidates[0]


def replay(run):
    labels = ("grpo", "base", "few")
    rows = read(CLEAN / "validation.jsonl")
    predictions = [list(map(json.loads, (run / "validation" / f"{v}.jsonl").read_text().splitlines()))
                   for v in labels]
    counts = Counter()
    for e, *items in zip(rows, *predictions, strict=True):
        if any(x["id"] != e.id or x["db_id"] != e.db_id or x["variant"] != v
               for v, x in zip(labels, items)):
            raise ValueError(f"Unpaired prediction at {e.id}")
        db = RAW / e.databases[0]
        label, sql = choose(db, [(v, x["sql"]) for v, x in zip(labels, items)])
        result = grade(sql, e.sql, [db])
        counts[label, result.status] += 1
    print(counts)
    print("Correct", sum(counts[v, "correct"] for v in labels), "of", len(rows))


if __name__ == "__main__":
    replay(Path(sys.argv[1]))
