"""Regrade saved validation SQL and describe result differences without changing rewards."""
import json
import sqlite3
import sys
from collections import Counter
from itertools import permutations
from pathlib import Path

from queryforge.grader import execute, grade, parse
from queryforge.preflight import check_predictions
from queryforge.validate import CLEAN, RAW, read

folder = Path(sys.argv[1]) / "validation"
rows = read(CLEAN / "validation.jsonl")
check_predictions(folder, rows, 256)
base_correct = {r["id"] for r in map(json.loads, (folder / "base.jsonl").read_text().splitlines())
                if r["status"] == "correct"}
failures = []
for e, line in zip(rows, (folder / "sft.jsonl").read_text().splitlines(), strict=True):
    r = json.loads(line)
    sql = r["sql"]
    db = RAW / e.databases[0]
    status = grade(sql, e.sql, [db]).status
    if status != r["status"]:
        raise ValueError(f"Grading mismatch at {e.id}")
    if status == "correct":
        continue
    detail = ""
    try:
        parse(sql)
        width, actual = execute(db, sql, 2)
        expected_width, gold = execute(db, e.sql, 2)
        if width != expected_width:
            cause = "column count"
        elif len(gold) != len(actual):
            cause = "row count"
        elif Counter(actual) == Counter(gold):
            cause = "row order"
        elif width <= 5 and any(Counter(tuple(row[i] for i in perm) for row in actual)
                                == Counter(gold) for perm in permutations(range(width))):
            cause = "column permutation matches unordered rows"
        else:
            cause = "different values"
    except (sqlite3.Error, ValueError, TimeoutError, OverflowError) as exc:
        detail = str(exc)
        cause = detail.partition(":")[0] or type(exc).__name__
    failures.append(dict(id=e.id, lost_vs_base=e.id in base_correct, db=e.db_id, question=e.question, gold=e.sql,
                         prediction=sql, status=status, cause=cause, detail=detail, tags=r["tags"]))
(folder.parent / "sft-failures.jsonl").write_text("".join(json.dumps(f)+"\n" for f in failures))
print(Counter((f["status"], f["cause"]) for f in failures))
print(Counter(f["db"] for f in failures))
print("Lost vs base", Counter(f["cause"] for f in failures if f["lost_vs_base"]))
