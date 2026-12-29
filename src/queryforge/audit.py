"""Explain validation failures without calling a model or opening test data."""
import argparse
import json
import sqlite3
from collections import Counter
from pathlib import Path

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
    return dict(counts=counts, invalid_by_cause=causes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="+", type=Path)
    for path in parser.parse_args().files:
        print(path, json.dumps(audit(path)))
