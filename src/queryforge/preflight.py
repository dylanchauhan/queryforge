"""Combined job contract. Runs offline and before GPU dependencies are installed."""
from collections import Counter
import hashlib
import json
from pathlib import Path

from .prompt import DEMO_IDS
from .validate import CLEAN, RAW, read, verify

VARIANTS = ("base", "few", "sft")


def check_inputs(include_grpo=False):
    sizes = json.loads(Path("configs/splits.json").read_text())
    lock = json.loads(Path("configs/clean.json").read_text())
    groups = {}
    for name in ("sft", "validation"):
        path = CLEAN / f"{name}.jsonl"
        if hashlib.sha256(path.read_bytes()).hexdigest() != lock[path.name]:
            raise ValueError(f"Unexpected {name} data")
        rows = groups[name] = read(path)
        if len({e.id for e in rows}) != len(rows):
            raise ValueError(f"Duplicate {name} IDs")

    train, val = groups["sft"], groups["validation"]
    if len(train) != sizes["sft"] or not set(DEMO_IDS) <= {e.id for e in train}:
        raise ValueError("Wrong SFT size or missing demonstrations")
    rule = sizes["validation"]
    counts = Counter(e.db_id for e in val)
    if len(counts) != rule["databases"] or set(counts.values()) != {rule["per_database"]}:
        raise ValueError("Wrong validation database distribution")
    verify(groups)
    for e in val:
        if len(e.databases) != 1 or not (RAW / e.databases[0]).is_file():
            raise ValueError(f"Missing validation SQLite file for {e.db_id}")
    return dict(sft=len(train), validation=len(val), databases=len(counts),
                predictions=(len(VARIANTS) + int(include_grpo))*len(val), validation_sha256=lock["validation.jsonl"])


def check_predictions(directory, rows, limit, include_grpo=False):
    """Check the serialized files too, including prompt pairing and demo identity."""
    expected = [(e.id, e.db_id) for e in rows]
    variants = VARIANTS + (("grpo",) if include_grpo else ())
    for name in variants:
        with (directory / f"{name}.jsonl").open() as stream:
            data = [json.loads(line) for line in stream]
        if [(r["id"], r["db_id"]) for r in data] != expected:
            raise ValueError(f"Unpaired rows in {name}")
        demos = list(DEMO_IDS) if name == "few" else []
        if any(r["variant"] != name or r["demo_ids"] != demos or r["tokens_out"] > limit
               for r in data):
            raise ValueError(f"Wrong variant or generation limit in {name}")
        if name == "base":
            prompts = [r["prompt"] for r in data]
        if name in ("sft", "grpo") and [r["prompt"] for r in data] != prompts:
            raise ValueError(f"{name.upper()} prompts differ from base")
    return len(expected) * len(variants)


if __name__ == "__main__":
    import sys
    print(json.dumps(check_inputs("--grpo" in sys.argv[1:])), flush=True)
