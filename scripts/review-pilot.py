"""Verify the GPU's pilot rewards offline before considering a longer run."""
import json
from pathlib import Path
import sys

from queryforge.grpo import candidates, eligible, scores
from queryforge.pilot import summary
from queryforge.validate import read


def review(run):
    def load(name):
        return json.loads((run / name).read_text())

    def lines(name):
        return [json.loads(line) for line in (run / name).read_text().splitlines()]

    if (run / "exit-code").read_text().strip() != "0":
        raise ValueError("Pilot failed")
    stats = load("grpo-stats.json")
    cfg = stats["config"]
    if stats["sft_sha256"] != load("preflight.json")["sft"]:
        raise ValueError("SFT adapter mismatch")
    pool = read(run / "pool.jsonl")
    if pool != candidates(cfg["pilot_candidates"], cfg["seed"]):
        raise ValueError("Pilot pool mismatch")
    chosen = {}
    for e, row in zip(pool, lines("screen.jsonl"), strict=True):
        grades = scores(e, row["raw"])
        if e.id != row["id"] or len(grades) != 4 or [g.reward for g in grades] != row["rewards"]:
            raise ValueError(f"Inconsistent screening at {e.id}")
        if eligible(e, grades, cfg):
            chosen[e.id] = e
    if list(chosen) != [e["example_id"] for e in load("selection.json")]:
        raise ValueError("Incorrect selection")
    samples = lines("samples.jsonl")
    report = summary(samples, cfg["pilot_steps"], chosen)
    for row in samples:
        grade = scores(chosen[row["id"]], [row["raw"]])[0]
        if (grade.status, grade.reward) != (row["status"], row["reward"]):
            raise ValueError(f"Inconsistent reward at step {row['step']}")
    if any(stats[k] != v for k, v in report.items()):
        raise ValueError("Summary mismatch")
    print(json.dumps(dict(report, selected=len(chosen)), indent=2))
    if report["groups_with_reward_signal"] == 0:
        print("No within-group reward differences. Investigate before further training.")


if __name__ == "__main__":
    review(Path(sys.argv[1]))
