"""Replay a completed run locally using training artifacts only."""
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

from queryforge.grpo import eligible, mixed, scores
from queryforge.validate import read


def diagnose(run):
    def lines(name):
        return list(map(json.loads, (run / name).read_text().splitlines()))

    history = json.loads((run / "latest/trainer_state.json").read_text())["log_history"]
    cfg = json.loads((run / "grpo-stats.json").read_text())["config"]
    pool = read(run / "pool.jsonl")
    selected = {}
    excluded = set()
    for e, row in zip(pool, lines("screen.jsonl"), strict=True):
        grades = scores(e, row["raw"])
        if e.id != row["id"] or len(grades) != 4 or row["rewards"] != [g.reward for g in grades]:
            raise ValueError(f"Screen mismatch at {e.id}")
        if mixed(grades) and not eligible(e, grades, {"exclude_empty_gold": True}):
            excluded.add(e.id)
        if eligible(e, grades, cfg):
            selected[e.id] = e
    samples = lines("samples.jsonl")
    if len(samples) != 4 * len(history) or len(history) != cfg["full_steps"]:
        raise ValueError("Incomplete full run")
    removed, contrasts = Counter(), Counter()
    for i, state in enumerate(history):
        group = samples[4*i:4*i+4]
        e = selected[group[0]["id"]]
        grades = scores(e, [x["raw"] for x in group])
        for x, g in zip(group, grades, strict=True):
            if (x["id"], x["step"], x["status"], x["reward"]) != (
                    e.id, i+1, g.status, g.reward) or state["step"] != i+1:
                raise ValueError(f"Training mismatch at step {i+1}")
            if e.id in excluded:
                removed[g.status] += 1
        contrasts[tuple(sorted({g.reward for g in grades}))] += 1
    print("Pool, selected, all-empty mixed prompts", len(pool), len(selected), len(excluded))
    print("Affected historical completions", removed, "Reward sets", contrasts)
    for start in range(0, len(history), 50):
        window = history[start:start+50]
        stats = {k: mean(x[k] for x in window) for k in
                 ("reward", "reward_std", "kl", "grad_norm", "entropy",
                  "completions/mean_length", "learning_rate")}
        stats["unique_raw"] = mean(len({x["raw"] for x in samples[i:i+4]})
                                   for i in range(start*4, (start+len(window))*4, 4))
        print(start+1, stats)


if __name__ == "__main__":
    diagnose(Path(sys.argv[1]))
