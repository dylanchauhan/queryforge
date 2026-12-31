"""Fail before SSH if an SFT run, candidate database or reward is inconsistent."""
import hashlib
import json
from collections import Counter
from pathlib import Path

from .grpo import SYNTH, paths, scores
from .validate import CLEAN, read, verify


def signature(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_run(run, pool):
    stats = json.loads((run / "stats.json").read_text())
    meta = json.loads((run / "validation/environment.json").read_text())
    cfg = json.loads(Path("configs/sft.json").read_text())
    lock = json.loads(Path("configs/clean.json").read_text())
    weights = run / "adapter/adapter_model.safetensors"
    adapter = json.loads((run / "adapter/adapter_config.json").read_text())
    if not (stats["complete"] and (run / "exit-code").read_text().strip() == "0"
            and stats["config"] == cfg and stats["revision"]
            and stats["revision"] == meta["revision"]
            and cfg["model"] == meta["model"] == adapter["base_model_name_or_path"]
            and adapter["r"] == cfg["rank"] and set(adapter["target_modules"]) == set(cfg["targets"])
            and signature(weights) == meta["sft"]
            and meta["validation_sha256"] == lock["validation.jsonl"]):
        raise ValueError("Incomplete SFT run or mismatched adapter, configuration or revision")
    if not pool or len({e.id for e in pool}) != len(pool):
        raise ValueError("Empty pool or duplicate candidate IDs")
    verify({"selected": pool, "sft": read(CLEAN / "sft.jsonl"),
            "validation": read(CLEAN / "validation.jsonl")})
    sizes = json.loads(Path("configs/splits.json").read_text())
    allowed = {f"synthetic-{i:02}" for i in range(sizes["synthetic_train"])}
    if signature(SYNTH / "grpo.jsonl") != json.loads((SYNTH / "manifest.json").read_text())["grpo.jsonl"]:
        raise ValueError("Changed synthetic training data")
    for e in pool:
        if e.source == "synthetic":
            if e.db_id not in allowed or set(e.databases) != {
                    f"{e.db_id}-{i}.sqlite" for i in (1, 2)}:
                raise ValueError("Unexpected synthetic training population")
        elif e.source != "spider":
            raise ValueError("Unexpected data source")
        if [r.reward for r in scores(e, [e.sql, "DROP TABLE blocked"])] != [1., 0.]:
            raise ValueError(f"Bad reward for {e.id}")
    files = {p for e in pool for p in paths(e)}
    return dict(sft=meta["sft"], revision=stats["revision"],
                candidates=Counter(e.source for e in pool), databases=len(files),
                database_bytes=sum(p.stat().st_size for p in files))


def summary(samples, steps, selected):
    groups = Counter()
    for index, row in enumerate(samples):
        if row["step"] != index // 4 + 1 or row["id"] not in selected:
            raise ValueError("Unexpected GRPO step or prompt")
        if row["id"] != samples[index - index % 4]["id"]:
            raise ValueError("Cross-prompt group")
        groups[row["status"]] += 1
    if len(samples) != 4 * steps or not steps:
        raise ValueError("Incomplete sample log")
    varied = sum(len({r["reward"] for r in samples[i:i+4]}) > 1
                 for i in range(0, len(samples), 4))
    return dict(steps=steps, outcomes=groups, groups_with_reward_signal=varied,
                unique_prompts=len({r["id"] for r in samples}),
                mean_reward=sum(r["reward"] for r in samples)/len(samples),
                valid_rate=(groups["correct"] + groups["wrong"])/len(samples))
