import json

import pytest

from queryforge.data import Example
from queryforge.pilot import summary
from queryforge.preflight import check_predictions


def test_signal_counts_and_incomplete_groups():
    rows = [dict(step=i//4+1, id="p", status=status,
                 reward={"correct": 1., "wrong": .1, "invalid": 0.}[status])
            for i, status in enumerate(["correct", "wrong", "invalid", "invalid"] + ["wrong"]*4)]
    stats = summary(rows, 2, {"p"})
    assert stats["groups_with_reward_signal"] == 1
    assert stats["valid_rate"] == .75
    assert stats["mean_reward"] == pytest.approx(1.5/8)
    with pytest.raises(ValueError, match="Incomplete"):
        summary(rows[:-1], 2, {"p"})
    rows[2]["id"] = "b"
    with pytest.raises(ValueError, match="Cross-prompt"):
        summary(rows, 2, {"p", "b"})


def test_four_way_comparison(tmp_path):
    from queryforge.prompt import DEMO_IDS
    row = Example("v", "spider", "db", ("db.sqlite",), "a(x)", "q", "SELECT 1")
    for name in ("base", "few", "sft", "grpo"):
        record = dict(id="v", db_id="db", variant=name, tokens_out=5,
                      demo_ids=DEMO_IDS if name == "few" else [], prompt="same")
        path = tmp_path / f"{name}.jsonl"
        path.write_text(json.dumps(record))
    assert check_predictions(tmp_path, [row], 256, True) == 4
    path.write_text(json.dumps(dict(record, prompt="different")))
    with pytest.raises(ValueError, match="GRPO prompts"):
        check_predictions(tmp_path, [row], 256, True)


def test_pilot_replay(tmp_path, monkeypatch):
    import runpy
    import sqlite3
    from pathlib import Path
    from queryforge import grpo
    from queryforge.data import save
    from queryforge.validate import RAW

    script = Path("scripts/review-pilot.py").resolve()
    monkeypatch.chdir(tmp_path)
    RAW.mkdir(parents=True)
    sqlite3.connect(RAW / "db.sqlite").close()
    e = Example("v", "spider", "db", ("db.sqlite",), "", "q", "SELECT 1")
    monkeypatch.setattr(grpo, "candidates", lambda n, seed: [e])
    review = runpy.run_path(str(script))["review"]
    save(tmp_path, {"pool": [e]})
    (tmp_path / "exit-code").write_text("0")
    (tmp_path / "preflight.json").write_text(json.dumps({"sft": "fixture"}))
    raw = ["SELECT 1", "SELECT 2", "bad", "SELECT 1"]
    results = grpo.scores(e, raw)
    screen = dict(id=e.id, raw=raw, rewards=[r.reward for r in results])
    (tmp_path / "screen.jsonl").write_text(json.dumps(screen))
    (tmp_path / "selection.json").write_text(json.dumps([dict(example_id=e.id)]))
    rows = [dict(step=1, id=e.id, raw=s, status=r.status, reward=r.reward)
            for s, r in zip(raw, results)]
    stats = dict(summary(rows, 1, {e.id}), sft_sha256="fixture",
                 config=dict(pilot_candidates=1, seed=42, pilot_steps=1))
    (tmp_path / "grpo-stats.json").write_text(json.dumps(stats))
    samples = tmp_path / "samples.jsonl"
    samples.write_text("\n".join(map(json.dumps, rows)))
    review(tmp_path)
    rows[0]["reward"] = 0
    samples.write_text("\n".join(map(json.dumps, rows)))
    with pytest.raises(ValueError, match="Inconsistent reward"):
        review(tmp_path)


def test_screen_excludes_only_all_empty_gold(tmp_path, monkeypatch):
    import sqlite3
    from queryforge import grpo
    from queryforge.grader import Grade

    monkeypatch.setattr(grpo, "SYNTH", tmp_path)
    e = Example("p", "synthetic", "db", ("a.db", "b.db"), "", "q", "SELECT x FROM t")
    for name in e.databases:
        with sqlite3.connect(tmp_path / name) as db:
            db.execute("CREATE TABLE t(x)")
    cfg = {"exclude_empty_gold": True}
    mixed = [Grade("correct"), Grade("wrong")] * 2
    assert grpo.eligible(e, mixed, {})  # old pilot replay
    assert not grpo.eligible(e, mixed, cfg)
    with sqlite3.connect(tmp_path / "b.db") as db:
        db.execute("INSERT INTO t VALUES (0)")
    assert grpo.eligible(e, mixed, cfg)
    assert not grpo.eligible(e, [Grade("correct")] * 4, cfg)
