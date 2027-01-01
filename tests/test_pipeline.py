import json
import os
from dataclasses import replace
from pathlib import Path
import subprocess

import pytest

from queryforge.data import Example
from queryforge.evaluate import extract, report, run
from queryforge.prompt import prompt
from queryforge.train import encode, estimate
from queryforge.validate import verify

E = Example("a", "spider", "db", ("db.sqlite",), "a(id:number*)", "Count a", "SELECT 1")


def test_disjoint_questions_and_databases():
    groups = {"sft": [E], "grpo": [replace(E, db_id="b", question="Something else")],
              "validation": [], "test": []}
    verify(groups)
    groups["grpo"] = [replace(E, db_id="b", question="COUNT   a ")]
    with pytest.raises(ValueError, match="Question leakage"):
        verify(groups)


@pytest.mark.parametrize("left,right", [
    ("sft", "grpo"), ("sft", "validation"), ("grpo", "validation"),
    ("sft", "test"), ("grpo", "test"), ("validation", "test"),
])
def test_no_database_exceptions(left, right):
    with pytest.raises(ValueError, match="Database leakage"):
        verify({left: [E], right: [replace(E, question="Different")]})


def test_seeded_allocation():
    from collections import Counter
    from queryforge.validate import allocate
    from queryforge.prompt import DEMO_IDS
    config = json.loads(Path("configs/splits.json").read_text())
    queries = ["SELECT 1", "SELECT * FROM a JOIN b ON a.id=b.id",
               "SELECT * FROM a WHERE id IN (SELECT id FROM b)"]
    rows = [replace(E, db_id=str(i // 25), id=DEMO_IDS[i] if i < 2 else str(i),
                    sql=queries[i % 3], question=str(i)) for i in range(4000)]
    groups = allocate(rows, config)
    assert groups == allocate(rows, config)
    assert groups != allocate(rows, dict(config, seed=43))
    verify(groups)
    assert set(DEMO_IDS) <= {e.id for e in groups["sft"]}
    assert len(groups["sft"]) == 2000 and len(groups["grpo"]) == 1500
    assert sorted(Counter(e.db_id for e in groups["validation"]).values()) == [20]*15
    with pytest.raises(ValueError, match="eligible"):
        allocate([replace(e, sql="SELECT 1") for e in rows], config)
    with pytest.raises(ValueError, match="capacity"):
        allocate(rows, dict(config, grpo=2000))


def test_shared_prompt():
    demo = replace(E, sql="SELECT 2", question="Example")
    text, truncated = prompt(E, len, [demo])
    assert not truncated and E.sql not in text and demo.sql in text
    assert text.endswith("<|im_start|>assistant\n")
    large = replace(E, schema="x"*2000+"\n"+E.schema)
    compact, truncated = prompt(large, len, limit=500)
    assert truncated and "a(id*)" in compact and E.question in compact and len(compact) <= 500


def test_completion_only():
    class Tokenizer:
        eos_token_id = 0

        def encode(self, text, add_special_tokens):
            assert not add_special_tokens
            return list(map(ord, text))

    row, _ = encode(E, Tokenizer(), {"prompt": 1024, "completion": 256})
    prefix = prompt(E, len)[0]
    assert row["labels"] == [-100]*len(prefix) + list(map(ord, E.sql)) + [0]
    assert row["input_ids"][:len(prefix)] == list(map(ord, prefix))


def test_summary():
    data = [dict(tags=["join", "group"], seconds=1, truncated=False, status=s)
            for s in ["correct", "wrong", "invalid", "timeout"]]
    result = report(data)
    assert result == report(data)
    assert result["join"] == result["group"] == result["overall"]
    assert result["join"]["accuracy"] == 0.25
    assert result["join"]["valid"] == 0.5
    assert result["join"]["timeout"] == 0.25
    assert result["join"]["ci95"] == [0, 0.75]


def test_output(tmp_path):
    class Worker:
        def request(self, text, limit=0):
            return len(text), 3, "```sql\nSELECT 1\n```"

    (tmp_path / "db.sqlite").touch()
    path = tmp_path / "pred.jsonl"
    run(Worker(), [E], [], tmp_path, path, "fixture")
    assert json.loads(path.read_text())["status"] == "correct"
    assert extract("SELECT 1; DROP TABLE a") == "SELECT 1; DROP TABLE a"
    with pytest.raises(FileExistsError):
        run(Worker(), [E], [], tmp_path, path, "fixture")


def test_timing_math():
    cfg = json.loads(Path("configs/sft.json").read_text())
    result = estimate([100]+[2]*9, 2000, cfg, 1.8)
    assert result["full_steps"] == 250 and result["training_usd"] == pytest.approx(0.25)


@pytest.mark.parametrize("rc", [0, 9])
def test_stop_on_exit(tmp_path, rc):
    # Mock the training command and network, including provider credentials.
    (tmp_path / "output").mkdir()
    (tmp_path / "received").touch()
    for name, cmd in {"timeout": 'test "$HF_HUB_ENABLE_HF_TRANSFER" = 0 || exit 91; ' + f"exit {rc}", "curl": 'echo "$@" > called'}.items():
        path = tmp_path / name
        path.write_text("#!/bin/sh\n" + cmd + "\n")
        path.chmod(0o755)
    env = dict(os.environ, PATH=f"{tmp_path}:/usr/bin:/bin", RUNPOD_API_KEY="fake",
               RUNPOD_POD_ID="fixture", HF_HUB_ENABLE_HF_TRANSFER="1")
    proc = subprocess.run(["bash", str(Path("cloud/remote.sh").resolve()), "timing", "1", "20"],
                          cwd=tmp_path, env=env)
    assert proc.returncode == rc
    assert (tmp_path / "output/exit-code").read_text().strip() == str(rc)
    assert '/fixture/action' in (tmp_path / "called").read_text()
    assert '"action":"stop"' in (tmp_path / "called").read_text()


def test_prompt_fks_survive_overflow():
    e = replace(E, schema="a(id:number*)\nb(a_id:number)\n"+"x"*1000+"\nFK b.a_id->a.id")
    text, cut = prompt(e, len, limit=450)
    assert cut and "FK b.a_id->a.id" in text
    assert "a(id*)" in text and "b(a_id)" in text


def test_runtime_and_cost_gate():
    from queryforge.train import projection
    from queryforge.transfer import runtime
    with pytest.raises(ValueError):
        runtime("combined", 1, 6, 15)
    with pytest.raises(ValueError, match="Full GRPO"):
        runtime("grpo", .90, 1.01, .54)
    assert runtime("grpo", .90, 1, .54) == 3820
    assert runtime("combined", 1, 2, 0) == 7020
    cfg = json.loads(Path("configs/sft.json").read_text())
    assert not projection([2]*10, 2000, cfg, 1, 200, 100)["proceed"]
    assert projection([2]*10, 2000, cfg, 1, 1200, 100)["proceed"]


def test_screening():
    from queryforge.grader import Grade
    from queryforge.grpo import mixed
    assert not mixed([Grade("correct")]*4)
    assert not mixed([Grade("invalid"), Grade("wrong")]*2)
    assert mixed([Grade("correct"), Grade("wrong")]*2)


def test_upload_only_selected_databases(tmp_path, monkeypatch):
    import shutil
    from queryforge.transfer import inputs
    from queryforge.data import save
    from queryforge.validate import CLEAN, RAW
    from queryforge.grpo import SYNTH
    for path in ("cloud/requirements.txt", "configs/sft.json", "configs/grpo.json", "configs/splits.json"):
        (tmp_path / path).parent.mkdir(exist_ok=True)
        shutil.copy(path, tmp_path / path)
    monkeypatch.chdir(tmp_path)
    RAW.mkdir(parents=True)
    SYNTH.mkdir(parents=True)
    (RAW / "db.sqlite").touch()
    (RAW / "unused.sqlite").touch()
    (RAW / "val.sqlite").touch()
    for db in ("a.sqlite", "b.sqlite"):
        (SYNTH / db).touch()
    save(CLEAN, {"sft": [E], "grpo": [E]*24,
                 "validation": [replace(E, databases=("val.sqlite",))]})
    save(SYNTH, {"grpo": [replace(E, source="synthetic",
                                 databases=("a.sqlite", "b.sqlite"))]*12})
    lock = Path("configs/clean.json")
    lock.write_text("{}")
    with pytest.raises(ValueError, match="Stale"):
        inputs("combined", tmp_path)
    shutil.copy(CLEAN / "manifest.json", lock)

    def databases(job):
        return {p.name for p in inputs(job, tmp_path) if p.suffix == ".sqlite"}
    import json
    config = Path("configs/grpo.json")
    config.write_text(json.dumps(dict(json.loads(config.read_text()), full_candidates=32)))
    assert databases("grpo") == {"a.sqlite", "b.sqlite", "db.sqlite", "val.sqlite"}
    assert {CLEAN / "sft.jsonl", CLEAN / "validation.jsonl"} <= set(inputs("grpo", tmp_path))
    assert not databases("timing")
    assert databases("combined") == {"val.sqlite"}
    assert databases("pilot") == {"a.sqlite", "b.sqlite", "db.sqlite"}


def test_audit_first_failure(tmp_path):
    from queryforge.audit import diagnose
    db = tmp_path / "example.sqlite"
    db.touch()
    assert diagnose(dict(tokens_out=5, raw="SELECT missing"), db) == "no such column"
    assert diagnose(dict(tokens_out=256, raw="SELECT"), db) == "length_limit"
    assert diagnose(dict(tokens_out=12, raw="Explanation: SELECT 1"), db) == "non_sql_prefix"


def test_spider_difficulty():
    from queryforge.difficulty import difficulty
    sql = {"from": {"table_units": ["a"], "conds": []}, "where": [], "groupBy": [],
           "having": [], "orderBy": [], "limit": None, "select": [False, [[0, None]]],
           "union": None, "except": None, "intersect": None}
    assert difficulty(sql) == "easy"
    assert difficulty(dict(sql, union=sql)) == "hard"
    sql.update(orderBy=["asc", [[0, [0, 1, False], None]]], limit=1)
    assert difficulty(sql) == "medium"
    assert difficulty(dict(sql, union=sql)) == "extra"
    assert difficulty(dict(sql, groupBy=[[0, 1, False]])) == "hard"


def test_paired_database_resampling():
    from queryforge.audit import clustered_intervals
    report = {"by_database": {"a": {"correct": 2}, "b": {"invalid": 2}}}
    intervals = clustered_intervals(report, report)
    assert intervals["first"] == [0, 1]
    assert intervals["second_minus_first"] == [0, 0]
    with pytest.raises(ValueError, match="Mismatched"):
        clustered_intervals(report, {"by_database": {"a": {"wrong": 1}, "b": {}}})


def test_first_job_limit():
    from queryforge.transfer import runtime
    with pytest.raises(ValueError, match="job limit"):
        runtime("combined", .89, 5.01, 0)
    assert runtime("combined", .89, 5, 0) == 14400


def test_balanced_gpu_contract(tmp_path, monkeypatch):
    from queryforge.data import save
    from queryforge.preflight import check_inputs, check_predictions, VARIANTS
    from queryforge.prompt import DEMO_IDS
    from queryforge.validate import CLEAN, RAW
    cfg = json.loads(Path("configs/splits.json").read_text())
    monkeypatch.chdir(tmp_path)
    Path("configs").mkdir()
    Path("configs/splits.json").write_text(json.dumps(cfg))
    RAW.mkdir(parents=True)
    rows = []
    for i in range(15):
        name = f"v{i}"
        (RAW/name).touch()
        rows.extend(replace(E, id=f"{name}-{j}", question=f"{name}-{j}", db_id=name,
                            databases=(name,)) for j in range(20))
    ids = list(DEMO_IDS) + [str(i) for i in range(1998)]
    save(CLEAN, {"sft": [replace(E, id=i) for i in ids], "validation": rows})
    Path("configs/clean.json").write_bytes((CLEAN/"manifest.json").read_bytes())
    assert check_inputs()["predictions"] == 900
    for name in VARIANTS:
        with Path(f"{name}.jsonl").open("w") as out:
            for e in rows:
                print(json.dumps(dict(id=e.id, db_id=e.db_id, tokens_out=256, variant=name,
                                      demo_ids=DEMO_IDS if name=="few" else [], prompt=e.question)),
                      file=out)
    assert check_predictions(tmp_path, rows, 256) == 900
    Path("sft.jsonl").write_text("")
    with pytest.raises(ValueError, match="Unpaired"):
        check_predictions(tmp_path, rows, 256)
    (RAW/"v4").unlink()
    with pytest.raises(ValueError, match="Missing validation"):
        check_inputs()
    (CLEAN/"validation.jsonl").write_text("")
    with pytest.raises(ValueError, match="Unexpected validation"):
        check_inputs()
