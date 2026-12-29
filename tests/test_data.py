import json
from pathlib import Path

import pytest

from queryforge.data import save, spider
from queryforge.grader import execute
from queryforge.synthetic import generate

CONFIG = json.loads(Path("configs/splits.json").read_text())


def test_frozen_config():
    indices = CONFIG["dev_indices"]
    assert len(set(indices)) == len(indices) == 200
    assert min(indices) >= 0 and max(indices) < 1034


def test_synthetic(tmp_path):
    splits = generate(tmp_path, CONFIG)
    train, test = splits["grpo"], splits["test"]
    assert (len(train), len(test)) == (900, 100)
    assert not {e.db_id for e in train} & {e.db_id for e in test}
    assert not {e.schema for e in train} & {e.schema for e in test}
    assert len({e.question for e in train + test}) == 1000
    second = tmp_path / "second"
    second.mkdir()
    assert splits == generate(second, CONFIG)
    for e in train + test:
        for path in e.databases:
            execute(tmp_path / path, e.sql, 1)
    for e in (train + test)[::50]:
        a, b = e.databases
        assert (tmp_path / a).read_bytes() != (tmp_path / b).read_bytes()
        for path in (a, b):
            assert (tmp_path / path).read_bytes() == (second / path).read_bytes()


def test_spider(tmp_path):
    def put(name, rows):
        (tmp_path / name).write_text(json.dumps(rows))

    def row(db, i):
        return dict(db_id=db, question=f"Question {i}", query=f"SELECT {i}")

    tables = []
    for db in ("a", "b"):
        folder = tmp_path / "database" / db
        folder.mkdir(parents=True)
        (folder / f"{db}.sqlite").touch()
        tables.append(dict(db_id=db, table_names_original=["T", "U"],
                           column_names_original=[[-1, "*"], [0, "id"], [1, "ref"]],
                           column_types=["text", "number", "number"],
                           primary_keys=[1], foreign_keys=[[2, 1]]))
    put("tables.json", tables)
    put("train_spider.json", [row("a", i) for i in [1, 1, 2, 3, 4]])
    put("dev.json", [row("b", i) for i in range(3)])
    config = dict(seed=42, dev_indices=[2], dev_size=3, sft=2, grpo=2)
    splits = spider(tmp_path, config)
    assert splits == spider(tmp_path, config)
    assert len({e.question for e in splits["sft"] + splits["grpo"]}) == 4
    assert all(e.db_id == "a" for e in splits["sft"] + splits["grpo"])
    test, = splits["test"]
    assert test.db_id == "b" and test.sql == "SELECT 2"
    assert test.schema == "T(id:number*)\nU(ref:number)\nFK U.ref->T.id"
    save(tmp_path, splits)
    with pytest.raises(ValueError, match="Frozen"):
        save(tmp_path, {"test": []})
    put("dev.json", [row("a", 1), row("b", 2), row("b", 3)])
    with pytest.raises(ValueError, match="overlap"):
        spider(tmp_path, config)


def test_generated_references(tmp_path):
    from queryforge.grader import reward

    splits = generate(tmp_path, CONFIG)
    save(tmp_path, splits)
    hashes = json.loads((tmp_path / "manifest.json").read_text())
    assert hashes["test.jsonl"] == "9c8457e1fd242f836a7a775f25e1c28525f9aea87194769ce527cc66e14e93c7"
    for rows in splits.values():
        for example in rows:
            assert reward(example.sql, example, tmp_path) == 1.0
