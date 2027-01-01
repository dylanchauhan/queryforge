import runpy
import sqlite3
from pathlib import Path


def test_first_executable_uses_no_gold(tmp_path):
    choose = runpy.run_path(str(Path("scripts/replay-fallback.py")))["choose"]
    db = tmp_path / "test.sqlite"
    sqlite3.connect(db).close()
    invalid = ("grpo", "SELECT missing")
    empty = ("base", "SELECT 1 WHERE 0")
    last = ("few", "SELECT 1")
    assert choose(db, [invalid, empty, last]) == empty
    assert choose(db, [invalid, ("base", "DELETE FROM t"), last]) == last
    assert choose(db, [invalid, ("base", "SELECT missing")]) == invalid
    assert choose(db, [last, empty]) == last
