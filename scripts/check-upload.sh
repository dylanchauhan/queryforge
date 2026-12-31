#!/bin/bash
# Exercise the real file allowlist against a temporary local directory only.
set -euo pipefail
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
python="$PWD/.venv/bin/python"
"$python" -m queryforge.transfer combined "$stage" 1 5 0 >/dev/null
mkdir "$stage/payload"
rsync -rz cloud/remote.sh "$stage/payload/"
cmp cloud/remote.sh "$stage/payload/remote.sh"
rsync -rz --files-from="$stage/upload.txt" ./ "$stage/payload/"
cd "$stage/payload"
PYTHONPATH=src "$python" -S -m queryforge.preflight
PYTHONPATH=src "$python" - <<'PY'
from pathlib import Path
from queryforge.validate import CLEAN, RAW, check, read

rows = read(CLEAN / "validation.jsonl")
expected = {RAW / row.databases[0] for row in rows}
actual = set(Path(".").rglob("*.sqlite"))
if expected != actual or set(Path(".").rglob("*.jsonl")) != {
    CLEAN / "sft.jsonl", CLEAN / "validation.jsonl"
}:
    raise SystemExit("Unexpected upload contents")
for row in rows:
    error = check(row)
    if error:
        raise SystemExit(f"Broken reference {row.id}: {error}")
size = sum(p.stat().st_size for p in Path(".").rglob("*") if p.is_file())
print(f"Local payload {size/1e6:.2f} MB, {len(actual)} SQLite files, {len(rows)} references passed")
PY
