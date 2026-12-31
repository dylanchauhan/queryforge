#!/bin/bash
# Rehearse the real transfer locally without SSH, GPU use or model downloads.
set -euo pipefail
: "${SFT_RUN:?Set SFT_RUN to your completed combined run}"
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
python="$PWD/.venv/bin/python"
"$python" -m queryforge.transfer pilot "$stage" 0.90 1 0 >/dev/null
mkdir -p "$stage/payload/init/adapter"
rsync -rz --files-from="$stage/upload.txt" ./ "$stage/payload/"
rsync -rz "$stage/pool.jsonl" "$stage/payload/"
rsync -rz "$SFT_RUN/stats.json" "$stage/payload/init/"
rsync -rz "$SFT_RUN/adapter/"{adapter_config.json,adapter_model.safetensors} "$stage/payload/init/adapter/"
cd "$stage/payload"
PYTHONPATH=src "$python" - <<'PY'
import json
from pathlib import Path
from queryforge.grpo import paths, read, scores
from queryforge.pilot import signature

rows = read(Path("pool.jsonl"))
info = json.loads(Path("../preflight.json").read_text())
assert signature(Path("init/adapter/adapter_model.safetensors")) == info["sft"]
assert {p for e in rows for p in paths(e)} == set(Path(".").rglob("*.sqlite"))
assert set(Path(".").rglob("*.jsonl")) == {Path("pool.jsonl")}
for e in rows:
    group = scores(e, [e.sql, "SELECT 1 WHERE 0", "SELECT FROM", "SELECT 1; SELECT 2"])
    assert group[0].reward == 1 and group[2].reward == group[3].reward == 0
print(f"Offline pilot rehearsal passed for {len(rows)} candidates")
PY
