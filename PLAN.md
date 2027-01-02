# Training complete · frozen evaluation pending separate approval

The [registered rule](docs/grpo-final-rule.md) selects **v3**. On 300
validation questions it solved 194 versus SFT 186, with a paired 95%
interval of +1.00 to +5.00 percentage points. Training is closed.
See [results and shortcut audit](RESULTS.md#final-learning-rate-experiment).

## Locked checkpoints

- Base Qwen/Qwen2.5-Coder-0.5B-Instruct at ea3f2471cf1b1f0db85067f1ef93848e38e88c25.
- SFT qf-combined-20261231T214258Z/adapter at SHA-256
  57ad7edbef207c77e071ad89e3b0372b953951b43df30608f9a2bbfa94abbe83.
- GRPO v3 qf-grpo-20270102T074448Z/adapter on merged SFT at SHA-256
  67067b031ce63786648c21b5103a6e31e1f61009f810ac90a3c94bf62f0fba45.

Estimated cumulative spend $1.56 including storage, leaving $18.44 of $20.
The pod stopped after sync. Neither frozen split has been evaluated.

## Proposed one-time evaluation · approval required

Use the existing three checkpoints, greedy BF16 and 256 output tokens.
Score 200 Spider dev and 100 synthetic questions separately (900 predictions).
At about 0.44 seconds per answer, generation alone takes about seven minutes.
Allow 12–25 minutes including loading and staging ($0.18–0.38 at $0.90/hour).
Request a 30-minute automatic stop ($0.45 running cost at that rate).
No deployment, transfer or test access until explicit approval.

After approval only, stage the repository, pinned cloud environment, both
adapter directories, validation environment metadata and the two verified
test manifests with their database files on one 4090. Set automatic stop
before starting. From the staged project root, with the environment active,
use this exact command. The ordinary grpo target retrains and evaluates
validation only. This evaluation command requires no training.

```bash
timeout 1500 python -u - <<'PY'
from pathlib import Path
import hashlib, json
from queryforge.backend import TransformersWorker, attach, load
from queryforge.evaluate import run
from queryforge.validate import PREP, RAW, read

root = Path("runs")
sft = root / "qf-combined-20261231T214258Z/adapter"
rl = root / "qf-grpo-20270102T074448Z"
meta = json.loads((rl / "validation/environment.json").read_text())
out = root / "final-once"
synth = Path("data/prepared/synthetic")
def verify(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(path)
for label, adapter in [("sft", sft), ("grpo", rl / "adapter")]:
    verify(adapter / "adapter_model.safetensors", meta[label])
model, tokenizer = load(meta)
out.mkdir(exist_ok=False)
sets = {}
for name, folder, db, count, digest in [
    ("spider", PREP, RAW, 200, "405a7fc4306df21acc8b8977a1c507b823f5431a9baf0b909a73c3d77f73af90"),
    ("synthetic", synth, synth, 100, "9c8457e1fd242f836a7a775f25e1c28525f9aea87194769ce527cc66e14e93c7"),
]:
    file = folder / "test.jsonl"
    verify(file, digest)
    rows = read(file)
    if len(rows) != count or len({e.id for e in rows}) != count:
        raise ValueError(name)
    for e in rows:
        if len(set(e.databases)) != (2 if name == "synthetic" else 1):
            raise ValueError(e.id)
        if any(not (db / p).is_file() for p in e.databases):
            raise FileNotFoundError(e.id)
    sets[name] = (rows, db)
for label, adapter in [("base", None), ("sft", sft), ("grpo", rl / "adapter")]:
    if adapter:
        model = attach(model, adapter)
    for name, (rows, db) in sets.items():
        path = out / f"{name}-{label}.jsonl"
        run(TransformersWorker(model, tokenizer), rows, [], db, path, None,
            limit=256, variant=label)
        if [json.loads(line)["id"] for line in path.read_text().splitlines()] != [e.id for e in rows]:
            raise ValueError(path)
PY
```

Copy runs/final-once back immediately and verify shutdown. If interrupted,
preserve partial results and review before any retry. Report paired wins,
losses, execution accuracy, validity, latency and database-clustered
uncertainty per split. Do not tune on either test. Then prepare the demo,
model card and data card.
