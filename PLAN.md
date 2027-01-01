# Validation complete · decision before frozen evaluation

On 300 paired questions, base scored 143, two-shot 145, SFT 186 and
SFT + GRPO 187. See [the flip and reward audit](RESULTS.md#nine-changes-in-correctness).
Keep SFT as the reference. Estimated cumulative rental and storage spend
was $0.82 ($19.18 of $20 left) at the last shutdown, based on the initial
$10 credit and ending balance. Reconcile storage and live rates before approval.
Full GRPO now defaults to $1 per job. No further training is scheduled.

## Training-only screening change

PR #1 merged. The [offline diagnostics](RESULTS.md#training-diagnostics)
found seven mixed groups with no reference rows in any population.
Future training excludes these prompts by default. The saved checkpoint
and evaluation rules are unchanged. No accuracy gain has been measured.
If testing this change, compare against the original run with the same
seed, candidate pool, learning rate and 150 updates before changing anything
else. Estimated $0.30–0.45 at the earlier rate, subject to separate approval.
The smaller pool may reduce coverage of legitimate empty answers.

## Optional alternatives before locking the models

Choose at most one before opening either test. Estimates use the 18m34s
validation run at $0.90/hour, including evaluation, plus a startup allowance.
Use the same seed, pool, SFT weights and validation questions. Neither is approved.

| Single change | Expected effect | Risk | Estimate |
|---|---|---|---|
| Raise learning rate from 5e-6 to 1e-5 for 150 steps | More changes to SQL, possibly more schema repairs | Lose correct joins or reinforce accidental matches | $0.30–0.45 |
| Keep 5e-6 and train 300 steps | More practice on difficult prompts, potentially fewer invalid references | Repeating 135 prompts may overfit empty results | $0.37–0.55 |

Choose between locking now and one controlled comparison. Another validation search increases selection bias.
Any experiment needs its own approval, runtime cap below $1 and config change.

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
rl = root / "qf-grpo-20270101T053719Z"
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
