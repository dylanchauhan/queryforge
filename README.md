# QueryForge

Can a small code model learn to write better SQLite queries from execution feedback?
The repository includes cleaned Spider splits, local Qwen evaluation, execution rewards a budget-gated LoRA job and GRPO pilot. See [validation results](RESULTS.md) and the [GPU launch guide](cloud/README.md).

## Run locally

From the repository root with Python 3.10+ and Make, run the following.

```sh
make setup
make test synthetic
```

The tests run on CPU without a Spider download. Synthetic output goes to
`data/prepared/synthetic/`. Each of 20 domains has 50 questions and two
independently seeded populations. Domains 18 and 19 are reserved for testing.
All domains share a two-table structure and question templates, so this tests
transfer to unseen names and data within that structure.

## Prepare Spider 1.0

1. On [Yale's Spider 1.0 page](https://yale-lily.github.io/spider), choose **Getting Started → Spider Dataset**. Download and unzip locally.
2. Locate the folder containing `train_spider.json`, `dev.json`, `tables.json` and `database/<db_id>/<db_id>.sqlite`. Put that folder at `data/spider` or pass its path below. Preserve the original dev file order.
3. Run `make spider` or `make spider SPIDER="/path/to/spider"`.

| Output under data/prepared | Source | Rows |
| --- | --- | ---: |
| spider/sft.jsonl | train_spider | 2,000 |
| spider/grpo.jsonl | train_spider | 1,500 |
| spider/test.jsonl | dev | 200 |
| synthetic/grpo.jsonl | generated | 900 |
| synthetic/test.jsonl | generated | 100 |

These are configured counts. Seed 42 and the exact zero-based dev indices live in
`configs/splits.json`. The adapter checks the dev length (1,034) and all train/dev
database IDs. It assumes the canonical release order and cannot detect a reordered
file on the first run. Repeated prompts and identical SQL within a database are
deduplicated before allocating training rows. No extra Spider datasets are used.
The JSONL hashes in each local manifest protect against drift on reruns. Keep
all datasets local. Use a separate `--output` directory for experiments.

Each row follows `queryforge.data.Example`. Schema stars denote primary keys and
arrows point from foreign keys to referenced columns. Database paths resolve
relative to the original Spider folder or the prepared synthetic folder.

```python
import json
from pathlib import Path
from queryforge.data import Example
from queryforge.grader import classify, reward

root = Path("data/prepared/synthetic")
with (root / "grpo.jsonl").open() as rows:
    example = Example(**json.loads(next(rows)))
print(classify(example.sql), reward(example.sql, example, root))
```

## Validation and Mac evaluation

Run `make validate` after preparing Spider in `data/spider`. If migrating
from the 113-row split, archive the old `data/clean` directory under a fresh
name in `runs/` first. The writer refuses to overwrite changed data.
Only **data/clean/** supplies Spider training and validation rows. Prepared
SFT and GRPO files above are source snapshots and can share databases.
Both frozen tests stay in `data/prepared/` and are excluded from training.

### Reproducible selection

1. Use the entire training pool. Order rows by SHA-256 of `42:<zero-based index>`,
   keep the first unique question and SQL per database, check references with
   SQLGlot and read-only SQLite, and keep the first usable occurrence of each
   case-folded, whitespace-normalized question across databases.
2. Order databases by SHA-256 of `42:<db_id>`. Reserve the two demonstration
   databases for SFT. Take the first 15 remaining databases with 20–30 usable
   rows whose first 20 include simple, join and nested reference tags.
   Score those 20 per database, keeping the entire database out of training.
   The upper bound limits how many examples we discard from a pool of 3,966.
   This is a balanced diagnostic sample biased toward medium-size question
   pools and diverse SQL. It need not represent all Spider schemas.
3. Add remaining databases in that same order to the demonstration databases
   until SFT has capacity for 2,000. Take the first 2,000 in seeded row order.
   Draw 1,500 GRPO rows in seeded order from the remaining databases.
   Unused rows never cross database boundaries. Check all six pairs including
   the Spider test for shared databases and normalized questions.
4. `configs/splits.json` holds the parameters. `configs/clean.json` pins the
   three file hashes during validation and cloud preflight. Investigate any
   mismatch before training. No predictions enter the selection rule.

For Apple Silicon with Xcode Command Line Tools, download the
[llama-cpp-python 0.3.7 source archive](https://pypi.org/project/llama-cpp-python/0.3.7/#files)
and only [Qwen2.5-Coder-0.5B-Instruct-f16.gguf](https://huggingface.co/bartowski/Qwen2.5-Coder-0.5B-Instruct-GGUF/blob/main/Qwen2.5-Coder-0.5B-Instruct-f16.gguf)
into Downloads. The CPU worker uses Accelerate and runs without a server.

```sh
bash scripts/build-mac.sh ~/Downloads/llama_cpp_python-0.3.7.tar.gz
make smoke
make baseline OUT=runs/expanded
.venv/bin/python -m queryforge.audit --paired runs/expanded/validation-{zero,few}.jsonl
```

Use MODEL and OUT to override paths. Each new output directory contains raw
predictions, extracted SQL, full prompts, generation times and per-tag JSON
metrics. Logs stay local. The runner refuses to overwrite predictions.
Qwen ChatML carries a fixed SQLite instruction, compact schema and question.
Two-shot inserts two fixed SFT examples. Oversize schemas compact type labels and retain foreign keys between selected tables. Greedy decoding stops at EOS or 256 tokens.
Only an outer Markdown fence is stripped before grading. The Mac runner is for local diagnostics. Paired training comparisons use
`queryforge.backend` with a fresh Transformers BF16 base, merged SFT and
optionally a GRPO adapter on top of SFT. All variants use the same greedy
generation configuration. GPU benchmarks have not been run.

## Training and verification

- [Cloud guide](cloud/README.md) covers `make timing`, `make combined`,
  `make pilot` and `make grpo`. Use a dedicated, separately approved Pod.
- `src/queryforge/train.py` masks the prompt and trains attention LoRA.
  `src/queryforge/grpo.py` selects partially solved training prompts, samples
  groups of four and logs SQL rewards. The pilot stops at ten optimizer steps.
- `src/queryforge/objective.py` implements the clipped loss and group advantages.
  CPU CI runs the pinned stack with a random tiny Qwen2 and compares TRL
  advantages, loss and gradients. Local tests skip that module without torch.
- The [measured results](RESULTS.md) include the original error audit and
  the rerun after preserving schema links.

## Grading contract

Supply one raw SELECT, including WITH or compound SELECTs. SQLGlot parses and
tags queries. SQLite enforces single-statement execution, read-only access,
a restrictive authorizer and a cooperative two-second deadline per execution.
The grader limits output to 50,000 rows and approximately 8 MB. Use trusted
database files. Run in an isolated worker with hard resource limits before
accepting arbitrary public input.

Column position, width, duplicates and NULLs matter. Floats round to six decimal
places. Only a top-level ORDER BY in the reference requires identical row order,
including ties. Otherwise row order is ignored. This is a project metric,
distinct from the official Spider evaluator.

A match on every population earns 1.0. A query that runs everywhere but disagrees
earns 0.1. Invalid or timed-out queries earn 0.0. Reference errors propagate so
bad data cannot silently penalize a model. Execution agreement can still occur by
chance. A second population helps catch answers that hard-code the first result.

## Licensing

Code is MIT. Spider 1.0 by Yu et al. ([EMNLP 2018](https://aclanthology.org/D18-1425/))
is distributed separately under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
Preserve attribution and share-alike terms when distributing adapted data.
No model weights or Spider records are included. See [PLAN.md](PLAN.md).
