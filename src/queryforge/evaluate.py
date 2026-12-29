import argparse
import hashlib
import json
import random
import re
import statistics
import subprocess
import time
from pathlib import Path

from .grader import classify, grade
from .prompt import DEMO_IDS, prompt
from .validate import CLEAN, PREP, RAW, read


class Worker:
    def __init__(self, model):
        self.proc = subprocess.Popen(["runs/qf-infer", model], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE)
        if self.proc.stdout.readline().strip() != b"ready":
            raise RuntimeError("Model load failed")

    def request(self, text, limit=0):
        data = text.encode()
        self.proc.stdin.write(f"{len(data)} {limit}\n".encode() + data)
        self.proc.stdin.flush()
        n, generated, size = map(int, self.proc.stdout.readline().split())
        output = self.proc.stdout.read(size)
        if len(output) != size or (limit and n > 1024):
            raise RuntimeError("Incomplete generation or prompt overflow")
        return n, generated, output.decode(errors="replace")

    def close(self):
        self.proc.stdin.close()
        if self.proc.wait():
            raise RuntimeError("Inference process failed")


def metrics(rows):
    rng = random.Random(42)
    n = len(rows)
    correct = [r["status"] == "correct" for r in rows]
    boot = sorted(sum(rng.choices(correct, k=n)) / n for _ in range(2000))
    seconds = sorted(r["seconds"] for r in rows)
    return dict(n=n, correct=sum(correct), accuracy=sum(correct)/n,
                ci95=[boot[49], boot[1949]],
                valid=sum(r["status"] in ("correct", "wrong") for r in rows)/n,
                timeout=sum(r["status"] == "timeout" for r in rows)/n,
                mean_s=statistics.mean(seconds), median_s=statistics.median(seconds),
                p95_s=seconds[(95*n-1)//100], truncated=sum(r["truncated"] for r in rows))


def report(rows):
    tags = sorted({t for r in rows for t in r["tags"]})
    return {"overall": metrics(rows), **{
        tag: metrics([r for r in rows if tag in r["tags"]]) for tag in tags}}


def extract(raw):
    fenced = re.fullmatch(r"```(?:sql|sqlite)?\s*(.*?)\s*```", raw.strip(), re.I | re.S)
    return (fenced[1] if fenced else raw).strip()


def run(worker, rows, demos, root, path, model_hash, limit=256, variant=None):
    records = []
    with path.open("x") as stream:
        for e in rows:
            text, truncated = prompt(e, lambda s: worker.request(s)[0], demos)
            start = time.perf_counter()
            n, generated, raw = worker.request(text, limit)
            elapsed = time.perf_counter() - start
            sql = extract(raw)
            result = grade(sql, e.sql, [root / p for p in e.databases])
            item = dict(id=e.id, db_id=e.db_id, model_sha256=model_hash, variant=variant,
                        demo_ids=[d.id for d in demos], prompt=text,
                        raw=raw, sql=sql, tags=classify(e.sql), status=result.status,
                        seconds=elapsed, tokens_in=n, tokens_out=generated, truncated=truncated)
            records.append(item)
            print(json.dumps(item), file=stream, flush=True)
            print(e.id, n, generated, result.status, round(elapsed, 3), flush=True)
    summary = report(records)
    path.with_suffix(".metrics.json").write_text(json.dumps(summary, indent=2))
    print(path, summary["overall"], flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--final", action="store_true", help="Evaluate frozen tests only")
    p.add_argument("--mode", choices=["zero", "few", "both"], default="both")
    args = p.parse_args()
    if args.final and args.smoke:
        p.error("Use validation for smoke tests")
    args.out.mkdir(parents=True, exist_ok=True)
    synth = Path("data/prepared/synthetic")
    tasks = [("validation", CLEAN / "validation.jsonl", RAW)]
    if args.final:
        tasks = [("spider", PREP / "test.jsonl", RAW), ("synthetic", synth / "test.jsonl", synth)]
    train = {e.id: e for e in read(CLEAN / "sft.jsonl")}
    modes = {"zero": [], "few": [train[i] for i in DEMO_IDS]}
    digest = hashlib.sha256()
    with args.model.open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            digest.update(chunk)
    worker = Worker(args.model)
    try:
        for name, path, root in tasks:
            rows = read(path)
            if args.smoke:
                rows = list({e.db_id: e for e in rows}.values())
            for mode, demos in modes.items():
                if args.mode in (mode, "both"):
                    run(worker, rows, demos, root, args.out / f"{name}-{mode}.jsonl",
                        digest.hexdigest())
    finally:
        worker.close()


if __name__ == "__main__":
    main()
