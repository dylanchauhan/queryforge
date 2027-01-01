"""Local preflight and explicit transfer list. No test or dev sources."""
import argparse
import hashlib
import json
import math
from pathlib import Path

from .grpo import candidates, paths
from .validate import CLEAN, RAW, read


def runtime(job, price, budget, spent):
    if not (0 < price <= 20 and 0 <= spent < 20 and 0 < budget <= 20 - spent):
        raise ValueError("Require positive rate and budget within the remaining $20")
    if job == "combined" and budget > 5:
        raise ValueError("Combined SFT has a $5 job limit")
    if job == "grpo" and budget > 1:
        raise ValueError("Full GRPO has a $1 job limit")
    seconds = min(1800 if job in ("timing", "pilot") else 14400,
                  math.floor(3600 * budget / price) - 180)
    if seconds < 180:
        raise ValueError("Insufficient setup and stop margin")
    return seconds


def inputs(job, directory):
    files = [Path("cloud/requirements.txt"), Path("configs/sft.json"), Path("configs/grpo.json")]
    files += sorted(Path("src/queryforge").glob("*.py"))
    manifest = json.loads((CLEAN / "manifest.json").read_text())

    if manifest != json.loads(Path("configs/clean.json").read_text()):
        raise ValueError("Stale clean split. Rebuild with make validate.")

    def checked(name):
        path = CLEAN / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest[name]:
            raise ValueError(f"Modified data: {path}")
        return path

    if job in ("pilot", "grpo"):
        checked("grpo.jsonl")
        rl = json.loads(Path("configs/grpo.json").read_text())
        pool = candidates(rl["pilot_candidates" if job == "pilot" else "full_candidates"], rl["seed"])
        from dataclasses import asdict
        path = directory / "pool.jsonl"
        path.write_text("".join(json.dumps(asdict(e))+"\n" for e in pool))
        files += [p for e in pool for p in paths(e)]
    if job != "pilot":
        files.append(checked("sft.jsonl"))
    if job in ("combined", "grpo"):
        files.extend([Path("configs/clean.json"), Path("configs/splits.json")])
        val = checked("validation.jsonl")
        files.append(val)
        files += [RAW / e.databases[0] for e in read(val)]
    for path in files:
        if not path.is_file() or path.is_absolute() or path.resolve() != Path.cwd() / path:
            raise ValueError(f"Unsafe or missing input: {path}")
    return sorted(set(files))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("job", choices=("timing", "sft", "combined", "pilot", "grpo"))
    p.add_argument("directory", type=Path)
    p.add_argument("rate", type=float)
    p.add_argument("budget", type=float)
    p.add_argument("spent", type=float)
    a = p.parse_args()
    seconds = runtime(a.job, a.rate, a.budget, a.spent)
    files = inputs(a.job, a.directory)
    (a.directory / "upload.txt").write_text("".join(str(f)+"\n" for f in files))
    if a.job in ("pilot", "grpo"):
        import contextlib
        import os
        import sys
        from .pilot import check_run
        with contextlib.redirect_stdout(sys.stderr):
            info = check_run(Path(os.environ["SFT_RUN"]), read(a.directory / "pool.jsonl"))
        print(json.dumps(info), file=sys.stderr)
        (a.directory / "preflight.json").write_text(json.dumps(info, indent=2))
    print(seconds)


if __name__ == "__main__":
    main()
