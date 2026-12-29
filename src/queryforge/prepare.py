import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .data import save, spider
from .synthetic import generate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", choices=["spider", "synthetic"])
    parser.add_argument("--root", type=Path, default=Path("data/spider"))
    parser.add_argument("--config", type=Path, default=Path("configs/splits.json"))
    parser.add_argument("--output", type=Path, default=Path("data/prepared"))
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    dest = args.output / args.source
    if args.source == "spider":
        splits = spider(args.root, config)
        save(dest, splits)
    else:
        args.output.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.output) as temp:
            stage = Path(temp) / "synthetic"
            stage.mkdir()
            splits = generate(stage, config)
            save(stage, splits)
            if dest.exists():
                for path in stage.iterdir():
                    if path.read_bytes() != (dest / path.name).read_bytes():
                        raise ValueError(f"Frozen data changed: {path.name}")
            else:
                stage.rename(dest)
    print(dest, {key: len(rows) for key, rows in splits.items()})


if __name__ == "__main__":
    main()
