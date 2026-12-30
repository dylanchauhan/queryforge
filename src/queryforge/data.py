"""Shared JSONL contract and Spider 1.0 adapter."""
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class Example:
    id: str
    source: str
    db_id: str
    databases: tuple[str, ...]  # relative to the source root
    schema: str
    question: str
    sql: str


def schema(table):
    names = table["table_names_original"]
    cols = table["column_names_original"]
    primary = set(table["primary_keys"])
    lines = []
    for i, name in enumerate(names):
        fields = [
            f"{col}:{table['column_types'][j]}" + ("*" if j in primary else "")
            for j, (owner, col) in enumerate(cols) if owner == i
        ]
        lines.append(f"{name}({', '.join(fields)})")

    def qualified(index):
        owner, col = cols[index]
        return f"{names[owner]}.{col}"

    links = [f"{qualified(a)}->{qualified(b)}" for a, b in table["foreign_keys"]]
    if links:
        lines.append("FK " + ", ".join(links))
    return "\n".join(lines)


def spider(root, config, *, full_pool=False):
    def read(name):
        return json.loads((root / name).read_text(encoding="utf8"))

    train, dev = read("train_spider.json"), read("dev.json")
    if {r["db_id"] for r in train} & {r["db_id"] for r in dev}:
        raise ValueError("Spider train/dev database overlap")
    schemas = {t["db_id"]: schema(t) for t in read("tables.json")}

    def example(row, identity):
        db = row["db_id"]
        path = Path("database", db, db + ".sqlite")
        if not (root / path).is_file():
            raise FileNotFoundError(root / path)
        return Example(identity, "spider", db, (path.as_posix(),), schemas[db],
                       row["question"].strip(), row["query"].strip())

    indices = config["dev_indices"]
    if len(dev) != config["dev_size"] or len(set(indices)) != len(indices) or any(
        not 0 <= i < len(dev) for i in indices
    ):
        raise ValueError("Expected canonical Spider 1.0 dev order and size")
    result = {"test": [example(dev[i], f"spider-dev-{i}") for i in indices]}
    # Keep repeated prompts and SQL paraphrases out of the other training stage.
    seen_questions, seen_sql = set(), set()
    pool = []
    for i in sorted(range(len(train)), key=lambda i: hashlib.sha256(
        f"{config['seed']}:{i}".encode()).digest()):
        row = train[i]
        q = row["db_id"], " ".join(row["question"].casefold().split())
        sql = row["db_id"], row["query"].strip().rstrip(";").strip()
        if q in seen_questions or sql in seen_sql:
            continue
        seen_questions.add(q)
        seen_sql.add(sql)
        pool.append(example(row, f"spider-train-{i}"))
    n, m = config["sft"], config["grpo"]
    if len(pool) < n + m:
        raise ValueError("Insufficient unique Spider training examples")
    if full_pool:
        result["pool"] = pool
    result.update(sft=pool[:n], grpo=pool[n:n + m])
    return result


def save(directory, splits, *, expected=None):
    files = {}
    for name, examples in splits.items():
        files[name + ".jsonl"] = "".join(
            json.dumps(asdict(e), sort_keys=True, ensure_ascii=False) + "\n"
            for e in examples
        ).encode()
    manifest = {k: hashlib.sha256(v).hexdigest() for k, v in files.items()}
    if expected is not None and manifest != expected:
        raise ValueError("Unexpected split hashes. Check source data and reference failures.")
    files["manifest.json"] = (json.dumps(manifest, indent=2) + "\n").encode()
    directory.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        path = directory / name
        if path.exists() and path.read_bytes() != content:
            raise ValueError(f"Frozen split changed: {path}")
    for name, content in files.items():
        (directory / name).write_bytes(content)
