"""Shared Qwen ChatML prompt. The target's answer is never read."""
import re

DEMO_IDS = ("spider-train-4043", "spider-train-4399")
SYSTEM = ("Write one SQLite SELECT query. Return only SQL without explanations or "
          "Markdown. * marks primary keys and -> indicates foreign keys.")


def turn(role, text):
    return f"<|im_start|>{role}\n{text}<|im_end|>\n"


def user(schema, question):
    return turn("user", f"Schema:\n{schema}\nQuestion: {question}")


def prompt(target, count, demos=(), limit=1024):
    prefix = turn("system", SYSTEM)
    for example in demos:
        prefix += user(example.schema, example.question) + turn("assistant", example.sql)

    def render(schema):
        return prefix + user(schema, target.question) + "<|im_start|>assistant\n"

    full = render(target.schema)
    if count(full) <= limit:
        return full, False

    def words(text):
        return {w.rstrip("s") for w in re.findall("[a-z0-9]+", text.lower()) if len(w) > 2}

    terms = words(target.question)
    lines = target.schema.splitlines()
    ranked = sorted(lines, key=lambda line: (
        line.startswith("FK "), -len(words(line.split("(")[0]) & terms),
        -len(words(line) & terms)))
    kept = []
    for line in ranked:
        if count(render("\n".join(kept + [line]))) <= limit:
            kept.append(line)
    if not kept:
        raise ValueError("No schema line fits prompt budget")
    return render("\n".join(kept)), True
