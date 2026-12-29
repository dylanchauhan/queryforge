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
    # Keep useful join edges with their endpoints instead of dropping a long FK line.
    tables, _, links = target.schema.partition("\nFK ")
    edges = [(link, {side.split(".")[0] for side in link.split("->")})
             for link in links.split(", ") if link]
    compact = [re.sub(r":(text|number|time|boolean|others)\b", "", line)
               for line in tables.splitlines()]

    def schema(lines):
        names = {line.split("(")[0] for line in lines}
        fk = [link for link, endpoints in edges if endpoints <= names]
        return "\n".join(lines + (["FK " + ", ".join(fk)] if fk else []))

    def priority(line):
        name = line.split("(")[0]
        return (-len(words(name) & terms), -len(words(line) & terms),
                -sum(name in endpoints for _, endpoints in edges))

    kept = []
    for line in sorted(compact, key=priority):
        if count(render(schema(kept + [line]))) <= limit:
            kept.append(line)
    if not kept:
        raise ValueError("No schema line fits prompt budget")
    return render(schema(kept)), True
