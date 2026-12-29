"""Fifty prompts per domain. Both populations use the same entity labels."""
import random
import sqlite3
from contextlib import closing

from .data import Example

DOMAINS = """
store sale
school exam
team match_record
hotel booking
studio film
author book
artist song
city building
farm harvest
factory shipment
museum exhibit
park event
clinic visit
driver trip
course assignment
station departure
brand product
chef recipe
publisher magazine
club member
""".strip().splitlines()


def populate(path, parent, child, labels, rng):
    with closing(sqlite3.connect(path)) as db, db:
        db.execute(f"CREATE TABLE {parent}(id INTEGER PRIMARY KEY, name TEXT UNIQUE)")
        db.execute(f"CREATE TABLE {child}(id INTEGER PRIMARY KEY, "
                   f"{parent}_id INTEGER REFERENCES {parent}(id), score INTEGER)")
        db.executemany(f"INSERT INTO {parent} VALUES (?,?)", enumerate(labels, 1))
        rows = [(i, rng.randint(1, 100)) for i in range(1, 11)
                for _ in range(rng.randint(3, 12))]
        db.executemany(f"INSERT INTO {child} VALUES (NULL,?,?)", rows)


def prompts(p, c, labels):
    join = f"FROM {p} p JOIN {c} c ON p.id = c.{p}_id"
    for i, label in enumerate(labels):
        where = f"{join} WHERE p.name = '{label}'"
        threshold = 15 + 7 * i
        yield (f"List the {c} IDs for {p} {label} in ascending order.",
               f"SELECT c.id {where} ORDER BY c.id")
        yield (f"What is the highest {c} score for {p} {label}?",
               f"SELECT MAX(c.score) {where}")
        yield (f"Which {p} names have an average {c} score above {threshold}?",
               f"SELECT p.name {join} GROUP BY p.id HAVING AVG(c.score) > {threshold}")
        yield (f"Count {c} records scoring at least {threshold} for each {p}. "
               "Return name and count, omitting zero counts.",
               f"SELECT p.name, COUNT(*) {join} WHERE c.score >= {threshold} GROUP BY p.id")
        yield (f"Which {c} IDs score above the average for {p} {label} across "
               f"that {p}'s {c} records? Include IDs from all {p} records.",
               f"SELECT id FROM {c} WHERE score > (SELECT AVG(c.score) {where})")


def generate(root, config):
    train = list(range(config["synthetic_train"]))
    test = config["synthetic_test"]
    if len(set(train + test)) != len(train + test):
        raise ValueError("Synthetic database overlap")
    splits = {"grpo": [], "test": []}
    for i in train + test:
        p, c = DOMAINS[i].split()
        db_id = f"synthetic-{i:02}"
        labels = [f"{p.title()}{j}" for j in range(1, 11)]
        paths = tuple(f"{db_id}-{copy}.sqlite" for copy in (1, 2))
        for path in paths:
            populate(root / path, p, c, labels, random.Random(f"{config['seed']}:{path}"))
        schema = (f"{p}(id:number*, name:text)\n{c}(id:number*, {p}_id:number, "
                  f"score:number)\nFK {c}.{p}_id->{p}.id")
        target = splits["test" if i in test else "grpo"]
        for j, (question, sql) in enumerate(prompts(p, c, labels)):
            target.append(Example(f"{db_id}-{j:02}", "synthetic", db_id, paths,
                                  schema, question, sql))
    return splits
