"""Spider 1.0 hardness from the supplied gold SQL structure, never predictions.

Matches Evaluator.eval_hardness in https://github.com/taoyds/spider/blob/master/evaluation.py
including its first-field aggregation heuristic for condition units.
"""


def difficulty(sql):
    select = sql["select"][1]
    where, group, order = sql["where"], sql["groupBy"], sql["orderBy"]
    clauses = [sql["from"]["conds"], where, sql["having"]]
    predicates = [unit for clause in clauses for unit in clause[::2]]
    complexity = (
        sum(map(bool, (where, group, order))) + (sql["limit"] is not None)
        + max(0, len(sql["from"]["table_units"]) - 1)
        + sum(clause[1::2].count("or") for clause in clauses)
        + sum(unit[1] == 9 for unit in predicates)  # LIKE
    )
    nested = sum(isinstance(v, dict) for unit in predicates for v in unit[3:5])
    nested += sum(sql[key] is not None for key in ("except", "union", "intersect"))
    units = select + where[::2] + group + sql["having"]
    if order:
        units.extend(col for term in order[1] for col in term[1:3] if col)
    extras = sum(len(part) > 1 for part in (select, where, group))
    extras += sum(unit[0] != 0 for unit in units) > 1

    if not nested:
        if complexity <= 1 and not extras:
            return "easy"
        if (complexity <= 1 and extras <= 2) or (complexity <= 2 and extras <= 1):
            return "medium"
        if (complexity <= 2 and extras > 2) or (complexity == 3 and extras <= 2):
            return "hard"
    if nested == 1 and complexity <= 1 and not extras:
        return "hard"
    return "extra"
