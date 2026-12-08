"""Static checks on SQL written by an LLM, before it reaches the database.

The guard works on the parsed AST (sqlglot), not on regexes, so comments, casing,
quoting and nesting do not change the verdict. Rejections come back as plain
sentences: the agent reads them and usually fixes its query on the next turn.

The database connection is hardened too (see db.py). The guard is the layer that
knows about the business rules: which tables exist for the agent, and which
columns are personal data.
"""
from dataclasses import dataclass, field
import logging

import sqlglot
from sqlglot import exp

logging.getLogger("sqlglot").setLevel(logging.ERROR)

ALLOWED_ROOTS = (exp.Select, exp.Union, exp.Intersect, exp.Except)

# anything that reads files, talks to the network, or exposes the engine's internals
DENIED_FUNCTION_PREFIXES = ("read_", "duckdb_", "pragma_", "sniff_", "parquet_", "iceberg_", "delta_", "sqlite_", "postgres_", "mysql_")
DENIED_FUNCTIONS = {
    "glob", "getenv", "current_setting", "query", "query_table", "columns", "load_extension",
    "system", "shell", "pg_read_file", "pg_sleep", "sleep", "range", "generate_series", "repeat",
}
DENIED_NODES = (exp.ReadCSV, exp.Columns)


COUNTING = (exp.Count, exp.ApproxDistinct)


class Rejected(Exception):
    pass


@dataclass
class Policy:
    tables: set
    pii: set = field(default_factory=set)        # column names, lower case
    max_rows: int = 500


@dataclass
class Checked:
    sql: str          # what actually runs (row cap applied)
    tables: list
    original: str


def check(sql, policy):
    try:
        statements = [s for s in sqlglot.parse(sql, read="duckdb") if s is not None]
    except sqlglot.errors.ParseError as e:
        raise Rejected(f"Could not parse the SQL: {str(e).splitlines()[0]}")
    if len(statements) != 1:
        raise Rejected(f"Send exactly one statement, got {len(statements)}.")
    tree = statements[0]
    if not isinstance(tree, ALLOWED_ROOTS):
        raise Rejected(f"Only read queries (SELECT) are allowed, got {tree.key.upper()}.")

    for node in tree.walk():
        if isinstance(node, (exp.Insert, exp.Update, exp.Delete, exp.Drop, exp.Create, exp.Alter, exp.Command, exp.Merge)):
            raise Rejected(f"{node.key.upper()} is not allowed inside a query.")
        if isinstance(node, DENIED_NODES):
            raise Rejected(f"{node.key.upper()} is not allowed.")
        if isinstance(node, exp.Func):
            name = _func_name(node)
            if name in DENIED_FUNCTIONS or name.startswith(DENIED_FUNCTION_PREFIXES):
                raise Rejected(f"Function {name}() is not allowed.")

    cte_names = {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}
    used = []
    for t in tree.find_all(exp.Table):
        if not isinstance(t.this, exp.Identifier):
            raise Rejected("Table functions are not allowed in FROM; query one of the listed tables.")
        name = t.name.lower()
        if name in cte_names:
            continue
        if t.args.get("db") or t.args.get("catalog"):
            raise Rejected(f"Use unqualified table names, got {t.sql()}.")
        if name not in policy.tables:
            raise Rejected(f"Unknown table '{name}'. Available: {', '.join(sorted(policy.tables))}.")
        used.append(name)

    if policy.pii:
        _check_pii(tree, policy)

    capped = f"SELECT * FROM ({tree.sql(dialect='duckdb')}) AS _q LIMIT {policy.max_rows + 1}"
    return Checked(sql=capped, tables=sorted(set(used)), original=sql)


def _func_name(node):
    if isinstance(node, exp.Anonymous):
        return str(node.this).lower()
    return (node.sql_name() or node.key).lower()


def _check_pii(tree, policy):
    for star in tree.find_all(exp.Star):
        if isinstance(star.parent, exp.Count):
            continue
        raise Rejected("SELECT * is not allowed because some tables hold personal data. "
                       "List the columns you need (describe_table shows them).")
    for col in tree.find_all(exp.Column):
        if isinstance(col.this, exp.Star):
            raise Rejected("table.* is not allowed because some tables hold personal data. List the columns you need.")
        if col.name.lower() not in policy.pii:
            continue
        if _allowed_pii_use(col):
            continue
        raise Rejected(f"Column '{col.name}' is restricted. It can only be used in a JOIN condition "
                       "or inside COUNT(...), for example COUNT(DISTINCT customer_id).")


def _allowed_pii_use(node):
    """A restricted column may be counted or used as a join key, nothing else:
    not selected, filtered on, grouped by or sorted by. A key-to-key equality
    (correlated EXISTS, join written in WHERE) counts as a join."""
    if isinstance(node.parent, exp.EQ):
        other = node.parent.expression if node.parent.this is node else node.parent.this
        if isinstance(other, exp.Column) and other.name.lower() == node.name.lower():
            return True
    child, p = node, node.parent
    while p is not None:
        if isinstance(p, COUNTING):
            return True
        if isinstance(p, exp.Join):
            return child is p.args.get("on") or child in (p.args.get("using") or [])
        if isinstance(p, (exp.Select, exp.Subquery)):
            return False
        child, p = p, p.parent
    return False
