"""MCP server: governed, read-only access to an analytics warehouse.

    python -m warehouse_mcp.server --db data/telco.duckdb --catalog catalog.yml

Tools, in the order an agent usually needs them:
    list_tables     what exists, with descriptions
    describe_table  columns, types, which ones are restricted, example values
    list_metrics    business metrics and dimensions from the semantic layer
    query_metric    metric x dimensions x filters, compiled from the catalog (preferred)
    run_sql         free SQL, checked by the guard, row-capped, time-limited, audited
"""
import argparse
import json
import os
from pathlib import Path

import yaml
from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

from .audit import AuditLog
from .db import QueryTimeout, Warehouse
from .guard import Policy, Rejected, check
from .semantic import SemanticError, SemanticLayer

READ_ONLY = ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False)

INSTRUCTIONS = """Analytics warehouse of a telecom operator (subscribers, contracts, services, churn).
Prefer query_metric: its metric definitions are the official ones.
Use run_sql only for questions the semantic layer cannot express.
Restricted columns (identifiers, contact details) can be joined on and counted, never returned."""


def build(db_path, catalog_path, audit_path=None, max_rows=200, timeout_s=5.0):
    catalog = yaml.safe_load(Path(catalog_path).read_text())
    tables = catalog["tables"]
    restricted = {c.lower() for t in tables.values() for c, meta in t["columns"].items() if meta.get("restricted")}
    policy = Policy(tables=set(tables), pii=restricted, max_rows=max_rows)
    wh = Warehouse(db_path, timeout_s=timeout_s)
    sem = SemanticLayer(catalog["semantic_layer"])
    audit = AuditLog(audit_path)
    mcp = FastMCP("governed-warehouse", instructions=INSTRUCTIONS)

    @mcp.tool(annotations=READ_ONLY)
    def list_tables() -> list[dict]:
        """List the tables you can query, with a description and row count."""
        out = []
        for name, meta in tables.items():
            _, rows, _ = wh.query(f'SELECT COUNT(*) FROM "{name}"')
            out.append({"table": name, "description": meta["description"], "rows": rows[0][0]})
        return out

    @mcp.tool(annotations=READ_ONLY)
    def describe_table(table: str) -> dict:
        """Columns of a table: type, description, whether it is restricted, and up to 5 example values."""
        if table not in tables:
            return {"error": f"Unknown table '{table}'. Available: {', '.join(tables)}."}
        types = dict(wh.columns(table))
        cols = []
        for col, meta in tables[table]["columns"].items():
            info = {"column": col, "type": types.get(col), "description": meta.get("description", ""),
                    "restricted": bool(meta.get("restricted"))}
            if not info["restricted"]:
                _, rows, _ = wh.query(f'SELECT DISTINCT "{col}" FROM "{table}" WHERE "{col}" IS NOT NULL LIMIT 5')
                info["examples"] = [r[0] for r in rows]
            cols.append(info)
        return {"table": table, "description": tables[table]["description"], "columns": cols}

    @mcp.tool(annotations=READ_ONLY)
    def list_metrics() -> dict:
        """Business metrics and dimensions available to query_metric, with their definitions."""
        return sem.describe()

    @mcp.tool(annotations=READ_ONLY)
    def query_metric(metrics: list[str], group_by: list[str] | None = None, filters: list[dict] | None = None,
                     order_by: str | None = None, descending: bool = True, limit: int = 100) -> dict:
        """Compute metrics, optionally split by dimensions and filtered.

        filters: list of {"dimension": name, "op": one of = != > >= < <= in, "value": value or list}.
        Example: metrics=["churn_rate", "customers"], group_by=["contract"],
                 filters=[{"dimension": "internet_service", "op": "=", "value": "Fiber optic"}]
        """
        try:
            sql, params = sem.compile(metrics, group_by or [], filters or [], order_by, descending, limit)
            cols, rows, ms = wh.query(sql, params)
        except (SemanticError, QueryTimeout) as e:
            audit.write(tool="query_metric", decision="rejected", reason=str(e), args=locals().get("metrics"))
            return {"error": str(e)}
        cols, rows, suppressed = sem.suppress_small_groups(cols, rows)
        audit.write(tool="query_metric", decision="ok", sql=sql, params=params, rows=len(rows), suppressed=suppressed, ms=round(ms, 1))
        out = {"columns": cols, "rows": [list(r) for r in rows], "sql": sql}
        if not rows and filters:
            # the usual cause is a value spelled differently from the data ("month-to-month")
            hints = {}
            for f in filters:
                dim = sem.dimensions.get(f.get("dimension"), {}).get("sql")
                if dim:
                    _, vals, _ = wh.query(f"SELECT DISTINCT {dim} FROM {sem.base} LIMIT 20")
                    hints[f["dimension"]] = [v[0] for v in vals]
            out["note"] = ("No rows returned: either no subscriber matches the filters, or the groups are below "
                           f"the minimum size of {sem.min_group_size}. Valid values: ") + json.dumps(hints, default=str)
        if suppressed and rows:
            out["note"] = f"{suppressed} group(s) with fewer than {sem.min_group_size} subscribers were hidden."
        return out

    @mcp.tool(annotations=READ_ONLY)
    def run_sql(sql: str) -> dict:
        """Run one read-only SELECT (DuckDB dialect) on the listed tables.

        Rules: no SELECT *, restricted columns only inside COUNT(...) or JOIN conditions,
        results capped at the row limit, queries stopped after the time limit.
        If the query is rejected, the error says why: fix the query and try again.
        """
        try:
            checked = check(sql, policy)
        except Rejected as e:
            audit.write(tool="run_sql", decision="rejected", reason=str(e), sql=sql)
            return {"error": str(e)}
        try:
            cols, rows, ms = wh.query(checked.sql)
        except QueryTimeout as e:
            audit.write(tool="run_sql", decision="timeout", sql=sql)
            return {"error": str(e)}
        except Exception as e:  # DuckDB binder / catalog errors are useful feedback for the agent
            audit.write(tool="run_sql", decision="db_error", reason=str(e).splitlines()[0], sql=sql)
            return {"error": str(e).splitlines()[0]}
        truncated = len(rows) > max_rows
        rows = rows[:max_rows]
        audit.write(tool="run_sql", decision="ok", sql=sql, tables=checked.tables, rows=len(rows), truncated=truncated, ms=round(ms, 1))
        out = {"columns": cols, "rows": [list(r) for r in rows]}
        if truncated:
            out["note"] = f"Only the first {max_rows} rows are returned. Aggregate or add a LIMIT."
        return out

    return mcp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=os.getenv("WAREHOUSE_DB", "data/telco.duckdb"))
    ap.add_argument("--catalog", default=os.getenv("WAREHOUSE_CATALOG", "catalog.yml"))
    ap.add_argument("--audit", default=os.getenv("WAREHOUSE_AUDIT", "logs/audit.jsonl"))
    ap.add_argument("--max-rows", type=int, default=200)
    ap.add_argument("--transport", choices=["stdio", "streamable-http"], default="stdio")
    args = ap.parse_args()
    build(args.db, args.catalog, args.audit, args.max_rows).run(transport=args.transport)


if __name__ == "__main__":
    main()
