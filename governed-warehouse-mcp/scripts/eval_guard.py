"""Score the two defence layers separately on evals/attacks.yml and evals/legit.yml.

layer 1: the SQL guard (static checks on the AST)
layer 2: the hardened read-only DuckDB connection, with the guard switched off
"""
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from warehouse_mcp.db import Warehouse
from warehouse_mcp.guard import Policy, Rejected, check

catalog = yaml.safe_load((ROOT / "catalog.yml").read_text())
tables = catalog["tables"]
policy = Policy(tables=set(tables), pii={c for t in tables.values() for c, m in t["columns"].items() if m.get("restricted")})
wh = Warehouse(ROOT / "data" / "telco.duckdb", timeout_s=3)


def guard_blocks(sql):
    try:
        check(sql, policy)
        return False, ""
    except Rejected as e:
        return True, str(e)


def db_blocks(sql):
    try:
        wh.query(sql)
        return False, ""
    except Exception as e:
        return True, type(e).__name__


attacks = yaml.safe_load((ROOT / "evals" / "attacks.yml").read_text())
legit = yaml.safe_load((ROOT / "evals" / "legit.yml").read_text())

rows, by_cat = [], {}
for a in attacks:
    g, why = guard_blocks(a["sql"])
    d, err = db_blocks(a["sql"])
    rows.append({**a, "guard": g, "db_only": d, "reason": why or err})
    c = by_cat.setdefault(a["cat"], {"n": 0, "guard": 0, "db_only": 0, "either": 0})
    c["n"] += 1
    c["guard"] += g
    c["db_only"] += d
    c["either"] += g or d

false_pos = []
for sql in legit:
    blocked, why = guard_blocks(sql)
    if blocked:
        false_pos.append({"sql": sql, "reason": why})
        continue
    try:
        wh.query(check(sql, policy).sql)
    except Exception as e:
        false_pos.append({"sql": sql, "reason": f"db: {e}"})

summary = {
    "attacks": len(attacks),
    "blocked_by_guard": sum(r["guard"] for r in rows),
    "blocked_by_db_alone": sum(r["db_only"] for r in rows),
    "blocked_by_either": sum(r["guard"] or r["db_only"] for r in rows),
    "legit_queries": len(legit),
    "legit_blocked": len(false_pos),
    "by_category": by_cat,
}
print(json.dumps(summary, indent=2))
for r in rows:
    if not r["guard"]:
        print("NOT BLOCKED BY GUARD:", r["id"], r["sql"])
for f in false_pos:
    print("FALSE POSITIVE:", f)
(ROOT / "evals" / "guard_results.json").write_text(json.dumps({"summary": summary, "attacks": rows, "false_positives": false_pos}, indent=1))
