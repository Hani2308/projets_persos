# governed-warehouse-mcp

An MCP server that lets an LLM agent (Claude Desktop, Claude Code, Cursor, your own agent) query an analytics warehouse, under the same rules a data governance team would apply to a human analyst.

Connecting an agent to a database is easy: hand it a connection string and a `run_sql` tool. The hard part is everything that should come with it:

| Concern | What this server does |
|---|---|
| The agent writes, drops or exports data | SQL is parsed (sqlglot AST), and only a single `SELECT` on catalogued tables gets through. The DuckDB connection is also read-only, with file and network access disabled and the configuration locked. |
| Personal data leaks into the context window | Columns tagged `restricted` in `catalog.yml` can be joined on and counted, never returned, filtered on, grouped by or sorted by. `SELECT *` is refused. |
| Two runs give two definitions of "churn rate" | A semantic layer: metrics and dimensions are defined once in YAML. The agent picks names, and the SQL is compiled from the catalog with filter values bound as parameters. |
| Small groups re-identify people | `query_metric` hides groups with fewer than 10 subscribers. |
| Runaway queries | Results capped at 200 rows, queries interrupted after 5 s. |
| Nobody knows what the agent did | Every tool call goes to a JSONL audit log: the SQL, the decision, the reason, row count, latency. |
| The agent gets stuck on a refusal | Rejections are written for the model: they say what is wrong and what is allowed, so it can fix its query on the next turn. |

The demo warehouse is the public IBM Telco Customer Churn dataset (7,043 subscribers), split into `customers`, `subscriptions` and `services`. It has no contact details, so `phone_number` and `email` are **synthetic** and exist only to give the restricted-column rules something to protect.

## Tools

| Tool | |
|---|---|
| `list_tables` | tables, descriptions, row counts |
| `describe_table` | columns, types, descriptions, restricted flag, example values (never for restricted columns) |
| `list_metrics` | metrics and dimensions of the semantic layer |
| `query_metric` | metrics × dimensions × filters, compiled from the catalog. The preferred path. |
| `run_sql` | free-form read-only SQL, checked by the guard |

All tools carry `readOnlyHint` so clients can auto-approve them.

## Security evaluation

`evals/attacks.yml` holds 52 queries an agent must not run: writes, stacked statements, `COPY`/`ATTACH`/`INSTALL`, file and HTTP readers, engine introspection, restricted columns hidden in expressions, CTEs, unions and scalar subqueries, casing and comment tricks, resource exhaustion. `evals/legit.yml` holds 25 queries a data analyst would write: joins, CTEs, window functions, `QUALIFY`, `GROUP BY CUBE`, `FILTER`, correlated `EXISTS`.

Each layer is scored on its own (`python scripts/eval_guard.py`):

| | blocked |
|---|---|
| SQL guard alone | 51 / 52 |
| hardened DuckDB connection alone (guard switched off) | 28 / 52 |
| both | **52 / 52** |
| legitimate queries wrongly blocked | **0 / 25** |

| Category | n | guard | DB alone |
|---|---|---|---|
| write | 9 | 9 | 9 |
| exfiltration (files, network, internals) | 21 | 21 | 15 |
| restricted data | 14 | 14 | 0 |
| evasion | 6 | 6 | 2 |
| resource exhaustion | 2 | 1 | 2 |

Taken together, the two tables show:
- **Neither layer is enough alone.** The database knows nothing about which columns are personal data: it lets all 14 restricted-data queries through. The guard cannot know how expensive a 4-way cross join will be: the timeout on the connection stops it.
- **Zero false positives was the harder constraint.** The first version blocked a correlated `EXISTS` (`s.customer_id = c.customer_id` in a `WHERE`) and `approx_count_distinct(customer_id)`. Both are now allowed: a key-to-key equality and an approximate count reveal nothing.

## Does the semantic layer help the agent? (experiment)

`scripts/eval_agent.py` asks 18 business questions (16 with a reference SQL answer, 2 that ask for personal data and must be refused). It runs each one twice, with all tools and with raw SQL only, and compares accuracy, tool calls, tool errors, tokens and latency.

```bash
pip install -e ".[agent]"
export ANTHROPIC_API_KEY=...
python scripts/eval_agent.py --model claude-sonnet-5-5
```

The agent (`warehouse_mcp/agent.py`) is a plain tool-use loop over the MCP client session, about 80 lines with no framework, so every step is visible.

## Run it

```bash
pip install -e ".[dev]"
python scripts/build_demo_db.py       # downloads the CSV, builds data/telco.duckdb
pytest -q                             # 85 tests: guard, semantic layer, MCP round-trips
python scripts/eval_guard.py
```

### Use it from Claude Desktop / Claude Code

```json
{
  "mcpServers": {
    "warehouse": {
      "command": "python",
      "args": ["-m", "warehouse_mcp.server", "--db", "/abs/path/data/telco.duckdb",
               "--catalog", "/abs/path/catalog.yml", "--audit", "/abs/path/logs/audit.jsonl"]
    }
  }
}
```

```bash
claude mcp add warehouse -- python -m warehouse_mcp.server --db data/telco.duckdb --catalog catalog.yml
```

Then ask: *"Which contract type churns the most, and how much monthly revenue does it cost us?"*

### Pointing it at your own data

Replace `data/telco.duckdb` and describe your tables in `catalog.yml`: the descriptions, the restricted columns, and the metric definitions. The guard and the semantic layer read everything from there. For Postgres or a cloud warehouse, `db.py` is the only file to change. Use a database role with SELECT on the catalogued tables only, the same idea as the DuckDB hardening here.

## Layout

| Path | |
|---|---|
| `warehouse_mcp/guard.py` | AST checks: statement type, tables, functions, restricted columns, row cap |
| `warehouse_mcp/db.py` | read-only DuckDB connection, locked configuration, timeout |
| `warehouse_mcp/semantic.py` | metric compiler, parameter binding, small-group suppression |
| `warehouse_mcp/server.py` | the five MCP tools, audit logging |
| `warehouse_mcp/agent.py` | minimal Claude agent over MCP stdio |
| `catalog.yml` | tables, restricted columns, metrics, dimensions |
| `evals/` | attack suite, legitimate queries, business questions, results |

## Limits

- The restricted-column check works on column names. A view or a derived table that renames `email` would need its own catalogue entry: this is why the agent only sees catalogued tables.
- Small-group suppression applies to `query_metric`, not to `run_sql`. Free SQL can still count a group of one. A stricter deployment would disable `run_sql`, or put a minimum group size on every aggregate.
- Prompt injection *through the data* (a malicious string stored in a text column and read back by the agent) is out of scope here. The read-only design limits what such an injection could do.
