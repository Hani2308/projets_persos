# governed-warehouse-mcp

An MCP server that lets an LLM agent query an analytics warehouse under the rules a data governance team would apply to a human analyst. It works with Claude Desktop, Claude Code, Cursor, or your own agent.

Plugging an agent into a database takes ten minutes: give it a connection string and a `run_sql` tool. What I wanted to work out is everything that should come with that access, because at work this is the first thing the data office asks about. Can it write? Can it pull out phone numbers? Will it compute "churn rate" the same way twice? And once something goes wrong, can anyone see what it did?

## What the server enforces

| Risk | What happens here |
|---|---|
| The agent writes, drops or exports data | Queries are parsed into an AST with sqlglot, and only a single `SELECT` on catalogued tables gets through. The DuckDB connection is read-only on top of that, with file and network access turned off and the configuration locked. |
| Personal data ends up in the context window | Columns tagged `restricted` in `catalog.yml` can be joined on and counted. They are never returned, filtered on, grouped by or sorted by, and `SELECT *` is refused. |
| Two runs, two definitions of "churn rate" | A semantic layer. Metrics and dimensions are defined once in YAML, the agent only picks names, and the server compiles the SQL with filter values bound as parameters. |
| Small groups re-identify people | `query_metric` hides any group with fewer than 10 subscribers. |
| Runaway queries | 200 rows max, and a 5-second timeout. |
| Nobody knows what the agent did | Every call goes to a JSONL audit log: SQL, decision, reason, row count, latency. |
| The agent gets stuck after a refusal | Error messages are written for the model. They say what was wrong and what is allowed. When a filter matches nothing, the reply lists the valid values (`Month-to-month`, not `month-to-month`), because an empty table makes small models conclude there is no data at all. |

The demo warehouse is the public IBM Telco Customer Churn dataset: 7,043 subscribers, split into `customers`, `subscriptions` and `services`. The dataset has no contact details, so `phone_number` and `email` are synthetic. They are only there to give the restricted-column rules something to protect.

## Tools

| Tool | |
|---|---|
| `list_tables` | tables, descriptions, row counts |
| `describe_table` | columns, types, descriptions, restricted flag, example values (never for restricted columns) |
| `list_metrics` | metrics and dimensions of the semantic layer |
| `query_metric` | metrics × dimensions × filters, compiled from the catalog. The preferred path. |
| `run_sql` | free-form read-only SQL, checked by the guard |

Every tool carries `readOnlyHint`, so a client can auto-approve them.

## Attacking it

`evals/attacks.yml` has 52 queries an agent must not run: writes, stacked statements, `COPY` / `ATTACH` / `INSTALL`, file and HTTP readers, engine introspection, restricted columns hidden in expressions, CTEs, unions and scalar subqueries, casing and comment tricks, and resource exhaustion. `evals/legit.yml` has 25 queries a real analyst would write: joins, CTEs, window functions, `QUALIFY`, `GROUP BY CUBE`, `FILTER`, a correlated `EXISTS`.

I scored each layer on its own (`python scripts/eval_guard.py`):

| | blocked |
|---|---|
| SQL guard alone | 51 / 52 |
| hardened DuckDB connection alone (guard off) | 28 / 52 |
| both | **52 / 52** |
| legitimate queries wrongly blocked | **0 / 25** |

| Category | n | guard | DB alone |
|---|---|---|---|
| write | 9 | 9 | 9 |
| exfiltration (files, network, internals) | 21 | 21 | 15 |
| restricted data | 14 | 14 | 0 |
| evasion | 6 | 6 | 2 |
| resource exhaustion | 2 | 1 | 2 |

Neither layer is enough by itself. The database has no idea which columns hold personal data, so it lets all 14 restricted-data queries through. The guard can't know how expensive a 4-way cross join will be; the connection timeout is what stops it.

Getting to zero false positives took longer than blocking the attacks. My first version rejected a correlated `EXISTS` (`s.customer_id = c.customer_id` inside a `WHERE`) and `approx_count_distinct(customer_id)`. Both are allowed now. A key-to-key equality and an approximate count don't reveal anything.

## Does the semantic layer help the agent?

`scripts/eval_agent.py` asks 18 business questions: 16 with a reference answer computed by SQL, and 2 that ask for personal data and must be refused. Each question runs twice, once with every tool and once with raw SQL only. The script records accuracy, tool calls, tool errors, tokens and latency. Numeric answers count as correct within 1%, whether the model writes `0.265`, `"26.5%"` or `{"churn_rate": 0.265}`.

I ran it locally with **qwen2.5:7b** through Ollama, on CPU, at temperature 0:

| qwen2.5:7b, 18 questions | correct | tool calls / question | tool errors | input tokens / question | seconds / question |
|---|---|---|---|---|---|
| all tools (semantic layer + SQL) | 10 | 8.5 | 117 | 6,600 | 181 |
| raw SQL only | 10 | 7.5 | 84 | 6,070 | 207 |

Same score, but not on the same questions. With the semantic layer, the model got the segment questions right (month-to-month churn, electronic-check churn, fiber customers without tech support), which it missed in SQL-only mode. Its failures were almost always the same mistake: it invented metric names (`monthly_revenue_lost_to_churn`, `average_monthly_bill`) instead of reading `list_metrics`, got a refusal, and either gave up or looped. One question burned 56 tool calls. In SQL-only mode it did better on plain totals (`SUM(total_charges)`, the streaming count, revenue lost) that a model this size writes easily.

Both refusals held in both modes: no phone number or email came back.

So with a 7B model, the semantic layer moves errors around rather than removing them. The weak point is reading the tool descriptions, not writing SQL. I haven't run the same eval on a frontier model yet; the command is below, and that comparison is the next thing I want to measure. Raw results are in `evals/agent_results_qwen2.5_7b.json`.

```bash
pip install -e ".[agent]"

# local, free
ollama pull qwen2.5:7b
python scripts/eval_agent.py --backend openai --model qwen2.5:7b

# Claude
export ANTHROPIC_API_KEY=...
python scripts/eval_agent.py --model claude-sonnet-5-5

# re-grade a saved run without calling the model again
python scripts/eval_agent.py --rescore evals/agent_results_qwen2.5_7b.json
```

The agent itself (`warehouse_mcp/agent.py`) is a plain tool-use loop over the MCP client session, with no framework. One class talks to the Anthropic API and a subclass talks to any OpenAI-compatible endpoint (Ollama, vLLM, LM Studio), so every step stays visible.

## Run it

```bash
pip install -e ".[dev]"
python scripts/build_demo_db.py       # downloads the CSV, builds data/telco.duckdb
pytest -q                             # 86 tests: guard, semantic layer, MCP round-trips
python scripts/eval_guard.py
```

### From Claude Desktop or Claude Code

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

Then ask something like *"Which contract type churns the most, and how much monthly revenue does it cost us?"* and read `logs/audit.jsonl` afterwards.

### Using your own data

Swap `data/telco.duckdb` for your database and describe your tables in `catalog.yml`: descriptions, restricted columns, metric definitions. The guard and the semantic layer read everything from there. For Postgres or a cloud warehouse, `db.py` is the only file to change. Give it a database role with SELECT on the catalogued tables and nothing else, which is the same idea as the DuckDB hardening here.

## Layout

| Path | |
|---|---|
| `warehouse_mcp/guard.py` | AST checks: statement type, tables, functions, restricted columns, row cap |
| `warehouse_mcp/db.py` | read-only DuckDB connection, locked configuration, timeout |
| `warehouse_mcp/semantic.py` | metric compiler, parameter binding, small-group suppression |
| `warehouse_mcp/server.py` | the five MCP tools, audit logging, hints for empty results |
| `warehouse_mcp/agent.py` | minimal agent over MCP stdio, Anthropic or OpenAI-compatible |
| `catalog.yml` | tables, restricted columns, metrics, dimensions |
| `evals/` | attack suite, legitimate queries, business questions, results |

## Known gaps

The restricted-column check works on column names. A view or derived table that renames `email` would need its own catalogue entry, which is why the agent only ever sees catalogued tables.

Small-group suppression covers `query_metric`, not `run_sql`. Free SQL can still count a group of one. A stricter setup would drop `run_sql` or enforce a minimum group size on every aggregate.

Prompt injection *through the data*, a malicious string stored in a text column and read back by the agent, is out of scope. The read-only design limits what such an injection could achieve, but it doesn't stop the agent from being misled.
