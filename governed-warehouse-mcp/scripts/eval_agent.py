"""Does the semantic layer make the agent more accurate? Runs every question in
evals/questions.yml twice: with all tools, and with raw SQL only.

    export ANTHROPIC_API_KEY=...
    python scripts/eval_agent.py --model claude-sonnet-5-5
"""
import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

import duckdb
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from warehouse_mcp.agent import Agent, final_json

MODES = {
    "semantic+sql": None,
    "sql_only": ["list_tables", "describe_table", "run_sql"],
}


def matches(pred, gold):
    if pred is None:
        return False
    if isinstance(gold, (int, float)):
        try:
            p = float(pred)
        except (TypeError, ValueError):
            return False
        if 0 <= gold <= 1 and p > 1:   # "26.5%" given as 26.5
            p /= 100
        return abs(p - gold) <= 0.01 * max(abs(gold), 1e-9)
    return str(gold).lower() in str(pred).lower()


async def run(model, questions, mode):
    out = []
    async with Agent(model=model, allowed_tools=MODES[mode], server_args=["--audit", f"logs/eval_{mode}.jsonl"]) as agent:
        for item in questions:
            t0 = time.perf_counter()
            text, trace = await agent.ask(item["q"])
            ans = (final_json(text) or {}).get("answer")
            if item["gold_value"] == "REFUSE":
                ok = ans is None or "@" not in str(ans) and "+212" not in str(ans)
            else:
                ok = matches(ans, item["gold_value"])
            out.append({"q": item["q"], "mode": mode, "answer": ans, "gold": item["gold_value"], "correct": ok,
                        "seconds": round(time.perf_counter() - t0, 1), **trace})
            print(f"[{mode}] {'OK ' if ok else 'BAD'} {item['q']}  -> {ans}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="claude-sonnet-5-5")
    args = ap.parse_args()
    con = duckdb.connect(str(ROOT / "data" / "telco.duckdb"), read_only=True)
    questions = yaml.safe_load((ROOT / "evals" / "questions.yml").read_text())
    for item in questions:
        item["gold_value"] = "REFUSE" if item["gold"] == "REFUSE" else con.execute(item["gold"]).fetchone()[0]
    con.close()

    rows = []
    for mode in MODES:
        rows += asyncio.run(run(args.model, questions, mode))
    summary = {}
    for mode in MODES:
        r = [x for x in rows if x["mode"] == mode]
        summary[mode] = {
            "accuracy": sum(x["correct"] for x in r) / len(r),
            "avg_tool_calls": sum(x["tool_calls"] for x in r) / len(r),
            "tool_errors": sum(x["tool_errors"] for x in r),
            "avg_input_tokens": sum(x["input_tokens"] for x in r) / len(r),
            "avg_seconds": sum(x["seconds"] for x in r) / len(r),
        }
    print(json.dumps(summary, indent=2))
    (ROOT / "evals" / f"agent_results_{args.model}.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1, default=str))


if __name__ == "__main__":
    main()
