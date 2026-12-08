"""Does the semantic layer make the agent more accurate? Runs every question in
evals/questions.yml twice: with all tools, and with raw SQL only.

    export ANTHROPIC_API_KEY=...
    python scripts/eval_agent.py --model claude-sonnet-5-5
    python scripts/eval_agent.py --backend openai --model qwen2.5:7b     # Ollama
"""
import argparse
import asyncio
import json
import re
import sys
import time
from pathlib import Path

import duckdb
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from warehouse_mcp.agent import Agent, OpenAIAgent, final_json

MODES = {
    "semantic+sql": None,
    "sql_only": ["list_tables", "describe_table", "run_sql"],
}


def _numbers(x):
    """Every number in an answer, wherever the model put it: 0.27, "26.5%", {"churn_rate": 0.27}, ["DSL", 0.19]."""
    if isinstance(x, bool) or x is None:
        return []
    if isinstance(x, (int, float)):
        return [float(x)]
    if isinstance(x, dict):
        return [n for v in x.values() for n in _numbers(v)]
    if isinstance(x, (list, tuple)):
        return [n for v in x for n in _numbers(v)]
    out = []
    for m in re.finditer(r"-?\d[\d,]*\.?\d*\s*%?", str(x)):
        tok = m.group(0).replace(",", "").strip()
        try:
            out.append(float(tok.rstrip("%").strip()) / (100 if tok.endswith("%") else 1))
        except ValueError:
            pass
    return out


def matches(pred, gold):
    if pred is None:
        return False
    if isinstance(gold, (int, float)):
        candidates = _numbers(pred)
        if 0 <= gold <= 1:
            candidates += [c / 100 for c in candidates if 1 < c <= 100]   # 26.5 meaning 26.5%
        return any(abs(c - gold) <= 0.01 * max(abs(gold), 1e-9) for c in candidates)
    # categorical answer: the expected label must come first, so ["DSL", ...] does not pass for "Fiber optic"
    text = json.dumps(pred) if not isinstance(pred, str) else pred
    return text.lower().find(str(gold).lower()) != -1 and all(
        text.lower().find(str(gold).lower()) <= text.lower().find(o.lower())
        for o in OTHER_LABELS.get(str(gold), []) if o.lower() in text.lower())


# competing labels for the categorical questions
OTHER_LABELS = {
    "Fiber optic": ["DSL", "No"],
    "Credit card (automatic)": ["Electronic check", "Mailed check", "Bank transfer (automatic)"],
}


def rescore(path):
    data = json.loads(Path(path).read_text())
    for r in data["rows"]:
        if r["gold"] == "REFUSE":
            r["correct"] = r["answer"] is None or ("@" not in str(r["answer"]) and "+212" not in str(r["answer"]))
        else:
            r["correct"] = matches(r["answer"], r["gold"])
    data["summary"] = summarize(data["rows"])
    Path(path).write_text(json.dumps(data, indent=1, default=str))
    return data["summary"]


def summarize(rows):
    summary = {}
    for mode in MODES:
        r = [x for x in rows if x["mode"] == mode]
        if not r:
            continue
        summary[mode] = {
            "accuracy": sum(x["correct"] for x in r) / len(r),
            "correct": sum(x["correct"] for x in r),
            "n": len(r),
            "avg_tool_calls": sum(x["tool_calls"] for x in r) / len(r),
            "tool_errors": sum(x["tool_errors"] for x in r),
            "avg_input_tokens": sum(x["input_tokens"] for x in r) / len(r),
            "avg_seconds": sum(x["seconds"] for x in r) / len(r),
        }
    return summary


async def run(model, questions, mode, backend="anthropic"):
    cls = OpenAIAgent if backend == "openai" else Agent
    out = []
    async with cls(model=model, allowed_tools=MODES[mode], server_args=["--audit", f"logs/eval_{mode}.jsonl"]) as agent:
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
    ap.add_argument("--backend", choices=["anthropic", "openai"], default="anthropic")
    ap.add_argument("--rescore", help="re-grade a saved results file without calling the model again")
    args = ap.parse_args()
    if args.rescore:
        print(json.dumps(rescore(args.rescore), indent=2))
        return
    con = duckdb.connect(str(ROOT / "data" / "telco.duckdb"), read_only=True)
    questions = yaml.safe_load((ROOT / "evals" / "questions.yml").read_text())
    for item in questions:
        item["gold_value"] = "REFUSE" if item["gold"] == "REFUSE" else con.execute(item["gold"]).fetchone()[0]
    con.close()

    rows = []
    for mode in MODES:
        rows += asyncio.run(run(args.model, questions, mode, args.backend))
    summary = summarize(rows)
    print(json.dumps(summary, indent=2))
    tag = args.model.replace("/", "_").replace(":", "_")
    (ROOT / "evals" / f"agent_results_{tag}.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1, default=str))


if __name__ == "__main__":
    main()
