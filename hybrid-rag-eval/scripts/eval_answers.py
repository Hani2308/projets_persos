"""End-to-end RAG evaluation on SQuAD v2 dev, answerable AND unanswerable questions.

For each question: retrieve top-k, ask the LLM, verify the evidence quote.
Reports EM / F1 on answerable questions, and abstention precision / recall on the
unanswerable ones (SQuAD v2 questions written to look answerable from the passage).

    export ANTHROPIC_API_KEY=...
    python scripts/eval_answers.py --backend anthropic --model claude-haiku-5-5 --n 300

    ollama pull qwen2.5:7b
    python scripts/eval_answers.py --backend openai --model qwen2.5:7b --n 300
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rag import corpus, generate, metrics
from rag.encoders import WordLlamaEncoder
from rag.retrievers import BM25, Dense, ScoreFusion, top_k

OUT = Path(__file__).resolve().parents[1] / "results"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["anthropic", "openai"], default="anthropic")
    ap.add_argument("--model", default="claude-haiku-5-5")
    ap.add_argument("--base-url")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--n", type=int, default=300, help="questions sampled (half answerable, half not)")
    args = ap.parse_args()

    passages, queries = corpus.load()
    rng = random.Random(7)
    pos = rng.sample([q for q in queries if q.answerable], args.n // 2)
    neg = rng.sample([q for q in queries if not q.answerable], args.n // 2)
    sample = pos + neg
    rng.shuffle(sample)

    retriever = ScoreFusion(BM25(), Dense(WordLlamaEncoder())).index(passages)
    llm = (generate.Claude(args.model) if args.backend == "anthropic"
           else generate.OpenAICompatible(args.model, base_url=args.base_url))

    rows, t0 = [], time.perf_counter()
    for i, q in enumerate(sample, 1):
        ids = top_k(retriever.scores([q.text]), args.k)[0]
        ctx = [passages[j] for j in ids]
        out = generate.answer(llm, q.text, ctx)
        rows.append({"qid": q.qid, "question": q.text, "answerable": q.answerable, "gold": q.answers,
                     "gold_retrieved": q.pid in {c.pid for c in ctx}, **out})
        if i % 25 == 0:
            print(f"{i}/{len(sample)}")
    elapsed = time.perf_counter() - t0

    ans = [r for r in rows if r["answerable"]]
    una = [r for r in rows if not r["answerable"]]
    answered = [r for r in ans if r["answer"]]
    report = {
        "model": args.model, "k": args.k, "n": len(rows),
        "answerable": {
            "em": sum(metrics.exact_match(r["answer"], r["gold"]) for r in answered) / len(ans),
            "f1": sum(metrics.token_f1(r["answer"], r["gold"]) for r in answered) / len(ans),
            "answer_rate": len(answered) / len(ans),
            "gold_in_context": sum(r["gold_retrieved"] for r in ans) / len(ans),
        },
        "unanswerable": {"abstention_rate": sum(r["answer"] is None for r in una) / len(una)},
        "ungrounded_rejected": sum(not r["grounded"] for r in rows),
        "parse_errors": sum(bool(r.get("parse_error")) for r in rows),
        "seconds_per_question": round(elapsed / len(rows), 2),
    }
    # abstention seen as a classifier: positive class = "should say I don't know"
    tp = sum(r["answer"] is None for r in una)
    fp = sum(r["answer"] is None for r in ans)
    report["abstention_precision"] = tp / max(tp + fp, 1)
    print(json.dumps(report, indent=2))
    OUT.mkdir(exist_ok=True)
    tag = args.model.replace("/", "_").replace(":", "_")
    (OUT / f"answers_{tag}.json").write_text(json.dumps({"report": report, "rows": rows}, indent=1, default=str))


if __name__ == "__main__":
    main()
