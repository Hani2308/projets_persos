"""Ask a question against the SQuAD Wikipedia passages.

    python scripts/ask.py "When did Beyonce start becoming popular?"
    python scripts/ask.py --no-llm "Which NFL team won Super Bowl 50?"    # retrieval only
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rag import corpus, generate
from rag.encoders import WordLlamaEncoder
from rag.retrievers import BM25, Dense, ScoreFusion, top_k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--backend", choices=["anthropic", "openai"], default="anthropic")
    ap.add_argument("--model", default="claude-haiku-5-5")
    args = ap.parse_args()

    passages, _ = corpus.load()
    retriever = ScoreFusion(BM25(), Dense(WordLlamaEncoder())).index(passages)
    ctx = [passages[j] for j in top_k(retriever.scores([args.question]), args.k)[0]]
    for i, p in enumerate(ctx, 1):
        print(f"[{i}] {p.title}: {p.text[:160]}...")
    if args.no_llm:
        return
    llm = generate.Claude(args.model) if args.backend == "anthropic" else generate.OpenAICompatible(args.model)
    out = generate.answer(llm, args.question, ctx)
    print()
    print(json.dumps({k: out[k] for k in ("answer", "citations", "evidence", "grounded")}, indent=2))


if __name__ == "__main__":
    main()
