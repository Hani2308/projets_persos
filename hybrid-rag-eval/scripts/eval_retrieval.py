"""Retrieval benchmark: BM25 vs dense vs hybrid (RRF) on SQuAD v2 dev questions,
against ~20k Wikipedia passages (dev + train paragraphs).

    python scripts/eval_retrieval.py                       # BM25 + WordLlama, CPU, ~1 min
    python scripts/eval_retrieval.py --st BAAI/bge-small-en-v1.5 --st-query-prefix "Represent this sentence for searching relevant passages: "
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rag import corpus, metrics
from rag.retrievers import BM25, Dense, Hybrid, ScoreFusion, top_k

OUT = Path(__file__).resolve().parents[1] / "results"


def run(retriever, queries, pid_index, k=20, batch=500):
    ranked = []
    for i in range(0, len(queries), batch):
        s = retriever.scores([q.text for q in queries[i:i + batch]])
        ranked.append(top_k(s, k))
    ranked = np.vstack(ranked)
    gold = np.array([pid_index[q.pid] for q in queries])
    return metrics.ranks_of_gold(ranked, gold)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-distractors", action="store_true", help="dev paragraphs only (~1.2k)")
    ap.add_argument("--st", help="sentence-transformers model name for an extra dense run")
    ap.add_argument("--st-query-prefix", default="")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()

    passages, queries = corpus.load(distractors=not args.no_distractors)
    queries = [q for q in queries if q.answerable][: args.limit]
    pid_index = {p.pid: i for i, p in enumerate(passages)}
    print(f"{len(passages)} passages, {len(queries)} answerable queries")

    from rag.encoders import WordLlamaEncoder
    bm25 = BM25()
    wl = Dense(WordLlamaEncoder())
    systems = [bm25, wl, Hybrid(bm25, wl), Hybrid(bm25, wl, weights=[1, 0.2]), ScoreFusion(bm25, wl, 0.3)]
    if args.st:
        from rag.encoders import SentenceTransformerEncoder
        st = Dense(SentenceTransformerEncoder(args.st, query_prefix=args.st_query_prefix))
        systems += [st, Hybrid(bm25, st)]

    results, per_query = {}, {}
    for sysm in systems:
        t0 = time.perf_counter()
        if not isinstance(sysm, (Hybrid, ScoreFusion)):
            sysm.index(passages)
        t_index = time.perf_counter() - t0
        t0 = time.perf_counter()
        ranks = run(sysm, queries, pid_index)
        t_query = time.perf_counter() - t0
        rep = metrics.retrieval_report(ranks)
        rep["recall@5_ci95"] = metrics.bootstrap_ci((ranks > 0) & (ranks <= 5))
        rep["index_s"] = round(t_index, 1)
        rep["ms_per_query"] = round(1000 * t_query / len(queries), 2)
        results[sysm.name] = rep
        per_query[sysm.name] = ranks
        print(f"{sysm.name:40s} R@1 {rep['recall@1']:.3f}  R@5 {rep['recall@5']:.3f}  "
              f"R@20 {rep['recall@20']:.3f}  MRR {rep['mrr@20']:.3f}  {rep['ms_per_query']} ms/q")

    # where does each system win? (gold in top 5 for one, not the other)
    names = list(per_query)
    hit = {n: (r > 0) & (r <= 5) for n, r in per_query.items()}
    overlap = {f"{a} only": int((hit[a] & ~hit[b]).sum()) for a in names[:2] for b in names[:2] if a != b}

    OUT.mkdir(exist_ok=True)
    payload = {"n_passages": len(passages), "n_queries": len(queries), "systems": results, "top5_wins": overlap}
    (OUT / "retrieval.json").write_text(json.dumps(payload, indent=2))
    np.savez_compressed(OUT / "ranks.npz", **{n.replace(":", "_"): r for n, r in per_query.items()})
    print(json.dumps(overlap, indent=2))


if __name__ == "__main__":
    main()
