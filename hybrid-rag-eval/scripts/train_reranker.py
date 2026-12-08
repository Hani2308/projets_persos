"""Train the LambdaMART reranker on SQuAD train questions, evaluate on dev.

    python scripts/train_reranker.py --train-queries 20000
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rag import corpus, metrics
from rag.encoders import WordLlamaEncoder
from rag.rerank import FEATURES, Candidates, Featurizer, LambdaMART, build_matrix
from rag.retrievers import BM25, Dense

OUT = Path(__file__).resolve().parents[1] / "results"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-queries", type=int, default=20000)
    ap.add_argument("--depth", type=int, default=30)
    ap.add_argument("--alpha", type=float, default=0.3, help="dense weight in the candidate fusion")
    args = ap.parse_args()

    passages, dev = corpus.load()
    _, train = corpus.load(query_split="train")
    dev = [q for q in dev if q.answerable]
    train = [q for q in train if q.answerable]
    random.Random(13).shuffle(train)
    train = train[: args.train_queries]
    idx = {p.pid: i for i, p in enumerate(passages)}

    bm25 = BM25().index(passages)
    dense = Dense(WordLlamaEncoder()).index(passages)
    cands = Candidates(bm25, dense, alpha=args.alpha, depth=args.depth)
    feat = Featurizer(passages, bm25.idf, bm25.vocab)

    t0 = time.perf_counter()
    Xtr, Ctr = build_matrix(feat, cands, [q.text for q in train])
    gold_tr = np.array([idx[q.pid] for q in train])
    ytr = (Ctr == gold_tr[:, None]).astype(int)
    keep = ytr.any(axis=1)  # a query whose gold passage is not among the candidates teaches nothing
    Xtr = Xtr.reshape(len(train), args.depth, -1)[keep].reshape(-1, len(FEATURES))
    ytr = ytr[keep].ravel()
    print(f"train: {keep.sum()} queries with gold in top-{args.depth}, features in {time.perf_counter() - t0:.0f}s")

    model = LambdaMART().fit(Xtr, ytr, args.depth)

    t0 = time.perf_counter()
    Xdv, Cdv = build_matrix(feat, cands, [q.text for q in dev])
    t_feat = time.perf_counter() - t0
    gold_dv = np.array([idx[q.pid] for q in dev])
    t0 = time.perf_counter()
    reranked = model.rerank(Xdv, Cdv, args.depth)
    t_model = time.perf_counter() - t0

    rank_fused = metrics.ranks_of_gold(Cdv, gold_dv)
    rank_rr = metrics.ranks_of_gold(reranked, gold_dv)
    res = {
        f"fusion(bm25 + {args.alpha}*dense)": metrics.retrieval_report(rank_fused, ks=(1, 3, 5, 10)),
        "fusion + lambdamart": metrics.retrieval_report(rank_rr, ks=(1, 3, 5, 10)),
    }
    for name, r in res.items():
        r["mrr@20"] = r.pop("mrr@20")
    res["fusion + lambdamart"]["recall@1_ci95"] = metrics.bootstrap_ci((rank_rr == 1))
    res["fusion + lambdamart"]["ms_per_query_rerank"] = round(1000 * (t_feat + t_model) / len(dev), 2)
    imp = model.model.booster_.feature_importance("gain")
    res["feature_gain"] = dict(sorted(zip(FEATURES, (imp / imp.sum()).round(4).tolist()), key=lambda kv: -kv[1]))
    res["train_queries"] = int(keep.sum())
    res["candidate_depth"] = args.depth

    for name in list(res)[:2]:
        r = res[name]
        print(f"{name:32s} R@1 {r['recall@1']:.3f}  R@3 {r['recall@3']:.3f}  R@5 {r['recall@5']:.3f}  MRR {r['mrr@20']:.3f}")
    print(json.dumps(res["feature_gain"], indent=1))
    OUT.mkdir(exist_ok=True)
    (OUT / "rerank.json").write_text(json.dumps(res, indent=2))
    model.model.booster_.save_model(str(OUT / "lambdamart.txt"))
    np.save(OUT / "ranks_reranked.npy", rank_rr)


if __name__ == "__main__":
    main()
