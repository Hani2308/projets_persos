import collections
import re
import string

import numpy as np


def ranks_of_gold(ranked_ids, gold_ids):
    """1-based rank of the gold passage in each ranked list, 0 if it was not retrieved."""
    out = np.zeros(len(gold_ids), dtype=int)
    for i, (row, gold) in enumerate(zip(ranked_ids, gold_ids)):
        hit = np.flatnonzero(row == gold)
        out[i] = hit[0] + 1 if hit.size else 0
    return out


def retrieval_report(ranks, ks=(1, 3, 5, 10, 20)):
    found = ranks > 0
    rep = {f"recall@{k}": float(np.mean(found & (ranks <= k))) for k in ks}
    rep["mrr@20"] = float(np.mean(np.where(found & (ranks <= 20), 1.0 / np.maximum(ranks, 1), 0.0)))
    # one relevant passage per query, so nDCG@10 reduces to 1/log2(rank+1)
    rep["ndcg@10"] = float(np.mean(np.where(found & (ranks <= 10), 1.0 / np.log2(np.maximum(ranks, 1) + 1), 0.0)))
    return rep


def bootstrap_ci(values, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=float)
    means = values[rng.integers(0, len(values), (n, len(values)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


# SQuAD answer normalisation, same rules as the official evaluation script
def normalize_answer(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def exact_match(pred, golds):
    return max(float(normalize_answer(pred) == normalize_answer(g)) for g in golds)


def token_f1(pred, golds):
    def f1(p, g):
        p, g = normalize_answer(p).split(), normalize_answer(g).split()
        common = sum((collections.Counter(p) & collections.Counter(g)).values())
        if common == 0:
            return 0.0
        prec, rec = common / len(p), common / len(g)
        return 2 * prec * rec / (prec + rec)
    return max(f1(pred, g) for g in golds)
