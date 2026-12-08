"""Second-stage reranker: LightGBM LambdaMART over hand-built query/passage features.

Why not a cross-encoder? It would win on quality, but it costs a transformer forward pass
per (query, passage) pair. This one scores 30 candidates in about a millisecond on CPU and
every feature can be inspected, which makes failures easy to explain.

Candidates come from a score fusion of BM25 and the dense retriever. Training uses
SQuAD *train* questions only; evaluation uses dev questions, so no question is seen twice.
"""
import re

import numpy as np

from .retrievers import tokenize, zscore

SENT = re.compile(r"(?<=[.!?])\s+")
NUM = re.compile(r"\b\d[\d,.]*\b")
YEAR = re.compile(r"\b1[0-9]{3}\b|\b20[0-9]{2}\b")
CAP = re.compile(r"\b[A-Z][a-z]+")

FEATURES = [
    "bm25", "bm25_rel", "bm25_rank", "dense", "dense_rel", "dense_rank", "fused",
    "coverage", "idf_coverage", "bigram_overlap", "best_sent_idf_cov", "min_window",
    "title_overlap", "p_len", "p_numbers", "p_years", "p_caps",
    "q_when", "q_howmany", "q_who", "q_where", "q_len",
]


class Candidates:
    """BM25 + dense fused on z-scores; keeps raw scores so the reranker can use them."""

    def __init__(self, bm25, dense, alpha=0.3, depth=30):
        self.bm25, self.dense, self.alpha, self.depth = bm25, dense, alpha, depth

    def __call__(self, questions):
        b, d = self.bm25.scores(questions), self.dense.scores(questions)
        fused = zscore(b) + self.alpha * zscore(d)
        top = np.argpartition(-fused, self.depth, axis=1)[:, :self.depth]
        top = np.take_along_axis(top, np.argsort(-np.take_along_axis(fused, top, 1), axis=1), 1)
        rank_b = _rank_within(b, top)
        rank_d = _rank_within(d, top)
        pick = lambda s: np.take_along_axis(s, top, 1)
        return top, {"bm25": pick(b), "dense": pick(d), "fused": pick(fused),
                     "bm25_rank": rank_b, "dense_rank": rank_d}


def _rank_within(scores, top):
    sub = np.take_along_axis(scores, top, 1)
    return np.argsort(np.argsort(-sub, axis=1), axis=1) + 1


class Featurizer:
    def __init__(self, passages, idf, vocab):
        self.passages = passages
        self.idf, self.vocab = idf, vocab
        self._cache = {}

    def _passage(self, i):
        if i not in self._cache:
            p = self.passages[i]
            toks = tokenize(p.text)
            sents = [set(tokenize(s)) for s in SENT.split(p.text)]
            pos = {}
            for j, t in enumerate(toks):
                pos.setdefault(t, []).append(j)
            self._cache[i] = {
                "toks": set(toks), "bigrams": set(zip(toks, toks[1:])), "sents": sents, "pos": pos,
                "title": set(tokenize(p.title)), "len": len(toks),
                "numbers": len(NUM.findall(p.text)), "years": len(YEAR.findall(p.text)),
                "caps": len(CAP.findall(p.text)) / max(len(toks), 1),
            }
        return self._cache[i]

    def _w(self, t):
        j = self.vocab.get(t)
        return self.idf[j] if j is not None else 0.0

    def query_rows(self, question, cand_ids, scores_row):
        q = tokenize(question)
        qset = set(q)
        qbi = set(zip(q, q[1:]))
        ql = question.lower()
        w = {t: self._w(t) for t in qset}
        wsum = sum(w.values()) or 1.0
        qflags = [ql.startswith("when") or "what year" in ql, "how many" in ql or "how much" in ql,
                  ql.startswith("who") or " whom" in ql, ql.startswith("where")]
        b, d = scores_row["bm25"], scores_row["dense"]
        rows = []
        for k, pid in enumerate(cand_ids):
            p = self._passage(pid)
            hit = qset & p["toks"]
            rows.append([
                b[k], b[k] / (b.max() + 1e-9), scores_row["bm25_rank"][k],
                d[k], d[k] - d.max(), scores_row["dense_rank"][k], scores_row["fused"][k],
                len(hit) / max(len(qset), 1),
                sum(w[t] for t in hit) / wsum,
                len(qbi & p["bigrams"]),
                max((sum(w[t] for t in qset & s) / wsum for s in p["sents"]), default=0.0),
                _min_window(p["pos"], hit, p["len"]),
                len(qset & p["title"]) / max(len(qset), 1),
                p["len"], p["numbers"], p["years"], p["caps"],
                *map(float, qflags), len(q),
            ])
        return rows


def _min_window(pos, terms, n):
    """Smallest token window containing one occurrence of each matched query term, / passage length."""
    if len(terms) < 2:
        return 1.0
    events = sorted((j, t) for t in terms for j in pos[t])
    need, have, best, left = len(terms), {}, n, 0
    for right, (j, t) in enumerate(events):
        have[t] = have.get(t, 0) + 1
        while len(have) == need:
            best = min(best, j - events[left][0] + 1)
            lt = events[left][1]
            have[lt] -= 1
            if have[lt] == 0:
                del have[lt]
            left += 1
    return best / max(n, 1)


def build_matrix(featurizer, candidates, questions, batch=500):
    X, cand_all = [], []
    for i in range(0, len(questions), batch):
        chunk = questions[i:i + batch]
        top, sc = candidates(chunk)
        for r, q in enumerate(chunk):
            row_scores = {k: v[r] for k, v in sc.items()}
            X.extend(featurizer.query_rows(q, top[r], row_scores))
        cand_all.append(top)
    return np.asarray(X, dtype=np.float32), np.vstack(cand_all)


class LambdaMART:
    def __init__(self, **params):
        import lightgbm as lgb
        self.model = lgb.LGBMRanker(objective="lambdarank", n_estimators=400, learning_rate=0.05,
                                    num_leaves=31, min_child_samples=50, subsample=0.8, subsample_freq=1,
                                    colsample_bytree=0.8, random_state=0, verbose=-1, **params)

    def fit(self, X, y, depth):
        self.model.fit(X, y, group=[depth] * (len(X) // depth), feature_name=FEATURES)
        return self

    def rerank(self, X, cand, depth):
        s = self.model.booster_.predict(X).reshape(-1, depth)
        order = np.argsort(-s, axis=1)
        return np.take_along_axis(cand, order, 1)
