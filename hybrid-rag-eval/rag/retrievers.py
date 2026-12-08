import re

import numpy as np

TOKEN = re.compile(r"[a-z0-9]+")
STOP = set("""a an and are as at be by for from has he in is it its of on that the to was were
will with what which who whom when where why how did does do this these those or not""".split())


def tokenize(text):
    return [t for t in TOKEN.findall(text.lower()) if t not in STOP]


class BM25:
    """Okapi BM25 over a sparse term matrix. Scores the whole corpus in one matmul,
    which is what makes 6k queries x 20k passages run in seconds."""

    name = "bm25"

    def __init__(self, k1=1.2, b=0.75):
        self.k1, self.b = k1, b

    def index(self, passages):
        from scipy import sparse
        docs = [tokenize(p.title + " " + p.text) for p in passages]
        self.vocab = {}
        rows, cols, vals = [], [], []
        for i, doc in enumerate(docs):
            counts = {}
            for t in doc:
                counts[t] = counts.get(t, 0) + 1
            for t, c in counts.items():
                rows.append(i)
                cols.append(self.vocab.setdefault(t, len(self.vocab)))
                vals.append(c)
        tf = sparse.csr_matrix((vals, (rows, cols)), shape=(len(docs), len(self.vocab)), dtype=np.float32)
        n = len(docs)
        df = np.bincount(tf.indices, minlength=len(self.vocab))
        self.idf = np.log1p((n - df + 0.5) / (df + 0.5)).astype(np.float32)
        lengths = np.array([len(d) for d in docs], dtype=np.float32)
        norm = self.k1 * (1 - self.b + self.b * lengths / lengths.mean())
        tf = tf.tocoo()
        weighted = tf.data * (self.k1 + 1) / (tf.data + norm[tf.row])
        self.matrix = sparse.csc_matrix((weighted, (tf.row, tf.col)), shape=tf.shape)
        return self

    def _query_vec(self, text):
        q = np.zeros(len(self.vocab), dtype=np.float32)
        for t in tokenize(text):
            j = self.vocab.get(t)
            if j is not None:
                q[j] += self.idf[j]
        return q

    def scores(self, queries):
        Q = np.stack([self._query_vec(q) for q in queries])
        return np.asarray((self.matrix @ Q.T).T)


class Dense:
    """Cosine similarity on normalised embeddings. Any encoder with an
    `encode(texts, kind) -> np.ndarray` method works; see `encoders.py`."""

    def __init__(self, encoder, name=None):
        self.encoder = encoder
        self.name = name or f"dense:{encoder.name}"

    def index(self, passages):
        self.emb = _normalise(self.encoder.encode([p.title + ". " + p.text for p in passages], kind="doc"))
        return self

    def scores(self, queries):
        return _normalise(self.encoder.encode(list(queries), kind="query")) @ self.emb.T


class Hybrid:
    """Reciprocal rank fusion (Cormack et al., 2009). Rank-based, so BM25 scores and
    cosine similarities never have to be put on the same scale."""

    def __init__(self, *retrievers, k=60, weights=None):
        self.retrievers = retrievers
        self.k = k
        self.weights = weights or [1.0] * len(retrievers)
        w = "" if len(set(self.weights)) == 1 else "w=" + "/".join(f"{x:g}" for x in self.weights) + " "
        self.name = f"rrf({w}" + "+".join(r.name for r in retrievers) + ")"

    def index(self, passages):
        for r in self.retrievers:
            r.index(passages)
        return self

    def scores(self, queries, depth=200):
        fused = None
        for r, w in zip(self.retrievers, self.weights):
            s = r.scores(queries)
            top = np.argpartition(-s, depth, axis=1)[:, :depth]
            order = np.take_along_axis(top, np.argsort(-np.take_along_axis(s, top, 1), axis=1), 1)
            contrib = np.zeros_like(s, dtype=np.float32)
            np.put_along_axis(contrib, order, w / (self.k + np.arange(1, depth + 1, dtype=np.float32)), 1)
            fused = contrib if fused is None else fused + contrib
        return fused


class ScoreFusion:
    """Weighted sum of per-query z-scored retriever outputs. Needs one weight to tune,
    but unlike RRF it keeps the margin information inside each ranked list."""

    def __init__(self, sparse, dense, alpha=0.3):
        self.sparse, self.dense, self.alpha = sparse, dense, alpha
        self.name = f"zfusion({sparse.name}+{alpha}*{dense.name})"

    def index(self, passages):
        self.sparse.index(passages)
        self.dense.index(passages)
        return self

    def scores(self, queries):
        return zscore(self.sparse.scores(queries)) + self.alpha * zscore(self.dense.scores(queries))


def zscore(s):
    return (s - s.mean(axis=1, keepdims=True)) / (s.std(axis=1, keepdims=True) + 1e-9)


def top_k(scores, k):
    idx = np.argpartition(-scores, k, axis=1)[:, :k]
    return np.take_along_axis(idx, np.argsort(-np.take_along_axis(scores, idx, 1), axis=1), 1)


def _normalise(x):
    x = np.asarray(x, dtype=np.float32)
    return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-9, None)
