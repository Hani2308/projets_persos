"""Embedding backends. Kept tiny on purpose: one method, `encode`."""
import numpy as np


class WordLlamaEncoder:
    """Static token embeddings distilled from Llama 2 (dleemiller/WordLlama).
    No transformer forward pass, so the full 20k-passage corpus encodes on a laptop CPU
    in a few seconds. The trade-off is weaker semantics than a contextual model."""

    def __init__(self, dim=256):
        from wordllama import WordLlama
        self.model = WordLlama.load(dim=dim)
        self.name = f"wordllama-{dim}"

    def encode(self, texts, kind="doc", batch_size=512):
        return np.vstack([self.model.embed(texts[i:i + batch_size]) for i in range(0, len(texts), batch_size)])


class SentenceTransformerEncoder:
    """Any sentence-transformers model, e.g. BAAI/bge-small-en-v1.5 or intfloat/multilingual-e5-small.
    `query_prefix` / `doc_prefix` cover models trained with instructions (e5, bge)."""

    def __init__(self, model_name, query_prefix="", doc_prefix="", device=None):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name, device=device)
        self.name = model_name.split("/")[-1]
        self.prefix = {"query": query_prefix, "doc": doc_prefix}

    def encode(self, texts, kind="doc", batch_size=64):
        prefix = self.prefix[kind]
        return self.model.encode([prefix + t for t in texts], batch_size=batch_size,
                                 normalize_embeddings=True, show_progress_bar=len(texts) > 1000)
