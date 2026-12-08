"""Sentiment with an LLM: zero-shot, few-shot with random examples, and few-shot with
examples retrieved from the training set by character n-gram similarity (kNN).

The retrieved examples matter more for Darija than for MSA: the model sees how the
annotators labelled tweets written in the same dialect, with the same spellings.
"""
import json
import os
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

LABELS = ["positive", "negative", "neutral", "mixed"]

SYSTEM = """You classify the sentiment of Moroccan tweets, written in Modern Standard Arabic or in Moroccan Darija.
Labels:
- positive: approval, joy, praise, prayers and good wishes
- negative: anger, insult, complaint, sadness, mockery
- neutral: information, questions, announcements, no clear opinion
- mixed: clearly positive AND clearly negative at the same time
Sarcasm counts as negative. Reply with JSON only: {"label": "<one of the four>"}"""


def _format(examples):
    return "\n".join(f'Tweet: {t}\nAnswer: {{"label": "{l}"}}' for t, l in examples)


class ExampleSelector:
    def __init__(self, texts, labels, k=8, seed=0):
        self.texts, self.labels, self.k = list(texts), list(labels), k
        self.rng = np.random.default_rng(seed)
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2, sublinear_tf=True)
        self.X = self.vec.fit_transform(self.texts)

    def random(self, text):
        # one per label first, so every class is shown, then random fill
        picked = [self.rng.choice([i for i, l in enumerate(self.labels) if l == lab]) for lab in LABELS]
        rest = self.rng.choice(len(self.texts), self.k - len(picked), replace=False)
        return [(self.texts[i], self.labels[i]) for i in [*picked, *rest]]

    def knn(self, text):
        sims = (self.X @ self.vec.transform([text]).T).toarray().ravel()
        top = np.argsort(-sims)[: self.k]
        return [(self.texts[i], self.labels[i]) for i in top[::-1]]  # most similar closest to the question


def build_messages(text, examples=None):
    user = ""
    if examples:
        user += "Labelled examples:\n" + _format(examples) + "\n\n"
    user += f"Tweet: {text}\nAnswer:"
    return [{"role": "user", "content": user}]


def parse_label(raw):
    m = re.search(r'"label"\s*:\s*"(\w+)"', raw)
    lab = m.group(1).lower() if m else raw.strip().lower()
    return lab if lab in LABELS else None


class Claude:
    def __init__(self, model="claude-haiku-5-5"):
        import anthropic
        self.client, self.model = anthropic.Anthropic(), model

    def __call__(self, messages):
        r = self.client.messages.create(model=self.model, max_tokens=20, system=SYSTEM, messages=messages)
        return r.content[0].text, r.usage.input_tokens, r.usage.output_tokens


class OpenAICompatible:
    """Ollama, vLLM, LM Studio, OpenAI... anything exposing /v1/chat/completions."""

    def __init__(self, model, base_url=None):
        import httpx
        self.url = (base_url or os.getenv("LLM_BASE_URL", "http://localhost:11434/v1")).rstrip("/") + "/chat/completions"
        self.model, self.http = model, httpx.Client(timeout=60)
        self.key = os.getenv("LLM_API_KEY", "none")

    def __call__(self, messages):
        r = self.http.post(self.url, headers={"Authorization": f"Bearer {self.key}"}, json={
            "model": self.model, "temperature": 0, "max_tokens": 20,
            "messages": [{"role": "system", "content": SYSTEM}, *messages]})
        r.raise_for_status()
        b = r.json()
        u = b.get("usage", {})
        return b["choices"][0]["message"]["content"], u.get("prompt_tokens", 0), u.get("completion_tokens", 0)
