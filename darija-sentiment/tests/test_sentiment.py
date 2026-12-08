import pandas as pd
import pytest

from sentiment import data, llm
from sentiment.normalize import normalize


def test_normalize_unifies_spelling_variants():
    assert normalize("إن شاء الله") == normalize("ان شاء الله")
    assert normalize("مدرسة") == normalize("مدرسه")
    assert normalize("زويييييين") == "زويين"
    assert normalize("سَلَامٌ") == "سلام"
    assert normalize("@user شوف https://t.co/x #المغرب") == "شوف المغرب"
    assert normalize("واو😍") == "واو 😍"


def test_normalize_steps_are_selectable():
    assert normalize("زويييين", steps=()) == "زويييين"


def test_dedupe_drops_repeats_and_conflicting_labels():
    df = pd.DataFrame({
        "text": ["a b", "a  b", "c", "c", "d"],
        "label": ["positive", "positive", "positive", "negative", "neutral"],
        "variety": ["standard"] * 5,
    })
    out = data.dedupe(df)
    assert sorted(out["text"]) == ["a b", "d"]


def test_parse_label():
    assert llm.parse_label('{"label": "Negative"}') == "negative"
    assert llm.parse_label("positive") == "positive"
    assert llm.parse_label("I think it is happy") is None


def test_knn_examples_are_similar():
    sel = llm.ExampleSelector(["الماتش زوين بزاف", "الماتش خايب", "الطقس اليوم", "الطقس غدا", "تبارك الله عليك"] * 3,
                              ["positive", "negative", "neutral", "neutral", "positive"] * 3, k=3)
    ex = sel.knn("الماتش زوين")
    assert ex[-1][0] == "الماتش زوين بزاف"


def test_api_predicts(tmp_path):
    from pathlib import Path
    if not (Path(__file__).resolve().parents[1] / "results" / "model.joblib").exists():
        pytest.skip("run scripts/benchmark.py first")
    from fastapi.testclient import TestClient
    import serve
    c = TestClient(serve.app)
    r = c.post("/predict", json={"texts": ["الله يحفظك ويخليك", "حكومة فاشلة"]})
    assert r.status_code == 200
    labels = [p["label"] for p in r.json()["predictions"]]
    assert labels[0] == "positive" and labels[1] == "negative"
    assert c.post("/predict", json={"texts": []}).status_code == 422
