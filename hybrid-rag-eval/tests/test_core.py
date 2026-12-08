import numpy as np
import pytest

from rag import generate, metrics
from rag.corpus import Passage
from rag.rerank import _min_window
from rag.retrievers import BM25, Hybrid


def passages():
    return [
        Passage("a", "Rabat", "Rabat is the capital of Morocco and sits on the Atlantic coast."),
        Passage("b", "Casablanca", "Casablanca is the largest city of Morocco and its main port."),
        Passage("c", "Football", "Raja and Wydad are the two big football clubs of Casablanca."),
    ]


def test_bm25_ranks_the_obvious_passage_first():
    bm = BM25().index(passages())
    s = bm.scores(["capital of Morocco", "football clubs"])
    assert s[0].argmax() == 0
    assert s[1].argmax() == 2


def test_bm25_unknown_terms_score_zero():
    bm = BM25().index(passages())
    assert np.allclose(bm.scores(["zzzz qqqq"]), 0)


class Fixed:
    def __init__(self, s, name):
        self.s, self.name = np.array([s], dtype=np.float32), name

    def scores(self, queries):
        return self.s


def test_rrf_prefers_documents_ranked_well_by_both():
    a = Fixed([3.0, 2.0, 1.0, 0.0], "a")
    b = Fixed([0.0, 2.0, 1.0, 3.0], "b")
    fused = Hybrid(a, b, k=60).scores(["q"], depth=3)
    assert fused[0].argmax() == 1


def test_ranks_and_report():
    ranked = np.array([[5, 1, 2], [3, 4, 5], [9, 8, 7]])
    ranks = metrics.ranks_of_gold(ranked, np.array([5, 4, 1]))
    assert ranks.tolist() == [1, 2, 0]
    rep = metrics.retrieval_report(ranks, ks=(1, 3))
    assert rep["recall@1"] == pytest.approx(1 / 3)
    assert rep["recall@3"] == pytest.approx(2 / 3)
    assert rep["mrr@20"] == pytest.approx((1 + 0.5) / 3)


def test_squad_normalisation():
    assert metrics.exact_match("The Denver Broncos", ["Denver Broncos"]) == 1.0
    assert metrics.token_f1("Broncos", ["Denver Broncos"]) == pytest.approx(2 / 3)


def test_min_window():
    pos = {"capital": [3, 20], "morocco": [5]}
    assert _min_window(pos, {"capital", "morocco"}, 30) == pytest.approx(3 / 30)


def test_parse_and_grounding():
    ctx = passages()
    good = generate.parse('Sure: {"answer": "Rabat", "citations": [1], "evidence": "Rabat is the capital of Morocco"}')
    assert generate.check_grounding(good, ctx)
    invented = generate.parse('{"answer": "Fes", "citations": [1], "evidence": "Fes is the capital of Morocco"}')
    assert not generate.check_grounding(invented, ctx)
    wrong_cite = generate.parse('{"answer": "Rabat", "citations": [3], "evidence": "Rabat is the capital of Morocco"}')
    assert not generate.check_grounding(wrong_cite, ctx)
    # small models often copy the "(Title)" header from the prompt into the quote
    titled = {"answer": "Rabat", "citations": [1], "evidence": f'"({ctx[0].title}) Rabat is the capital of Morocco"'}
    assert generate.check_grounding(titled, ctx)
    numbered = {"answer": "Rabat", "citations": [1], "evidence": f"[1] ({ctx[0].title}) Rabat is the capital of Morocco"}
    assert generate.check_grounding(numbered, ctx)
    abstain = generate.parse('{"answer": null, "citations": [], "evidence": ""}')
    assert abstain["answer"] is None and generate.check_grounding(abstain, ctx)
    assert generate.parse("not json at all")["parse_error"]
    assert generate.parse('{"answer": 1876, "citations": [1], "evidence": "x"}')["answer"] == "1876"


def test_answer_drops_ungrounded_output():
    def fake_llm(question, ctx):
        return '{"answer": "Fes", "citations": [2], "evidence": "Fes is the capital"}', {}
    out = generate.answer(fake_llm, "capital?", passages())
    assert out["answer"] is None and out["grounded"] is False
