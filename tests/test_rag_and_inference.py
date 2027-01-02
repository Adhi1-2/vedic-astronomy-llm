"""Unit tests for BM25 RAG retriever, hybrid inference routing, and evaluation metrics."""

from src.evaluation.metrics import detect_hallucination_markers, exact_match, numerical_error, token_f1
from src.inference.engine import HybridVedicAstronomyEngine
from src.retrieval.rag import BM25Retriever


def test_bm25_retriever_diacritic_tolerance():
    rag = BM25Retriever.from_default_knowledge()
    hits = rag.retrieve("What is a nakshatra?", top_k=3)
    assert len(hits) >= 1
    assert "nakṣatra" in hits[0]["title"].lower()


def test_hybrid_engine_routes_date_and_sanskrit():
    eng = HybridVedicAstronomyEngine(model_path=None)
    res_date = eng.answer("Compare Sūrya Siddhānta and Modern astronomy for 2026-02-17")
    assert res_date["mode"] == "deterministic_tools_and_rag_only"
    assert len(res_date["tool_outputs"]) >= 1
    assert res_date["tool_outputs"][0]["tool"] == "compare_astronomical_models"

    res_sa = eng.answer("Explain the Sanskrit term मन्दोच्च")
    assert len(res_sa["tool_outputs"]) >= 1
    assert "mandocca" in str(res_sa["tool_outputs"]).lower()

    res_pl = eng.answer("Compute the surya_siddhanta sphuṭa Mars longitude on 2026-08-15")
    assert len(res_pl["tool_outputs"]) >= 1
    assert res_pl["tool_outputs"][0]["tool"] == "calculate_siddhanta_planets"


def test_evaluation_metrics():
    assert exact_match("1,577,917,828", "1577917828") == 0.0  # comma differs under space replace
    assert token_f1("Surya Siddhanta defines 365.258 days", "Surya Siddhanta 365.258 days") > 0.8
    ne = numerical_error("The sidereal year is 365.2588 days.", 365.258756, tolerance=0.01)
    assert ne["within_tolerance"] is True
    assert detect_hallucination_markers("You will be promoted next year", ["you will be promoted"]) is True
