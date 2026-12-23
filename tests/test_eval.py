"""Unit tests for retrieval evaluation metrics and runnable evaluation harness."""

from pathlib import Path

from kyc_search.eval import (
    evaluate_index_summary,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from kyc_search.preprocessing import load_jsonl, prepare_corpus
from kyc_search.search import KYCAdverseMediaSearchEngine


def test_ir_metrics_math():
    rels = [True, False, True, False, False]
    assert precision_at_k(rels, 5) == 0.4
    assert recall_at_k(rels, 4, 5) == 0.5
    assert reciprocal_rank(rels) == 1.0
    assert reciprocal_rank([False, True, False]) == 0.5
    assert reciprocal_rank([False, False]) == 0.0
    assert 0.0 < ndcg_at_k(rels, 4, 5) < 1.0
    assert ndcg_at_k([True, True], 2, 2) == 1.0


def test_evaluate_index_summary_runs_on_sample_index():
    raw = load_jsonl(Path("data/sample_corpus/doj_sample.jsonl"))
    docs, _ = prepare_corpus(raw)
    engine = KYCAdverseMediaSearchEngine.from_index_dir(Path("data/sample_index"))

    summary = evaluate_index_summary(engine, docs, k=10, latency_repeats=3)
    assert summary["num_documents"] == 120
    assert len(summary["per_typology"]) == 4
    assert 0.0 <= summary["mean_precision_at_k_topic"] <= 1.0
    assert 0.0 <= summary["mean_ndcg_at_k_topic"] <= 1.0
    assert summary["p50_latency_ms"] >= 0.0
    assert summary["p95_latency_ms"] >= summary["p50_latency_ms"]
    assert summary["unit_economics"]["free_tier_cost_per_query_usd"] == 0.0
