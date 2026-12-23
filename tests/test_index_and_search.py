"""Unit tests for index building, pure-numpy semantic search, and guardrails."""

from pathlib import Path

from kyc_search.build_index import export_index
from kyc_search.search import KYCAdverseMediaSearchEngine
from kyc_search.train import Word2VecConfig


SAMPLE_CORPUS = Path("data/sample_corpus/doj_sample.jsonl")
SAMPLE_INDEX = Path("data/sample_index")


def test_prebuilt_sample_index_loads_and_searches():
    engine = KYCAdverseMediaSearchEngine.from_index_dir(SAMPLE_INDEX)
    assert len(engine.metadata) == 120

    resp = engine.search("money laundering shell companies wire transfers", top_k=5)
    assert len(resp.hits) == 5
    assert resp.latency_ms >= 0.0
    assert resp.human_review_required is True
    assert "Human Compliance Review Required" in resp.guardrail_notice
    scores = [h.score for h in resp.hits]
    assert scores == sorted(scores, reverse=True)


def test_topic_filter_restricts_results():
    engine = KYCAdverseMediaSearchEngine.from_index_dir(SAMPLE_INDEX)
    resp = engine.search("sanctions evasion export iran embargo", top_k=5, topic_filter="Export Control")
    assert len(resp.hits) == 5
    assert all("Export Control" in h.topics for h in resp.hits)


def test_oov_only_query_returns_empty_hits_safely():
    engine = KYCAdverseMediaSearchEngine.from_index_dir(SAMPLE_INDEX)
    resp = engine.search("zzzznonexistenttoken12345", top_k=5)
    assert resp.hits == []
    assert resp.matched_tokens == []
    assert "zzzznonexistenttoken12345" in resp.oov_tokens


def test_export_index_roundtrip_in_tmp_dir(tmp_path):
    cfg = Word2VecConfig(vector_size=32, window_size=3, min_count=3, max_iter=3, seed=42)
    meta = export_index(SAMPLE_CORPUS, tmp_path / "idx", config=cfg, prefer_spark=False)
    assert meta["num_documents"] == 120
    assert meta["backend"] == "gensim"

    engine = KYCAdverseMediaSearchEngine.from_index_dir(tmp_path / "idx")
    resp = engine.search("bribery foreign officials fcpa", top_k=3)
    assert len(resp.hits) == 3
