"""Unit tests for preprocessing, title normalization, deduplication, and tokenization."""

from kyc_search.preprocessing import (
    clean_and_deduplicate,
    normalize_title,
    prepare_corpus,
    tokenize,
)


def test_normalize_title_strips_punctuation_and_collapses_spaces():
    assert normalize_title("  Shell-Company!!  Charges:  2018  ") == "shell company charges 2018"


def test_tokenize_filters_short_tokens_and_doj_stopwords():
    text = "The United States Attorney today announced a money laundering indictment in Miami."
    tokens = tokenize(text)
    assert "money" in tokens
    assert "laundering" in tokens
    assert "indictment" in tokens
    assert "attorney" not in tokens
    assert "united" not in tokens
    assert "today" not in tokens
    assert "in" not in tokens


def test_clean_and_deduplicate_removes_empty_and_duplicates():
    raw = [
        {"title": "Case A!", "contents": "Money laundering wire transfers.", "topics": ["Financial Fraud"]},
        {"title": "case a", "contents": "Different body but duplicate normalized title."},
        {"title": "Case B", "contents": "Money laundering wire transfers."},
        {"title": "", "contents": "Empty title should be dropped."},
        {"title": "Case C", "contents": "   "},
        {"title": "Case D", "contents": "OFAC sanctions evasion export control violation."},
    ]
    cleaned, stats = clean_and_deduplicate(raw)
    assert stats["total_raw"] == 6
    assert stats["after_empty_filter"] == 4
    assert stats["after_title_dedup"] == 3
    assert stats["after_body_dedup"] == 2
    assert stats["duplicates_removed"] == 2
    assert len(cleaned) == 2


def test_prepare_corpus_adds_tokens_and_average_stats():
    raw = [
        {"title": "Sanctions Case", "contents": "OFAC sanctions evasion and Iran embargo violations."},
        {"title": "Bribery Case", "contents": "Foreign officials accepted FCPA bribery kickbacks."},
    ]
    docs, stats = prepare_corpus(raw)
    assert len(docs) == 2
    assert all("tokens" in d and len(d["tokens"]) > 0 for d in docs)
    assert stats["avg_tokens_after_stopwords"] > 0
