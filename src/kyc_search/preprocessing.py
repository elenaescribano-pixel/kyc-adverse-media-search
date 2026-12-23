"""Text cleaning, deduplication, title normalization, and tokenization for DOJ press releases."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable

# Standard English stopwords aligned with Spark MLlib StopWordsRemover defaults (subset covering core terms)
ENGLISH_STOPWORDS: frozenset[str] = frozenset(
    {
        "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your",
        "yours", "yourself", "yourselves", "he", "him", "his", "himself", "she",
        "her", "hers", "herself", "it", "its", "itself", "they", "them", "their",
        "theirs", "themselves", "what", "which", "who", "whom", "this", "that",
        "these", "those", "am", "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "having", "do", "does", "did", "doing", "a", "an",
        "the", "and", "but", "if", "or", "because", "as", "until", "while", "of",
        "at", "by", "for", "with", "about", "against", "between", "into", "through",
        "during", "before", "after", "above", "below", "to", "from", "up", "down",
        "in", "out", "on", "off", "over", "under", "again", "further", "then",
        "once", "here", "there", "when", "where", "why", "how", "all", "any",
        "both", "each", "few", "more", "most", "other", "some", "such", "no",
        "nor", "not", "only", "own", "same", "so", "than", "too", "very", "can",
        "will", "just", "should", "now", "also", "would", "could", "may", "might",
        "must", "one", "two", "three", "year", "years", "including", "according",
    }
)

# 14 DOJ-specific boilerplate terms removed in the original Spark pipeline
DOJ_STOPWORDS: frozenset[str] = frozenset(
    {
        "said", "attorney", "attorneys", "district", "department", "justice",
        "office", "court", "united", "states", "assistant", "announced",
        "today", "case",
    }
)

DEFAULT_STOPWORDS: frozenset[str] = ENGLISH_STOPWORDS | DOJ_STOPWORDS

_WHITESPACE_RE = re.compile(r"\s+")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9 ]")
_TOKEN_RE = re.compile(r"\w+")


def clean_whitespace(text: str) -> str:
    """Collapse repeated whitespace and strip leading/trailing spaces."""
    return _WHITESPACE_RE.sub(" ", text).strip()


def normalize_title(title: str) -> str:
    """Normalize a press release title for duplicate detection."""
    lowered = title.lower()
    alnum = _NON_ALNUM_RE.sub(" ", lowered)
    return clean_whitespace(alnum)


def tokenize(
    text: str,
    min_token_length: int = 3,
    stopwords: frozenset[str] | set[str] | None = DEFAULT_STOPWORDS,
) -> list[str]:
    """Tokenize text with regex word splitting, min length filtering, and stopword removal."""
    raw_tokens = _TOKEN_RE.findall(text.lower())
    sw = stopwords if stopwords is not None else frozenset()
    return [tok for tok in raw_tokens if len(tok) >= min_token_length and tok not in sw]


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Load a JSON Lines corpus file into a list of records."""
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def clean_and_deduplicate(records: Iterable[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Filter empty titles/bodies and deduplicate by normalized title and exact contents."""
    total_raw = 0
    non_empty: list[dict[str, Any]] = []

    for rec in records:
        total_raw += 1
        title = rec.get("title")
        contents = rec.get("contents")
        if not isinstance(title, str) or not isinstance(contents, str):
            continue
        title_clean = clean_whitespace(title)
        contents_clean = contents.strip()
        if not title_clean or not contents_clean:
            continue
        topics = rec.get("topics") or []
        if isinstance(topics, str):
            topics = [topics]
        non_empty.append(
            {
                "id": rec.get("id", f"doc_{total_raw:05d}"),
                "title": title_clean,
                "title_norm": normalize_title(title_clean),
                "contents": contents_clean,
                "date": str(rec.get("date", "")),
                "topics": [str(t) for t in topics if t],
                "url": str(rec.get("url", "")),
            }
        )

    seen_titles: set[str] = set()
    after_title_dedup: list[dict[str, Any]] = []
    for rec in non_empty:
        if rec["title_norm"] in seen_titles:
            continue
        seen_titles.add(rec["title_norm"])
        after_title_dedup.append(rec)

    seen_bodies: set[str] = set()
    deduped: list[dict[str, Any]] = []
    for rec in after_title_dedup:
        if rec["contents"] in seen_bodies:
            continue
        seen_bodies.add(rec["contents"])
        deduped.append(rec)

    stats = {
        "total_raw": total_raw,
        "after_empty_filter": len(non_empty),
        "after_title_dedup": len(after_title_dedup),
        "after_body_dedup": len(deduped),
        "duplicates_removed": len(non_empty) - len(deduped),
    }
    return deduped, stats


def prepare_corpus(
    records: Iterable[dict[str, Any]],
    min_token_length: int = 3,
    stopwords: frozenset[str] | set[str] | None = DEFAULT_STOPWORDS,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run full cleaning, deduplication, and tokenization pipeline on raw records."""
    cleaned, stats = clean_and_deduplicate(records)
    raw_lengths: list[int] = []
    clean_lengths: list[int] = []

    for rec in cleaned:
        raw_toks = _TOKEN_RE.findall(rec["contents"].lower())
        raw_lengths.append(len([t for t in raw_toks if len(t) >= min_token_length]))
        tokens = tokenize(rec["contents"], min_token_length=min_token_length, stopwords=stopwords)
        rec["tokens"] = tokens
        clean_lengths.append(len(tokens))

    avg_raw = round(sum(raw_lengths) / len(raw_lengths), 1) if raw_lengths else 0.0
    avg_clean = round(sum(clean_lengths) / len(clean_lengths), 1) if clean_lengths else 0.0
    stats["avg_tokens_before_stopwords"] = avg_raw
    stats["avg_tokens_after_stopwords"] = avg_clean
    return cleaned, stats
