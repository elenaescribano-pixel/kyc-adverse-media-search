"""Lightweight pure-numpy cosine-similarity semantic search engine for KYC adverse media."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from kyc_search.preprocessing import tokenize


TYPOLOGY_PRESETS: dict[str, str] = {
    "Money Laundering (AML)": "money laundering shell companies wire transfers offshore accounts structuring",
    "Sanctions Evasion (OFAC / Export Controls)": "sanctions evasion export iran embargo ofac restricted dual use",
    "Bribery & Foreign Corruption (FCPA)": "bribery foreign officials corruption kickbacks fcpa public contracts",
    "Wire & Securities Fraud": "securities fraud wire fraud insider trading accounting ponzi investors",
}

NEGATION_CUES: tuple[str, ...] = (
    "acquitted",
    "not charged",
    "no evidence",
    "charges dismissed",
    "exonerated",
    "cleared of",
)


@dataclass
class SearchHit:
    """Single ranked adverse media hit."""

    rank: int
    doc_id: str
    title: str
    score: float
    date: str
    topics: list[str]
    url: str
    snippet: str
    negation_warning: bool


@dataclass
class SearchResponse:
    """Structured search response with measured latency and compliance guardrails."""

    query: str
    matched_tokens: list[str]
    oov_tokens: list[str]
    latency_ms: float
    hits: list[SearchHit]
    human_review_required: bool = True
    guardrail_notice: str = (
        "Human Compliance Review Required: Semantic similarity surfaces candidate adverse media only. "
        "Analysts must verify entity identity, check for acquittals/negation, and confirm exact sanctions lists "
        "through deterministic rules-based screening before assigning a KYC risk rating."
    )


class KYCAdverseMediaSearchEngine:
    """Pure-numpy semantic search engine with zero Spark or Java runtime dependencies."""

    def __init__(
        self,
        doc_vectors: np.ndarray,
        word_vectors: np.ndarray,
        vocab: dict[str, int],
        metadata: list[dict[str, Any]],
        index_meta: dict[str, Any] | None = None,
    ) -> None:
        self.doc_vectors = np.asarray(doc_vectors, dtype=np.float32)
        self.word_vectors = np.asarray(word_vectors, dtype=np.float32)
        self.vocab = vocab
        self.metadata = metadata
        self.index_meta = index_meta or {}

    @classmethod
    def from_index_dir(cls, index_dir: str | Path) -> "KYCAdverseMediaSearchEngine":
        """Load prebuilt numpy vectors and JSON metadata from disk."""
        root = Path(index_dir)
        doc_vectors = np.load(root / "doc_vectors.npy")
        word_vectors = np.load(root / "word_vectors.npy")
        vocab = json.loads((root / "vocab.json").read_text(encoding="utf-8"))
        metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
        meta_path = root / "index_meta.json"
        index_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        return cls(
            doc_vectors=doc_vectors,
            word_vectors=word_vectors,
            vocab=vocab,
            metadata=metadata,
            index_meta=index_meta,
        )

    def _embed_query(self, query: str) -> tuple[np.ndarray, list[str], list[str]]:
        tokens = tokenize(query)
        matched = [t for t in tokens if t in self.vocab]
        oov = [t for t in tokens if t not in self.vocab]
        if not matched:
            dim = self.doc_vectors.shape[1] if self.doc_vectors.ndim == 2 else 0
            return np.zeros(dim, dtype=np.float32), matched, oov
        idxs = [self.vocab[t] for t in matched]
        vec = self.word_vectors[idxs].mean(axis=0).astype(np.float32)
        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec = vec / norm
        return vec, matched, oov

    def search(
        self,
        query: str,
        top_k: int = 10,
        topic_filter: str | None = None,
    ) -> SearchResponse:
        """Rank documents by cosine similarity and return structured hits with measured latency."""
        t0 = time.perf_counter()
        query_vec, matched, oov = self._embed_query(query)

        if not matched or self.doc_vectors.size == 0:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            return SearchResponse(
                query=query,
                matched_tokens=matched,
                oov_tokens=oov,
                latency_ms=latency_ms,
                hits=[],
            )

        scores = self.doc_vectors @ query_vec
        order = np.argsort(scores)[::-1]

        hits: list[SearchHit] = []
        for idx in order:
            meta = self.metadata[int(idx)]
            topics = meta.get("topics", [])
            if topic_filter and topic_filter != "All Topics" and topic_filter not in topics:
                continue
            body_text = (meta.get("contents") or meta.get("snippet") or "").lower()
            has_negation = any(cue in body_text for cue in NEGATION_CUES)
            hits.append(
                SearchHit(
                    rank=len(hits) + 1,
                    doc_id=str(meta.get("id", idx)),
                    title=str(meta.get("title", "")),
                    score=round(float(scores[int(idx)]), 4),
                    date=str(meta.get("date", "")),
                    topics=list(topics),
                    url=str(meta.get("url", "")),
                    snippet=str(meta.get("snippet", "")),
                    negation_warning=has_negation,
                )
            )
            if len(hits) >= top_k:
                break

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return SearchResponse(
            query=query,
            matched_tokens=matched,
            oov_tokens=oov,
            latency_ms=latency_ms,
            hits=hits,
        )

    def available_topics(self) -> list[str]:
        """Return sorted unique DOJ topic tags present in the index."""
        topics: set[str] = set()
        for m in self.metadata:
            for t in m.get("topics", []):
                topics.add(str(t))
        return sorted(topics)
