"""Verifiable paragraph-level citations for KYC adverse media hits (pure numpy, zero Spark/Java)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import re
from typing import Any, Protocol

import numpy as np

from kyc_search.preprocessing import tokenize

# Acquittal / dismissal / negation cues (superset of the document-level cues in search.py)
PARAGRAPH_NEGATION_CUES: tuple[str, ...] = (
    "acquitted",
    "acquittal",
    "not guilty",
    "dismissed",
    "dismissal",
    "exonerated",
    "cleared of all charges",
    "cleared of all allegations",
    "cleared of",
    "charges dropped",
    "dropped the charges",
    "not charged",
    "no evidence",
)

EVIDENCE_RISK = "risk_evidence"
EVIDENCE_NEGATION = "acquittal_or_negation"

# Abbreviations whose trailing period must not be treated as a sentence boundary.
_ABBREVIATIONS: tuple[str, ...] = ("U.S.", "U.K.", "Inc.", "Ltd.", "Corp.", "Co.", "Mr.", "Ms.", "Dr.", "Jr.", "No.", "St.")
_DOT_PLACEHOLDER = "\u2024"
_SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+(?=[\"'(]?[A-Z0-9$])")
_PARAGRAPH_BREAK_RE = re.compile(r"\n\s*\n|\r\n\s*\r\n")


class EmbeddingEngine(Protocol):
    """Minimal interface satisfied by KYCAdverseMediaSearchEngine."""

    vocab: dict[str, int]
    word_vectors: np.ndarray
    metadata: list[dict[str, Any]]


@dataclass
class Paragraph:
    """One citable span of a press release with a stable identifier."""

    citation_id: str
    doc_id: str
    paragraph_index: int
    text: str
    segmentation: str  # "paragraph_break" or "sentence_group"
    char_start: int
    char_end: int


@dataclass
class ParagraphCitation:
    """Scored evidence paragraph surfaced for one search hit."""

    citation_id: str
    doc_id: str
    paragraph_index: int
    text: str
    segmentation: str
    char_start: int
    char_end: int
    score: float
    semantic_score: float
    lexical_overlap: float
    matched_terms: list[str] = field(default_factory=list)
    evidence_type: str = EVIDENCE_RISK
    negation_cues: list[str] = field(default_factory=list)
    text_sha256: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def split_sentences(text: str) -> list[tuple[int, int]]:
    """Return (start, end) character spans of sentences, keeping abbreviations such as 'U.S.' intact."""
    protected = text
    for abbr in _ABBREVIATIONS:
        protected = protected.replace(abbr, abbr.replace(".", _DOT_PLACEHOLDER))
    spans: list[tuple[int, int]] = []
    start = 0
    for m in _SENTENCE_BOUNDARY_RE.finditer(protected):
        spans.append((start, m.start()))
        start = m.end()
    spans.append((start, len(text)))
    cleaned: list[tuple[int, int]] = []
    for s, e in spans:
        while s < e and text[s].isspace():
            s += 1
        while e > s and text[e - 1].isspace():
            e -= 1
        if e > s:
            cleaned.append((s, e))
    return cleaned


def split_into_paragraphs(
    doc_id: str,
    text: str,
    sentences_per_group: int = 2,
) -> list[Paragraph]:
    """Split a press release body into stable citable paragraphs.

    Paragraph breaks (blank lines) are used when present. DOJ-format releases are often a single
    block, so the fallback groups consecutive sentences (sentences_per_group per chunk, default 2).
    Every non-empty document yields at least one paragraph, so every hit has a verifiable citation.
    """
    text = text or ""
    if not text.strip():
        return []

    spans: list[tuple[int, int]] = []
    if _PARAGRAPH_BREAK_RE.search(text):
        segmentation = "paragraph_break"
        pos = 0
        for m in _PARAGRAPH_BREAK_RE.finditer(text):
            spans.append((pos, m.start()))
            pos = m.end()
        spans.append((pos, len(text)))
    else:
        segmentation = "sentence_group"
        sentences = split_sentences(text)
        group = max(1, int(sentences_per_group))
        for i in range(0, len(sentences), group):
            chunk = sentences[i : i + group]
            spans.append((chunk[0][0], chunk[-1][1]))

    paragraphs: list[Paragraph] = []
    for s, e in spans:
        while s < e and text[s].isspace():
            s += 1
        while e > s and text[e - 1].isspace():
            e -= 1
        if e <= s:
            continue
        idx = len(paragraphs) + 1
        paragraphs.append(
            Paragraph(
                citation_id=f"{doc_id}#P{idx:02d}",
                doc_id=doc_id,
                paragraph_index=idx,
                text=text[s:e],
                segmentation=segmentation,
                char_start=s,
                char_end=e,
            )
        )
    return paragraphs


def detect_negation_cues(text: str) -> list[str]:
    """Return acquittal/dismissal/negation cues present in a text span (case-insensitive)."""
    lowered = (text or "").lower()
    found: list[str] = []
    for cue in PARAGRAPH_NEGATION_CUES:
        if cue in lowered and not any(cue in longer for longer in found):
            found.append(cue)
    return found


def _embed(engine: EmbeddingEngine, tokens: list[str]) -> np.ndarray | None:
    matched = [t for t in tokens if t in engine.vocab]
    if not matched:
        return None
    vec = np.asarray(engine.word_vectors[[engine.vocab[t] for t in matched]], dtype=np.float32).mean(axis=0)
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 0.0 else vec


def score_paragraph(
    engine: EmbeddingEngine,
    query: str,
    paragraph_text: str,
    semantic_weight: float = 0.7,
) -> tuple[float, float, float, list[str]]:
    """Score a paragraph against the query: Word2Vec cosine similarity + lexical token overlap.

    Returns (combined_score, semantic_score, lexical_overlap, matched_terms).
    """
    query_tokens = list(dict.fromkeys(tokenize(query)))
    para_tokens = set(tokenize(paragraph_text))
    matched_terms = [t for t in query_tokens if t in para_tokens]
    lexical = len(matched_terms) / len(query_tokens) if query_tokens else 0.0

    q_vec = _embed(engine, query_tokens)
    p_vec = _embed(engine, list(para_tokens))
    semantic = (
        float(np.dot(q_vec, p_vec))
        if q_vec is not None and q_vec.size and p_vec is not None and p_vec.size
        else 0.0
    )
    semantic = max(0.0, semantic)
    combined = semantic_weight * semantic + (1.0 - semantic_weight) * lexical
    return round(combined, 4), round(semantic, 4), round(lexical, 4), matched_terms


def cite_document(
    engine: EmbeddingEngine,
    doc_id: str,
    text: str,
    query: str,
    max_citations: int = 2,
) -> list[ParagraphCitation]:
    """Return the top 1 to 2 evidence paragraphs of a document for a query, with stable citation IDs."""
    paragraphs = split_into_paragraphs(doc_id, text)
    scored: list[ParagraphCitation] = []
    for p in paragraphs:
        combined, semantic, lexical, matched = score_paragraph(engine, query, p.text)
        cues = detect_negation_cues(p.text)
        scored.append(
            ParagraphCitation(
                citation_id=p.citation_id,
                doc_id=p.doc_id,
                paragraph_index=p.paragraph_index,
                text=p.text,
                segmentation=p.segmentation,
                char_start=p.char_start,
                char_end=p.char_end,
                score=combined,
                semantic_score=semantic,
                lexical_overlap=lexical,
                matched_terms=matched,
                evidence_type=EVIDENCE_NEGATION if cues else EVIDENCE_RISK,
                negation_cues=cues,
                text_sha256=hashlib.sha256(p.text.encode("utf-8")).hexdigest(),
            )
        )
    scored.sort(key=lambda c: (-c.score, c.paragraph_index))
    return scored[: max(1, min(2, int(max_citations)))]


def document_text(meta: dict[str, Any]) -> str:
    """Full body text of an indexed document, falling back to the stored snippet."""
    return str(meta.get("contents") or meta.get("snippet") or "")


def cite_hits(
    engine: EmbeddingEngine,
    hits: list[Any],
    query: str,
    max_citations: int = 2,
) -> dict[str, list[ParagraphCitation]]:
    """Map each hit's doc_id to its top cited paragraphs."""
    by_id = {str(m.get("id")): m for m in engine.metadata}
    out: dict[str, list[ParagraphCitation]] = {}
    for hit in hits:
        doc_id = str(getattr(hit, "doc_id", hit))
        meta = by_id.get(doc_id, {})
        out[doc_id] = cite_document(engine, doc_id, document_text(meta), query, max_citations=max_citations)
    return out


def highlight_terms(text: str, terms: list[str]) -> str:
    """Wrap matched query terms in markdown bold for display (case-insensitive, whole words)."""
    if not terms:
        return text
    pattern = re.compile(
        r"\b(" + "|".join(re.escape(t) for t in sorted(set(terms), key=len, reverse=True)) + r")\b",
        re.IGNORECASE,
    )
    return pattern.sub(lambda m: f"**{m.group(0)}**", text)
