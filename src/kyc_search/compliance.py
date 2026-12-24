"""Deterministic, explainable KYC + EU AI Act regulatory risk traffic light (no LLM, pure numpy)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any

from kyc_search.citations import (
    EVIDENCE_NEGATION,
    ParagraphCitation,
    cite_document,
    detect_negation_cues,
    document_text,
    split_into_paragraphs,
)
from kyc_search.preprocessing import tokenize

RED = "RED"
AMBER = "AMBER"
GREEN = "GREEN"

# Default cosine threshold above which a retrieved hit counts as strong semantic evidence.
DEFAULT_STRONG_SCORE = 0.99
# How many top-ranked documents (across the whole index) are screened for acquittal/negation cues.
DEFAULT_NEGATION_SCAN_DEPTH = 25

# KYC/AML typology rules. Severity reflects typical corporate KYC/AML escalation weight.
TYPOLOGY_RULES: dict[str, dict[str, Any]] = {
    "sanctions_ofac": {
        "label": "Sanctions evasion (OFAC / export controls)",
        "severity": "critical",
        "keywords": ("sanctions", "sanction", "ofac", "embargo", "ieepa", "export", "iran", "dual", "restricted"),
        "topics": ("National Security", "Export Control"),
    },
    "money_laundering": {
        "label": "Money laundering (AML)",
        "severity": "high",
        "keywords": ("laundering", "launder", "aml", "shell", "offshore", "structuring", "nominee"),
        "topics": ("Money Laundering",),
    },
    "fcpa_bribery": {
        "label": "Bribery and foreign corruption (FCPA)",
        "severity": "high",
        "keywords": ("bribery", "bribe", "bribes", "fcpa", "kickbacks", "corruption", "corrupt"),
        "topics": ("Foreign Corruption", "Public Corruption"),
    },
    "wire_securities_fraud": {
        "label": "Wire and securities fraud",
        "severity": "elevated",
        "keywords": ("securities", "ponzi", "insider", "investors", "fraud"),
        "topics": ("Securities, Commodities, & Investment Fraud",),
    },
}

SEVERITY_ORDER = {"critical": 3, "high": 2, "elevated": 1, "none": 0}


@dataclass
class RuleReason:
    """One fired deterministic rule with its effect on the traffic light."""

    rule_id: str
    layer: str  # "KYC/AML" or "Data quality"
    effect: str  # e.g. "RED", "AMBER", "GREEN", "DOWNGRADE", "INFO"
    reason: str


@dataclass
class TypologySignal:
    typology_id: str
    label: str
    severity: str
    query_keywords: list[str] = field(default_factory=list)
    hits_in_top_k: int = 0
    top_hit_topics_match: bool = False


@dataclass
class NegationFinding:
    doc_id: str
    title: str
    rank: int
    score: float
    citation_ids: list[str]
    cues: list[str]
    in_displayed_results: bool


@dataclass
class ComplianceAssessment:
    """Query-level KYC traffic light with structured reasons."""

    level: str
    base_level: str
    reasons: list[RuleReason]
    typologies: list[TypologySignal]
    top_score: float | None
    negation_findings: list[NegationFinding]
    downgraded: bool
    review_required: bool = True
    rules_version: str = "kyc-traffic-light-v1"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def detect_typologies(query: str, hits: list[Any], top_n: int = 5) -> list[TypologySignal]:
    """Detect KYC typologies from query keywords and DOJ topics of the top hits."""
    q_tokens = set(tokenize(query)) | {t for t in query.lower().replace("/", " ").split()}
    signals: list[TypologySignal] = []
    top_hits = hits[:top_n]
    for tid, rule in TYPOLOGY_RULES.items():
        kw = [k for k in rule["keywords"] if k in q_tokens]
        count = sum(1 for h in top_hits if any(t in h.topics for t in rule["topics"]))
        top_match = bool(hits) and any(t in hits[0].topics for t in rule["topics"])
        if kw or count > 0:
            signals.append(
                TypologySignal(
                    typology_id=tid,
                    label=rule["label"],
                    severity=rule["severity"],
                    query_keywords=kw,
                    hits_in_top_k=count,
                    top_hit_topics_match=top_match,
                )
            )
    signals.sort(key=lambda s: (-SEVERITY_ORDER[s.severity], -s.hits_in_top_k))
    return signals


def _scan_negation(
    engine: Any,
    query: str,
    displayed_ids: set[str],
    topic_filter: str | None,
    scan_depth: int,
) -> list[NegationFinding]:
    full = engine.search(query=query, top_k=max(scan_depth, len(displayed_ids)), topic_filter=topic_filter)
    findings: list[NegationFinding] = []
    by_id = {str(m.get("id")): m for m in engine.metadata}
    for hit in full.hits:
        meta = by_id.get(hit.doc_id, {})
        body = document_text(meta)
        title = str(meta.get("title", hit.title))
        doc_cues = detect_negation_cues(title + " " + body)
        if not (hit.negation_warning or doc_cues):
            continue
        cited: list[str] = []
        cues = list(doc_cues)
        for p in split_into_paragraphs(hit.doc_id, body):
            p_cues = detect_negation_cues(p.text)
            if p_cues:
                cited.append(p.citation_id)
                cues.extend(c for c in p_cues if c not in cues)
        if not cited:
            # Cue only in the title: cite the best evidence paragraph so the analyst has a span to open.
            cited = [c.citation_id for c in cite_document(engine, hit.doc_id, body, query, max_citations=1)]
        findings.append(
            NegationFinding(
                doc_id=hit.doc_id,
                title=title,
                rank=hit.rank,
                score=hit.score,
                citation_ids=cited,
                cues=cues,
                in_displayed_results=hit.doc_id in displayed_ids,
            )
        )
    return findings


def assess_kyc_risk(
    engine: Any,
    response: Any,
    citations_by_doc: dict[str, list[ParagraphCitation]] | None = None,
    topic_filter: str | None = None,
    strong_score: float = DEFAULT_STRONG_SCORE,
    scan_depth: int = DEFAULT_NEGATION_SCAN_DEPTH,
) -> ComplianceAssessment:
    """Apply deterministic KYC/AML rules to a search response and return RED / AMBER / GREEN.

    Rules (rules_version kyc-traffic-light-v1):
      KYC-R0  No hits or no in-vocabulary query tokens                          -> GREEN (nothing retrieved)
      KYC-R1  Top hit tagged with a critical/high typology, score >= threshold  -> RED
      KYC-R2  Top hit tagged with an elevated typology, score >= threshold     -> AMBER
      KYC-R3  Typology detected (query or hits) without R1/R2                  -> AMBER
      KYC-R4  Hits retrieved but no KYC typology detected                     -> AMBER
      KYC-R5  Top score below the strong-evidence threshold                   -> downgrade RED to AMBER
      KYC-N1  Acquittal/dismissal/negation cue in displayed results or in the
              top scan_depth ranked documents                                 -> review flag; downgrade RED to AMBER (never to GREEN)
      DQ-OOV  Out-of-vocabulary query tokens                                  -> INFO
    Human review is always required: the traffic light prioritizes review, it never clears a client.
    """
    hits = list(response.hits)
    reasons: list[RuleReason] = []
    citations_by_doc = citations_by_doc or {}

    if response.oov_tokens:
        reasons.append(
            RuleReason(
                "DQ-OOV",
                "Data quality",
                "INFO",
                f"Out-of-vocabulary tokens ignored by the embedding model: {', '.join(response.oov_tokens)}.",
            )
        )

    if not hits or not response.matched_tokens:
        reasons.append(
            RuleReason(
                "KYC-R0",
                "KYC/AML",
                GREEN,
                "No candidate adverse media retrieved (no in-vocabulary query tokens). "
                "This is not a clearance: deterministic sanctions-list screening still applies.",
            )
        )
        return ComplianceAssessment(
            level=GREEN,
            base_level=GREEN,
            reasons=reasons,
            typologies=[],
            top_score=None,
            negation_findings=[],
            downgraded=False,
        )

    typologies = detect_typologies(response.query, hits)
    top = hits[0]
    top_score = float(top.score)
    top_signal = next((s for s in typologies if s.top_hit_topics_match), None)

    if top_signal and top_signal.severity in ("critical", "high") and top_score >= strong_score:
        base = RED
        reasons.append(
            RuleReason(
                "KYC-R1",
                "KYC/AML",
                RED,
                f"Top hit {top.doc_id} is tagged '{top_signal.label}' ({top_signal.severity} severity) "
                f"with cosine similarity {top_score:.4f} >= {strong_score:.2f}.",
            )
        )
    elif top_signal and top_signal.severity == "elevated" and top_score >= strong_score:
        base = AMBER
        reasons.append(
            RuleReason(
                "KYC-R2",
                "KYC/AML",
                AMBER,
                f"Top hit {top.doc_id} is tagged '{top_signal.label}' (elevated severity) "
                f"with cosine similarity {top_score:.4f}; analyst review required.",
            )
        )
    elif typologies:
        base = AMBER
        labels = ", ".join(s.label for s in typologies)
        reasons.append(
            RuleReason(
                "KYC-R3",
                "KYC/AML",
                AMBER,
                f"Typology signal detected ({labels}) but the top hit is not a strong match for it.",
            )
        )
    else:
        base = AMBER
        reasons.append(
            RuleReason(
                "KYC-R4",
                "KYC/AML",
                AMBER,
                "Candidate articles retrieved, but neither the query nor the top hits map to a core KYC typology.",
            )
        )

    secondary = [s for s in typologies if s is not top_signal and s.hits_in_top_k > 0]
    if secondary:
        reasons.append(
            RuleReason(
                "KYC-R6",
                "KYC/AML",
                "INFO",
                "Overlapping typologies among the top hits: "
                + ", ".join(f"{s.label} ({s.hits_in_top_k})" for s in secondary)
                + ". Check which typology actually applies to the entity.",
            )
        )

    level = base
    if level == RED and top_score < strong_score:
        level = AMBER
        reasons.append(
            RuleReason("KYC-R5", "KYC/AML", "DOWNGRADE", f"Top score {top_score:.4f} below {strong_score:.2f}.")
        )

    # Negation evidence inside the cited paragraphs of displayed hits, plus a scan of the top ranked documents.
    displayed_ids = {h.doc_id for h in hits}
    findings = _scan_negation(engine, response.query, displayed_ids, topic_filter, scan_depth)
    known = {f.doc_id for f in findings}
    for h in hits:
        cited_neg = [c for c in citations_by_doc.get(h.doc_id, []) if c.evidence_type == EVIDENCE_NEGATION]
        if cited_neg and h.doc_id not in known:
            findings.append(
                NegationFinding(
                    doc_id=h.doc_id,
                    title=h.title,
                    rank=h.rank,
                    score=h.score,
                    citation_ids=[c.citation_id for c in cited_neg],
                    cues=sorted({cue for c in cited_neg for cue in c.negation_cues}),
                    in_displayed_results=True,
                )
            )

    downgraded = False
    if findings:
        detail = "; ".join(
            f"{f.doc_id} (rank {f.rank}, score {f.score:.4f}, cites {', '.join(f.citation_ids)}, "
            f"cues: {', '.join(f.cues)})"
            for f in findings
        )
        # Downgrade only RED to AMBER. Negation never produces GREEN: an acquittal cue is a review flag,
        # not evidence that the client is low risk.
        new_level = AMBER if level == RED else level
        downgraded = new_level != level
        reasons.append(
            RuleReason(
                "KYC-N1",
                "KYC/AML",
                "DOWNGRADE" if downgraded else "INFO",
                "Acquittal/dismissal/negation cue detected in semantically similar documents: "
                + detail
                + f". Traffic light {'downgraded from ' + level + ' to ' + new_level if downgraded else 'unchanged'}"
                + "; a high cosine score can describe an acquittal, so the analyst must verify legal disposition.",
            )
        )
        level = new_level

    return ComplianceAssessment(
        level=level,
        base_level=base,
        reasons=reasons,
        typologies=typologies,
        top_score=top_score,
        negation_findings=findings,
        downgraded=downgraded,
    )


# --------------------------------------------------------------------------------------
# EU AI Act (Regulation (EU) 2024/1689) governance control mapping
# --------------------------------------------------------------------------------------

EU_AI_ACT_DISCLAIMER = (
    "Self-assessment control mapping for an AI-assisted compliance screening prototype. "
    "It is not a conformity assessment, certification, or legal opinion. Whether obligations for "
    "high-risk systems formally apply depends on the system's intended purpose and classification."
)


def index_fingerprint(index_dir: str | Path) -> dict[str, Any]:
    """SHA-256 provenance of every file in the serving index directory plus a combined fingerprint."""
    root = Path(index_dir)
    files: dict[str, str] = {}
    for p in sorted(root.iterdir()):
        if p.is_file():
            files[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    combined = hashlib.sha256(
        json.dumps(files, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return {"index_sha256": combined, "files": files}


def query_fingerprint(query: str) -> str:
    """SHA-256 of the normalized (trimmed, whitespace-collapsed, lowercased) query string."""
    normalized = " ".join((query or "").split()).lower()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def eu_ai_act_controls(
    index_meta: dict[str, Any],
    index_sha256: str,
    eval_summary: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Structured EU AI Act control mapping with the concrete implementation in this repository."""
    cfg = index_meta.get("config", {})
    cfg_txt = (
        f"vectorSize={cfg.get('vector_size')}, windowSize={cfg.get('window_size')}, "
        f"minCount={cfg.get('min_count')}, maxIter={cfg.get('max_iter')}"
    )
    n_docs = index_meta.get("num_documents", "n/a")
    ev = eval_summary or {}
    latency = (
        f"p50 {ev.get('p50_latency_ms')} ms, p95 {ev.get('p95_latency_ms')} ms"
        if ev
        else "see results/eval_summary.json"
    )
    return [
        {
            "article": "Art. 9",
            "title": "Risk management system",
            "control_objective": "Identify, evaluate and mitigate reasonably foreseeable risks across the lifecycle.",
            "implementation": [
                "Failure modes documented from the eval run: negation blindness (acquitted executive, doj_sample_0117), overlapping typologies, off-topic lexical overlap, out-of-vocabulary tokens.",
                "Deterministic mitigations: paragraph-level acquittal/negation flags, KYC-N1 downgrade rule, typology overlap notice (KYC-R6), OOV token disclosure (DQ-OOV).",
                "7 Word2Vec hyperparameter trials recorded to justify the served model configuration.",
            ],
            "evidence": ["results/eval_summary.md", "results/w2v_hyperparameter_trials.md", "src/kyc_search/compliance.py"],
            "status": "Implemented in prototype",
        },
        {
            "article": "Art. 10",
            "title": "Data and data governance",
            "control_objective": "Relevant, representative, documented training and testing data.",
            "implementation": [
                f"Corpus scope: public U.S. DOJ press releases. Live demo serves a committed {n_docs}-document DOJ-format sample index.",
                "Full study: 12,830 deduplicated DOJ press releases (2009-2018) in the PySpark notebook; its metrics are reported separately.",
                "Limitations: press releases are allegations or outcomes as published by DOJ, English only, and are not a substitute for OFAC, EU or UN sanctions lists or beneficial-ownership registries.",
                "Deduplication and empty-record filtering statistics stored in index metadata.",
            ],
            "evidence": ["data/sample_index/index_meta.json", "kyc_adverse_media_search.ipynb"],
            "status": "Documented",
        },
        {
            "article": "Art. 12",
            "title": "Record-keeping (logging)",
            "control_objective": "Automatic recording of events to ensure traceability.",
            "implementation": [
                f"SHA-256 fingerprint of the active index: {index_sha256}.",
                "SHA-256 fingerprint of every normalized query string.",
                "Audit record per analyst decision: audit_id, UTC and Europe/Madrid timestamps, cited paragraph IDs, KYC traffic light, EU AI Act controls, disposition and rationale.",
                "Session audit log exportable as JSON and CSV. Note: session logs live in browser session memory until exported.",
            ],
            "evidence": ["src/kyc_search/audit.py", "Audit Trail tab"],
            "status": "Implemented in prototype",
        },
        {
            "article": "Art. 13",
            "title": "Transparency and provision of information",
            "control_objective": "Enable users to interpret outputs and use them appropriately.",
            "implementation": [
                "Visible cosine similarity per hit and paragraph citation score (semantic + lexical overlap).",
                "Exact paragraph citations with stable IDs (doc_id#P01) and character offsets.",
                f"Model configuration displayed: {cfg_txt}.",
                f"Measured retrieval latency on the sample benchmark: {latency}; infra cost $0.00 per query on free-tier CPU.",
                "Labeling disclosure: notebook metrics use keyword-substring relevance, not human adjudication.",
            ],
            "evidence": ["Semantic Search & Citations tab", "Evaluation & Failure Modes tab"],
            "status": "Implemented in prototype",
        },
        {
            "article": "Art. 14",
            "title": "Human oversight",
            "control_objective": "Enable natural persons to oversee the system and decide not to use its output.",
            "implementation": [
                "Mandatory analyst sign-off: a disposition (Escalate EDD, Clear / False Positive, Request Ownership Docs) plus a rationale note is required before a decision is logged.",
                "Persistent human-review banner; the traffic light prioritizes review and never clears a client automatically.",
                "Analysts can override any system suggestion by choosing a different disposition.",
            ],
            "evidence": ["src/kyc_search/audit.py", "Semantic Search & Citations tab"],
            "status": "Implemented in prototype",
        },
    ]


EU_AI_ACT_CONTROL_IDS: tuple[str, ...] = (
    "Art. 9 Risk management",
    "Art. 10 Data governance",
    "Art. 12 Record-keeping",
    "Art. 13 Transparency",
    "Art. 14 Human oversight",
)
