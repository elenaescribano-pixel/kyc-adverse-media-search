"""Runnable evaluation harness comparing keyword relevance vs DOJ topic metadata labels."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from kyc_search.search import KYCAdverseMediaSearchEngine, NEGATION_CUES


EVAL_BENCHMARK: dict[str, dict[str, Any]] = {
    "Money Laundering": {
        "query": "money laundering shell companies wire transfers offshore accounts",
        "keywords": ["laundering", "shell compan", "structuring"],
        "topics": ["Financial Fraud", "Asset Forfeiture", "Money Laundering"],
    },
    "Sanctions Evasion": {
        "query": "sanctions evasion export iran embargo ofac dual use",
        "keywords": ["sanction", "embargo", "export control", "ofac"],
        "topics": ["National Security", "Export Control"],
    },
    "Bribery & FCPA": {
        "query": "bribery foreign officials corruption kickbacks fcpa",
        "keywords": ["brib", "corrupt", "kickback", "fcpa"],
        "topics": ["Foreign Corruption", "Public Corruption"],
    },
    "Wire & Securities Fraud": {
        "query": "securities fraud wire fraud insider trading ponzi investors",
        "keywords": ["securities fraud", "insider trading", "ponzi", "wire fraud"],
        "topics": ["Securities, Commodities, & Investment Fraud", "Consumer Protection"],
    },
}


def is_keyword_relevant(doc: dict[str, Any], keywords: list[str]) -> bool:
    """Return True if any risk keyword appears in the document body."""
    body = (doc.get("contents") or doc.get("snippet") or "").lower()
    return any(kw.lower() in body for kw in keywords)


def is_topic_relevant(doc: dict[str, Any], target_topics: list[str]) -> bool:
    """Return True if document DOJ topics metadata overlaps with target_topics."""
    doc_topics = {str(t).lower() for t in (doc.get("topics") or [])}
    return any(t.lower() in doc_topics for t in target_topics)


def precision_at_k(relevances: list[bool], k: int) -> float:
    if k <= 0:
        return 0.0
    window = relevances[:k]
    return sum(1 for r in window if r) / k


def recall_at_k(relevances: list[bool], total_relevant: int, k: int) -> float:
    if total_relevant <= 0 or k <= 0:
        return 0.0
    window = relevances[:k]
    return sum(1 for r in window if r) / total_relevant


def reciprocal_rank(relevances: list[bool]) -> float:
    for idx, rel in enumerate(relevances, start=1):
        if rel:
            return 1.0 / idx
    return 0.0


def ndcg_at_k(relevances: list[bool], total_relevant: int, k: int) -> float:
    if k <= 0 or total_relevant <= 0:
        return 0.0
    dcg = sum((1.0 / math.log2(i + 2)) for i, rel in enumerate(relevances[:k]) if rel)
    ideal_hits = min(k, total_relevant)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_index_summary(
    engine: KYCAdverseMediaSearchEngine,
    documents: list[dict[str, Any]],
    k: int = 10,
    latency_repeats: int = 15,
) -> dict[str, Any]:
    """Compute per-typology and macro-average retrieval metrics plus latency and failure modes."""
    doc_by_id = {str(d["id"]): d for d in documents}
    per_typology: list[dict[str, Any]] = []
    latencies_ms: list[float] = []
    failure_examples: list[dict[str, Any]] = []

    for typology, spec in EVAL_BENCHMARK.items():
        query = spec["query"]
        keywords = spec["keywords"]
        target_topics = spec["topics"]

        resp = None
        for _ in range(latency_repeats):
            resp = engine.search(query, top_k=k)
            latencies_ms.append(resp.latency_ms)
        assert resp is not None

        hit_docs = [doc_by_id.get(h.doc_id, {}) for h in resp.hits]
        kw_rels = [is_keyword_relevant(d, keywords) for d in hit_docs]
        topic_rels = [is_topic_relevant(d, target_topics) for d in hit_docs]

        total_kw_rel = sum(1 for d in documents if is_keyword_relevant(d, keywords))
        total_topic_rel = sum(1 for d in documents if is_topic_relevant(d, target_topics))
        n_docs = max(len(documents), 1)

        kw_baseline = total_kw_rel / n_docs
        topic_baseline = total_topic_rel / n_docs

        p_kw = precision_at_k(kw_rels, k)
        p_topic = precision_at_k(topic_rels, k)
        r_topic = recall_at_k(topic_rels, total_topic_rel, k)
        mrr_topic = reciprocal_rank(topic_rels)
        ndcg_topic = ndcg_at_k(topic_rels, total_topic_rel, k)
        lift_kw = (p_kw / kw_baseline) if kw_baseline > 0 else 0.0
        lift_topic = (p_topic / topic_baseline) if topic_baseline > 0 else 0.0

        per_typology.append(
            {
                "typology": typology,
                "query": query,
                "k": k,
                "precision_at_k_keyword": round(p_kw, 4),
                "keyword_baseline": round(kw_baseline, 4),
                "lift_keyword": round(lift_kw, 2),
                "precision_at_k_topic": round(p_topic, 4),
                "topic_baseline": round(topic_baseline, 4),
                "lift_topic": round(lift_topic, 2),
                "recall_at_k_topic": round(r_topic, 4),
                "mrr_topic": round(mrr_topic, 4),
                "ndcg_at_k_topic": round(ndcg_topic, 4),
                "total_topic_relevant_in_corpus": total_topic_rel,
            }
        )

        # Also inspect extended top-25 window for concrete failure-mode diagnostics
        diag_resp = engine.search(query, top_k=min(25, len(documents)))
        diag_docs = [doc_by_id.get(h.doc_id, {}) for h in diag_resp.hits]
        diag_kw = [is_keyword_relevant(d, keywords) for d in diag_docs]
        diag_topic = [is_topic_relevant(d, target_topics) for d in diag_docs]

        for hit, doc, kw_ok, topic_ok in zip(diag_resp.hits, diag_docs, diag_kw, diag_topic):
            body_l = (doc.get("contents") or "").lower()
            if any(cue in body_l for cue in NEGATION_CUES):
                failure_examples.append(
                    {
                        "failure_mode": "Negation blindness (bag-of-words average)",
                        "typology_query": typology,
                        "rank": hit.rank,
                        "score": hit.score,
                        "doc_id": hit.doc_id,
                        "title": hit.title,
                        "topics": hit.topics,
                        "explanation": "Article contains acquittal/negation language yet ranks high because Word2Vec averages token embeddings without syntax.",
                    }
                )
            elif kw_ok and not topic_ok:
                failure_examples.append(
                    {
                        "failure_mode": "Overlapping typology / keyword-topic mismatch",
                        "typology_query": typology,
                        "rank": hit.rank,
                        "score": hit.score,
                        "doc_id": hit.doc_id,
                        "title": hit.title,
                        "topics": hit.topics,
                        "explanation": "Article matches risk keywords in body text, but its primary DOJ topic belongs to a different category.",
                    }
                )
            elif not kw_ok and not topic_ok:
                failure_examples.append(
                    {
                        "failure_mode": "Off-topic false positive",
                        "typology_query": typology,
                        "rank": hit.rank,
                        "score": hit.score,
                        "doc_id": hit.doc_id,
                        "title": hit.title,
                        "topics": hit.topics,
                        "explanation": "Retrieved via shared legal/corporate vocabulary without matching either risk keywords or target DOJ topics.",
                    }
                )

    p50_ms = float(np.percentile(latencies_ms, 50)) if latencies_ms else 0.0
    p95_ms = float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0

    hourly_container_usd = 0.05
    queries_per_hour_at_p50 = 3_600_000.0 / max(p50_ms, 0.01)
    marginal_infra_usd_per_1m_queries = round((hourly_container_usd / queries_per_hour_at_p50) * 1_000_000.0, 4)

    seen_fail: set[tuple[str, str]] = set()
    unique_failures: list[dict[str, Any]] = []
    for fx in failure_examples:
        key = (fx["failure_mode"], fx["doc_id"])
        if key not in seen_fail:
            seen_fail.add(key)
            unique_failures.append(fx)

    def _mean(field: str) -> float:
        return round(sum(r[field] for r in per_typology) / max(len(per_typology), 1), 4)

    return {
        "k": k,
        "num_documents": len(documents),
        "mean_precision_at_k_keyword": _mean("precision_at_k_keyword"),
        "mean_precision_at_k_topic": _mean("precision_at_k_topic"),
        "mean_recall_at_k_topic": _mean("recall_at_k_topic"),
        "mean_mrr_topic": _mean("mrr_topic"),
        "mean_ndcg_at_k_topic": _mean("ndcg_at_k_topic"),
        "p50_latency_ms": round(p50_ms, 4),
        "p95_latency_ms": round(p95_ms, 4),
        "unit_economics": {
            "serving_stack": "Pure numpy L2-normalized dot product (no Spark, no JVM, no LLM API call per query)",
            "free_tier_cost_per_query_usd": 0.0,
            "dedicated_cpu_container_assumption_usd_per_hour": hourly_container_usd,
            "estimated_marginal_compute_usd_per_1m_queries": marginal_infra_usd_per_1m_queries,
        },
        "per_typology": per_typology,
        "failure_modes": unique_failures[:8],
    }


def save_eval_reports(
    summary: dict[str, Any],
    corpus_label: str,
    json_out: str | Path,
    md_out: str | Path,
) -> None:
    """Write evaluation metrics and failure-mode breakdown to JSON and Markdown."""
    json_path = Path(json_out)
    md_path = Path(md_out)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {"corpus_label": corpus_label, **summary}
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    k = summary["k"]
    ue = summary["unit_economics"]
    bt = "`"
    lines = [
        "# Retrieval Evaluation Summary",
        "",
        f"- **Corpus evaluated:** {corpus_label} ({summary['num_documents']} deduplicated documents)",
        f"- **Cutoff:** {bt}K = {k}{bt}",
        f"- **Labeling transparency:** Reports BOTH keyword-substring relevance (matching the original notebook protocol) and DOJ {bt}topics{bt} metadata relevance side by side so metric inflation from keyword overlap is explicit.",
        f"- **Measured query latency:** p50 = {bt}{summary['p50_latency_ms']} ms{bt}, p95 = {bt}{summary['p95_latency_ms']} ms{bt}",
        f"- **Infra cost per query:** {bt}$0.00{bt} on free-tier CPU hosting (Streamlit Community Cloud / HF Spaces); estimated {bt}${ue['estimated_marginal_compute_usd_per_1m_queries']}{bt} per 1M queries on a {bt}${ue['dedicated_cpu_container_assumption_usd_per_hour']}/hr{bt} dedicated CPU container (zero external LLM API calls at retrieval time).",
        "",
        "## Per-Typology Retrieval Metrics",
        "",
        f"| KYC Typology | P@{k} (Keyword) | Lift (KW) | P@{k} (DOJ Topic) | Lift (Topic) | R@{k} (Topic) | MRR (Topic) | nDCG@{k} (Topic) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary["per_typology"]:
        lines.append(
            f"| **{r['typology']}** | {r['precision_at_k_keyword']:.3f} | {r['lift_keyword']:.2f}x "
            f"| {r['precision_at_k_topic']:.3f} | {r['lift_topic']:.2f}x "
            f"| {r['recall_at_k_topic']:.3f} | {r['mrr_topic']:.3f} | {r['ndcg_at_k_topic']:.3f} |"
        )

    lines.extend(
        [
            f"| **Macro Average** | **{summary['mean_precision_at_k_keyword']:.3f}** | - "
            f"| **{summary['mean_precision_at_k_topic']:.3f}** | - "
            f"| **{summary['mean_recall_at_k_topic']:.3f}** | **{summary['mean_mrr_topic']:.3f}** | **{summary['mean_ndcg_at_k_topic']:.3f}** |",
            "",
            "## Observed Failure Modes (Real Examples from Eval Run)",
            "",
            "| Failure Mode | Query Typology | Rank | Score | Document Title | DOJ Topics | Diagnosis |",
            "|---|---|---:|---:|---|---|---|",
        ]
    )
    if summary["failure_modes"]:
        for fx in summary["failure_modes"]:
            topics_str = ", ".join(fx["topics"]) if fx["topics"] else "None"
            lines.append(
                f"| {fx['failure_mode']} | {fx['typology_query']} | {fx['rank']} | {fx['score']:.4f} "
                f"| {fx['title']} | {topics_str} | {fx['explanation']} |"
            )
    else:
        lines.append("| None observed in top-K | - | - | - | - | - | - |")

    lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")
