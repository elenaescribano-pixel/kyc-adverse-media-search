"""Streamlit UI: KYC & EU AI Act Compliance Auditor (pure numpy inference, zero Spark/Java overhead)."""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import pandas as pd
import streamlit as st

from kyc_search.audit import DISPOSITIONS, MIN_RATIONALE_CHARS, AuditLogger, AuditValidationError
from kyc_search.citations import EVIDENCE_NEGATION, cite_document, cite_hits, document_text, highlight_terms
from kyc_search.compliance import (
    EU_AI_ACT_DISCLAIMER,
    assess_kyc_risk,
    eu_ai_act_controls,
    index_fingerprint,
    query_fingerprint,
)
from kyc_search.search import KYCAdverseMediaSearchEngine, TYPOLOGY_PRESETS

DEFAULT_INDEX_DIR = ROOT / "data" / "sample_index"
RESULTS_DIR = ROOT / "results"

LIGHT_STYLE = {
    "RED": ("#b3261e", "High KYC risk signal: escalation review"),
    "AMBER": ("#b26a00", "Review required before any disposition"),
    "GREEN": ("#1e7d32", "No candidate adverse media retrieved (not a clearance)"),
}


@st.cache_resource
def load_engine(index_dir: str = str(DEFAULT_INDEX_DIR)) -> KYCAdverseMediaSearchEngine:
    """Load precomputed numpy vectors and JSON metadata once per process."""
    return KYCAdverseMediaSearchEngine.from_index_dir(index_dir)


@st.cache_data
def load_index_fingerprint(index_dir: str = str(DEFAULT_INDEX_DIR)) -> dict:
    return index_fingerprint(index_dir)


def load_json_if_exists(path: Path) -> dict | None:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def render_traffic_light(assessment) -> None:
    color, label = LIGHT_STYLE[assessment.level]
    downgrade = (
        f" &nbsp;|&nbsp; downgraded from {assessment.base_level} by negation rule KYC-N1"
        if assessment.downgraded
        else ""
    )
    st.markdown(
        f"""
<div style="border-left: 10px solid {color}; background: {color}14; padding: 12px 16px; border-radius: 8px; margin: 6px 0 10px 0;">
  <div style="font-size: 0.85rem; letter-spacing: 0.04em; color: #555;">KYC + EU AI ACT REGULATORY RISK TRAFFIC LIGHT (deterministic rules, no LLM)</div>
  <div style="font-size: 1.6rem; font-weight: 700; color: {color};">{assessment.level}</div>
  <div style="font-size: 0.95rem;">{label}{downgrade}</div>
</div>
""",
        unsafe_allow_html=True,
    )
    with st.expander("Why this level? Deterministic rule trace", expanded=True):
        st.dataframe(
            pd.DataFrame(
                [
                    {"rule_id": r.rule_id, "layer": r.layer, "effect": r.effect, "reason": r.reason}
                    for r in assessment.reasons
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )


def main() -> None:
    st.set_page_config(
        page_title="KYC & EU AI Act Compliance Auditor",
        page_icon="🛡️",
        layout="wide",
    )

    st.title("KYC & EU AI Act Compliance Auditor")
    st.caption(
        "Auditable, human-in-the-loop adverse media screening over DOJ-format financial-crime press releases: "
        "paragraph-level citations, deterministic KYC + EU AI Act traffic light, and exportable SHA-256 audit trail "
        "(pure numpy inference, zero Spark/Java runtime dependency)."
    )

    st.warning(
        "**Human Compliance Review Required:** Semantic retrieval surfaces candidate adverse media only. "
        "Compliance analysts must verify beneficial ownership and entity identity, inspect acquittals or negation cues, "
        "and run deterministic sanctions list screening before assigning any KYC risk rating."
    )

    if not DEFAULT_INDEX_DIR.exists():
        st.error(
            f"Prebuilt index not found at {DEFAULT_INDEX_DIR}. "
            "Run PYTHONPATH=src python scripts/run_pipeline.py to build it."
        )
        return

    engine = load_engine()
    meta = engine.index_meta
    fingerprint = load_index_fingerprint()
    index_sha = fingerprint["index_sha256"]

    if "audit_logger" not in st.session_state:
        st.session_state["audit_logger"] = AuditLogger(index_sha)
    logger: AuditLogger = st.session_state["audit_logger"]

    with st.sidebar:
        st.header("Search Controls")
        preset_choice = st.selectbox(
            "KYC Risk Typology Preset",
            options=["Custom Query"] + list(TYPOLOGY_PRESETS.keys()),
            index=1,
        )
        default_query = (
            TYPOLOGY_PRESETS[preset_choice]
            if preset_choice in TYPOLOGY_PRESETS
            else "money laundering shell companies wire transfers"
        )
        query = st.text_area("Search Query", value=default_query, height=90, key=f"query::{preset_choice}")
        top_k = st.slider("Top-N Results", min_value=5, max_value=30, value=10, step=5)
        topics = ["All Topics"] + engine.available_topics()
        selected_topic = st.selectbox("Filter by DOJ Topic", options=topics, index=0)

        st.divider()
        st.subheader("Index Metadata")
        st.write(f"- **Indexed documents:** {meta.get('num_documents', len(engine.metadata))}")
        st.write(f"- **Vocabulary size:** {meta.get('vocab_size', len(engine.vocab))}")
        st.write(f"- **Training backend:** {meta.get('backend', 'numpy')}")
        cfg = meta.get("config", {})
        if cfg:
            st.write(
                f"- **Word2Vec config:** vectorSize={cfg.get('vector_size')}, "
                f"windowSize={cfg.get('window_size')}, minCount={cfg.get('min_count')}, "
                f"maxIter={cfg.get('max_iter')}"
            )
        st.write(f"- **Index SHA-256:** `{index_sha[:16]}...`")
        st.write(f"- **Audit records in session:** {len(logger)}")
        st.caption(
            "Note: This live demo serves the committed 120-document DOJ-format sample index. "
            "To index the full 12,830-article Kaggle dataset locally, see the README."
        )

    tab_search, tab_gov, tab_audit, tab_evals, tab_ablation = st.tabs(
        [
            "Semantic Search & Citations",
            "EU AI Act Governance",
            "Audit Trail",
            "Evaluation & Failure Modes",
            "Word2Vec Hyperparameter Trials",
        ]
    )

    resp = engine.search(query=query, top_k=top_k, topic_filter=selected_topic)
    citations_by_doc = cite_hits(engine, resp.hits, query, max_citations=2)
    assessment = assess_kyc_risk(engine, resp, citations_by_doc, topic_filter=selected_topic)
    displayed_ids = {h.doc_id for h in resp.hits}

    with tab_search:
        render_traffic_light(assessment)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Results Returned", len(resp.hits))
        c2.metric("Query Latency", f"{resp.latency_ms:.3f} ms")
        c3.metric("Matched Vocab Tokens", len(resp.matched_tokens))
        c4.metric("Infra Cost / Query", "$0.00 (CPU)")

        if resp.oov_tokens:
            st.info(f"Out-of-vocabulary tokens ignored: {', '.join(resp.oov_tokens)}")

        outside = [f for f in assessment.negation_findings if f.doc_id not in displayed_ids]
        inside = [f for f in assessment.negation_findings if f.doc_id in displayed_ids]
        if assessment.negation_findings:
            lines = []
            for f in inside + outside:
                where = "in displayed results" if f.doc_id in displayed_ids else "outside Top-N, raise Top-N to inspect"
                cites_txt = ", ".join(f.cues and f.citation_ids or f.citation_ids)
                lines.append(
                    f"- **{f.doc_id}** (rank {f.rank}, score {f.score:.4f}, {where}): {f.title}. "
                    f"Cited paragraph(s): {cites_txt}. Cues: {', '.join(f.cues)}."
                )
            st.error(
                "**Acquittal / Dismissal / Negation Warning:** semantically similar documents contain "
                "acquittal or dismissal wording, so a high similarity score does not prove adverse conduct.\n\n"
                + "\n".join(lines)
            )
            by_id = {str(m.get("id")): m for m in engine.metadata}
            for f in outside:
                cites = cite_document(engine, f.doc_id, document_text(by_id.get(f.doc_id, {})), query, max_citations=2)
                with st.expander(f"Negation evidence: {f.doc_id} | {f.title}", expanded=False):
                    for c in cites:
                        tag = "ACQUITTAL / NEGATION" if c.evidence_type == EVIDENCE_NEGATION else "RISK EVIDENCE"
                        st.markdown(
                            f"`{c.citation_id}` | **{tag}** | citation score {c.score:.4f} "
                            f"(semantic {c.semantic_score:.4f}, lexical overlap {c.lexical_overlap:.2f})"
                        )
                        st.markdown("> " + highlight_terms(c.text, c.matched_terms))

        if not resp.hits:
            st.info("No matching articles found for the current query and topic filter.")
        else:
            for hit in resp.hits:
                header = f"#{hit.rank} | Score: {hit.score:.4f} | {hit.title}"
                with st.expander(header, expanded=(hit.rank <= 3)):
                    meta_line = f"**Date:** {hit.date or 'N/A'}  |  **DOJ Topics:** {', '.join(hit.topics) or 'None'}"
                    st.markdown(meta_line)
                    if hit.negation_warning:
                        st.error(
                            "Negation / Acquittal Cue Detected: Article contains acquittal or dismissal wording. "
                            "Verify legal disposition before flagging as adverse media."
                        )
                    st.markdown("**Verifiable paragraph citations**")
                    for c in citations_by_doc.get(hit.doc_id, []):
                        if c.evidence_type == EVIDENCE_NEGATION:
                            st.markdown(
                                f"`{c.citation_id}` | :red[**ACQUITTAL / NEGATION CUE**: {', '.join(c.negation_cues)}] | "
                                f"citation score {c.score:.4f} (semantic {c.semantic_score:.4f}, "
                                f"lexical overlap {c.lexical_overlap:.2f}) | chars {c.char_start}-{c.char_end}"
                            )
                        else:
                            st.markdown(
                                f"`{c.citation_id}` | :green[**RISK EVIDENCE**] | citation score {c.score:.4f} "
                                f"(semantic {c.semantic_score:.4f}, lexical overlap {c.lexical_overlap:.2f}) | "
                                f"chars {c.char_start}-{c.char_end}"
                            )
                        st.markdown("> " + highlight_terms(c.text, c.matched_terms))
                        if c.matched_terms:
                            st.caption("Matched query terms: " + ", ".join(c.matched_terms))
                    st.caption("Article excerpt (as indexed): " + hit.snippet)
                    if hit.url:
                        st.caption(f"Reference ID: {hit.doc_id} | Source: {hit.url}")

        st.divider()
        st.subheader("Log Analyst Decision to Audit Trail")
        st.caption(
            "Mandatory human sign-off (EU AI Act Art. 14): choose a disposition and write a rationale. "
            "The record stores the query and index SHA-256 fingerprints, cited paragraphs and the traffic light."
        )
        cited_options: list[str] = []
        for h in resp.hits:
            cited_options.extend(c.citation_id for c in citations_by_doc.get(h.doc_id, []))
        for f in assessment.negation_findings:
            cited_options.extend(cid for cid in f.citation_ids if cid not in cited_options)
        # Preselect the top hit citations plus any acquittal/negation evidence citations.
        negation_cited = [cid for f in assessment.negation_findings for cid in f.citation_ids]
        default_cited = list(dict.fromkeys(cited_options[:2] + negation_cited))

        with st.form("audit_form", clear_on_submit=False):
            f1, f2 = st.columns(2)
            analyst_id = f1.text_input("Analyst ID", value="analyst-session")
            disposition = f2.selectbox("Analyst Disposition", options=list(DISPOSITIONS), index=0)
            cited_selected = st.multiselect(
                "Cited paragraph IDs supporting the decision",
                options=cited_options,
                default=default_cited,
            )
            rationale = st.text_area(
                f"Rationale note (required, at least {MIN_RATIONALE_CHARS} characters)",
                placeholder="Example: Top hits describe charged money laundering schemes; nearby acquittal doj_sample_0117 reviewed.",
                height=80,
            )
            submitted = st.form_submit_button("Log decision to Audit Trail")
        if submitted:
            try:
                record = logger.log(
                    query=query,
                    top_cited_paragraph_ids=cited_selected,
                    kyc_traffic_light=assessment.level,
                    kyc_base_level=assessment.base_level,
                    rules_fired=[r.rule_id for r in assessment.reasons],
                    analyst_disposition=disposition,
                    rationale_note=rationale,
                    analyst_id=analyst_id,
                    topic_filter=selected_topic,
                    top_k=top_k,
                    rules_version=assessment.rules_version,
                )
                st.success(
                    f"Logged {record.audit_id} at {record.timestamp_madrid} (Europe/Madrid). "
                    "Open the Audit Trail tab to export JSON or CSV."
                )
            except AuditValidationError as exc:
                st.error(str(exc))

    with tab_gov:
        st.subheader("EU AI Act (Regulation (EU) 2024/1689) Governance Matrix")
        st.info(EU_AI_ACT_DISCLAIMER)
        controls = eu_ai_act_controls(meta, index_sha, load_json_if_exists(RESULTS_DIR / "eval_summary.json"))
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Article": c["article"],
                        "Control": c["title"],
                        "Objective": c["control_objective"],
                        "Status": c["status"],
                    }
                    for c in controls
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )
        for c in controls:
            with st.expander(f"{c['article']} | {c['title']} | {c['status']}", expanded=True):
                st.markdown(f"**Objective:** {c['control_objective']}")
                for item in c["implementation"]:
                    st.markdown(f"- {item}")
                st.caption("Evidence: " + ", ".join(c["evidence"]))

        st.subheader("Index Provenance (SHA-256)")
        st.write(f"**Combined index fingerprint:** `{index_sha}`")
        st.write(f"**Current query fingerprint:** `{query_fingerprint(query)}`")
        st.dataframe(
            pd.DataFrame([{"file": k, "sha256": v} for k, v in fingerprint["files"].items()]),
            use_container_width=True,
            hide_index=True,
        )
        st.caption(
            "Provenance covers the committed serving index in data/sample_index/. "
            "Any change to vectors, vocabulary or metadata changes the fingerprint stored in each audit record."
        )

    with tab_audit:
        st.subheader("Session Audit Trail")
        st.caption(
            "Append-only in the browser session until exported. Each record carries a SHA-256 hash of its own content "
            "so later edits are detectable."
        )
        if len(logger) == 0:
            st.info("No analyst decisions logged yet. Use the form in the Semantic Search & Citations tab.")
        else:
            rows = []
            for r in logger.records:
                rows.append(
                    {
                        "audit_id": r.audit_id,
                        "timestamp_utc": r.timestamp_utc,
                        "timestamp_madrid": r.timestamp_madrid,
                        "analyst_id": r.analyst_id,
                        "query": r.query,
                        "traffic_light": r.kyc_traffic_light,
                        "disposition": r.analyst_disposition,
                        "cited_paragraphs": ", ".join(r.top_cited_paragraph_ids),
                        "rationale": r.rationale_note,
                        "record_sha256": r.record_sha256[:16] + "...",
                    }
                )
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
            st.write(
                f"**Integrity check:** {'PASSED' if logger.verify_chain() else 'FAILED'} "
                f"({len(logger)} record(s), contiguous sequence, record hashes verified)"
            )
        d1, d2 = st.columns(2)
        d1.download_button(
            "Download JSON",
            data=logger.export_json(),
            file_name="kyc_audit_trail.json",
            mime="application/json",
            disabled=len(logger) == 0,
        )
        d2.download_button(
            "Download CSV",
            data=logger.export_csv(),
            file_name="kyc_audit_trail.csv",
            mime="text/csv",
            disabled=len(logger) == 0,
        )

    with tab_evals:
        eval_data = load_json_if_exists(RESULTS_DIR / "eval_summary.json")
        if eval_data:
            st.subheader("Measured Sample-Corpus Retrieval Metrics")
            st.caption(
                f"Corpus: {eval_data.get('corpus_label')} ({eval_data.get('num_documents')} docs, K={eval_data.get('k')}). "
                "Reports both keyword-substring relevance and DOJ topic metadata relevance."
            )
            e1, e2, e3, e4 = st.columns(4)
            e1.metric("Mean P@10 (DOJ Topic)", f"{eval_data['mean_precision_at_k_topic']:.3f}")
            e2.metric("Mean nDCG@10 (Topic)", f"{eval_data['mean_ndcg_at_k_topic']:.3f}")
            e3.metric("p50 Latency", f"{eval_data['p50_latency_ms']:.3f} ms")
            e4.metric("p95 Latency", f"{eval_data['p95_latency_ms']:.3f} ms")
            st.dataframe(pd.DataFrame(eval_data["per_typology"]), use_container_width=True)
            if eval_data.get("failure_modes"):
                st.subheader("Observed Failure Modes")
                st.dataframe(pd.DataFrame(eval_data["failure_modes"]), use_container_width=True)
        else:
            st.info("Run PYTHONPATH=src python scripts/run_pipeline.py to generate evaluation results.")

    with tab_ablation:
        ab_data = load_json_if_exists(RESULTS_DIR / "w2v_hyperparameter_trials.json")
        if ab_data:
            st.subheader("Word2Vec Hyperparameter Ablation Trials")
            st.caption(f"Selected best configuration: {ab_data.get('best_trial')}")
            rows = []
            for t in ab_data["trials"]:
                rows.append(
                    {
                        "trial": t["trial_name"],
                        "vectorSize": t["config"]["vector_size"],
                        "windowSize": t["config"]["window_size"],
                        "minCount": t["config"]["min_count"],
                        "maxIter": t["config"]["max_iter"],
                        "vocab_size": t["vocab_size"],
                        "train_s": t["train_seconds"],
                        "P@10_keyword": t["mean_precision_at_k_keyword"],
                        "P@10_topic": t["mean_precision_at_k_topic"],
                        "R@10_topic": t["mean_recall_at_k_topic"],
                        "MRR_topic": t["mean_mrr_topic"],
                        "nDCG@10_topic": t["mean_ndcg_at_k_topic"],
                    }
                )
            st.dataframe(pd.DataFrame(rows), use_container_width=True)
        else:
            st.info("Run PYTHONPATH=src python scripts/run_pipeline.py to generate ablation trials.")


if __name__ == "__main__":
    main()
