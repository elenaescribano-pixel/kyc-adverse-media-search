"""Streamlit UI for KYC Adverse Media Semantic Search (pure numpy inference, zero Spark overhead)."""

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

from kyc_search.search import KYCAdverseMediaSearchEngine, TYPOLOGY_PRESETS

DEFAULT_INDEX_DIR = ROOT / "data" / "sample_index"
RESULTS_DIR = ROOT / "results"


@st.cache_resource
def load_engine(index_dir: str = str(DEFAULT_INDEX_DIR)) -> KYCAdverseMediaSearchEngine:
    """Load precomputed numpy vectors and JSON metadata once per process."""
    return KYCAdverseMediaSearchEngine.from_index_dir(index_dir)


def load_json_if_exists(path: Path) -> dict | None:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def main() -> None:
    st.set_page_config(
        page_title="KYC Adverse Media Search Copilot",
        page_icon="🛡️",
        layout="wide",
    )

    st.title("KYC Adverse Media Semantic Search")
    st.caption(
        "Human-in-the-loop semantic retrieval over DOJ-format financial-crime press releases "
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
        query = st.text_area("Search Query", value=default_query, height=90)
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
        st.caption(
            "Note: This live demo serves the committed 120-document DOJ-format sample index. "
            "To index the full 12,830-article Kaggle dataset locally, see the README."
        )

    tab_search, tab_evals, tab_ablation = st.tabs(
        ["Semantic Search", "Evaluation & Failure Modes", "Word2Vec Hyperparameter Trials"]
    )

    with tab_search:
        resp = engine.search(query=query, top_k=top_k, topic_filter=selected_topic)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Results Returned", len(resp.hits))
        c2.metric("Query Latency", f"{resp.latency_ms:.3f} ms")
        c3.metric("Matched Vocab Tokens", len(resp.matched_tokens))
        c4.metric("Infra Cost / Query", "$0.00 (CPU)")

        if resp.oov_tokens:
            st.info(f"Out-of-vocabulary tokens ignored: {', '.join(resp.oov_tokens)}")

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
                    st.write(hit.snippet)
                    if hit.url:
                        st.caption(f"Reference ID: {hit.doc_id} | Source: {hit.url}")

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
