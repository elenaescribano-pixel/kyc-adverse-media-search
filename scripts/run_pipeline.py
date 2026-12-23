"""End-to-end reproducible runner: Word2Vec hyperparameter trials, index export, and evaluation."""

from __future__ import annotations

import argparse
from pathlib import Path

from kyc_search.build_index import export_index
from kyc_search.eval import evaluate_index_summary, save_eval_reports
from kyc_search.preprocessing import load_jsonl, prepare_corpus
from kyc_search.search import KYCAdverseMediaSearchEngine
from kyc_search.train import Word2VecConfig, run_hyperparameter_trials, save_ablation_reports


def main() -> None:
    parser = argparse.ArgumentParser(description="Run KYC Word2Vec ablation trials, build index, and run evals.")
    parser.add_argument("--corpus", default="data/sample_corpus/doj_sample.jsonl", help="Path to JSONL corpus.")
    parser.add_argument("--index-dir", default="data/sample_index", help="Output directory for numpy index.")
    parser.add_argument("--results-dir", default="results", help="Output directory for evaluation reports.")
    parser.add_argument("--k", type=int, default=10, help="Cutoff K for evaluation metrics.")
    parser.add_argument("--prefer-spark", action="store_true", help="Use PySpark if Java+PySpark are available.")
    args = parser.parse_args()

    corpus_path = Path(args.corpus)
    index_dir = Path(args.index_dir)
    results_dir = Path(args.results_dir)

    print(f"1. Running Word2Vec hyperparameter ablation trials on {corpus_path}...")
    ablation = run_hyperparameter_trials(
        corpus_path=corpus_path,
        prefer_spark=args.prefer_spark,
        k_eval=args.k,
    )
    save_ablation_reports(
        ablation,
        json_out=results_dir / "w2v_hyperparameter_trials.json",
        md_out=results_dir / "w2v_hyperparameter_trials.md",
    )
    best_name = ablation["best_trial"]
    best_entry = next(t for t in ablation["trials"] if t["trial_name"] == best_name)
    best_cfg = Word2VecConfig(**best_entry["config"])
    print(f"   Best trial: {best_name} | config={best_cfg}")

    print(f"2. Exporting lightweight numpy index to {index_dir}...")
    index_meta = export_index(
        corpus_path=corpus_path,
        output_dir=index_dir,
        config=best_cfg,
        prefer_spark=args.prefer_spark,
    )
    print(f"   Exported {index_meta['num_documents']} docs, vocab={index_meta['vocab_size']}, backend={index_meta['backend']}")

    print("3. Running retrieval evaluation harness on exported index...")
    raw = load_jsonl(corpus_path)
    documents, _ = prepare_corpus(raw)
    engine = KYCAdverseMediaSearchEngine.from_index_dir(index_dir)
    summary = evaluate_index_summary(engine, documents, k=args.k)
    corpus_label = f"Committed DOJ-format sample corpus ({corpus_path})"
    save_eval_reports(
        summary,
        corpus_label=corpus_label,
        json_out=results_dir / "eval_summary.json",
        md_out=results_dir / "eval_summary.md",
    )
    print(
        f"   Eval done: P@{args.k}(KW)={summary['mean_precision_at_k_keyword']:.3f}, "
        f"P@{args.k}(Topic)={summary['mean_precision_at_k_topic']:.3f}, "
        f"R@{args.k}(Topic)={summary['mean_recall_at_k_topic']:.3f}, "
        f"MRR={summary['mean_mrr_topic']:.3f}, nDCG@{args.k}={summary['mean_ndcg_at_k_topic']:.3f}, "
        f"p50={summary['p50_latency_ms']}ms, p95={summary['p95_latency_ms']}ms"
    )


if __name__ == "__main__":
    main()
