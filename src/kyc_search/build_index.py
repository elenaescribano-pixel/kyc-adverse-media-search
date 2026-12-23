"""Build lightweight numpy serving index (.npy + .json) from a trained Word2Vec model."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np

from kyc_search.preprocessing import load_jsonl, prepare_corpus
from kyc_search.search import KYCAdverseMediaSearchEngine
from kyc_search.train import TrainedWord2Vec, Word2VecConfig, train_word2vec


def _l2_normalize_rows(mat: np.ndarray) -> np.ndarray:
    if mat.size == 0:
        return mat.astype(np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    safe_norms = np.where(norms == 0.0, 1.0, norms)
    return (mat / safe_norms).astype(np.float32)


def build_in_memory_index(
    documents: list[dict[str, Any]],
    model: TrainedWord2Vec,
) -> KYCAdverseMediaSearchEngine:
    """Construct an in-memory numpy search engine directly from prepared documents and a trained model."""
    doc_vecs = np.vstack([model.embed_tokens(d["tokens"]) for d in documents]).astype(np.float32)
    doc_vecs_norm = _l2_normalize_rows(doc_vecs)
    metadata = [
        {
            "id": d["id"],
            "title": d["title"],
            "date": d.get("date", ""),
            "topics": d.get("topics", []),
            "url": d.get("url", ""),
            "snippet": d["contents"][:320].strip() + ("..." if len(d["contents"]) > 320 else ""),
            "contents": d["contents"],
        }
        for d in documents
    ]
    index_meta = {
        "backend": model.backend,
        "config": asdict(model.config),
        "vocab_size": model.vocab_size,
        "num_documents": len(documents),
    }
    return KYCAdverseMediaSearchEngine(
        doc_vectors=doc_vecs_norm,
        word_vectors=model.word_vectors.astype(np.float32),
        vocab=model.vocab,
        metadata=metadata,
        index_meta=index_meta,
    )


def export_index(
    corpus_path: str | Path,
    output_dir: str | Path,
    config: Word2VecConfig | None = None,
    prefer_spark: bool = False,
    include_full_contents: bool = True,
) -> dict[str, Any]:
    """Train Word2Vec on corpus_path and export lightweight numpy index files to output_dir."""
    raw = load_jsonl(corpus_path)
    documents, prep_stats = prepare_corpus(raw)
    model = train_word2vec(documents, config=config or Word2VecConfig(), prefer_spark=prefer_spark)

    doc_vecs = np.vstack([model.embed_tokens(d["tokens"]) for d in documents]).astype(np.float32)
    doc_vecs_norm = _l2_normalize_rows(doc_vecs)

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    np.save(out / "doc_vectors.npy", doc_vecs_norm)
    np.save(out / "word_vectors.npy", model.word_vectors.astype(np.float32))
    (out / "vocab.json").write_text(json.dumps(model.vocab, indent=2), encoding="utf-8")

    metadata: list[dict[str, Any]] = []
    for d in documents:
        entry: dict[str, Any] = {
            "id": d["id"],
            "title": d["title"],
            "date": d.get("date", ""),
            "topics": d.get("topics", []),
            "url": d.get("url", ""),
            "snippet": d["contents"][:320].strip() + ("..." if len(d["contents"]) > 320 else ""),
        }
        if include_full_contents:
            entry["contents"] = d["contents"]
        metadata.append(entry)

    (out / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    index_meta = {
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_corpus": str(corpus_path),
        "backend": model.backend,
        "config": asdict(model.config),
        "vocab_size": model.vocab_size,
        "num_documents": len(documents),
        "prep_stats": prep_stats,
        "train_seconds": model.train_seconds,
    }
    (out / "index_meta.json").write_text(json.dumps(index_meta, indent=2), encoding="utf-8")
    return index_meta
