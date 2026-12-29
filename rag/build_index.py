#!/usr/bin/env python3
"""Build the FAISS index for retrieve_knowledge.

Indexed:
  - knowledge/model_card.txt and the lab 84-month results summary
  - every document in knowledge/docs/ (built-in) and data/kb_uploads/ (uploaded)

Not indexed: channels.csv and anomaly_types.csv. They are structured tables,
answered exactly by the lookup_channels / lookup_anomaly_types tools.

The API rebuilds the index by itself when documents change (rag/kb.py).
By hand:

  conda activate esa-agent
  cd esa-telemanom-agent
  python -m rag.build_index
"""
from __future__ import annotations

import json
import pickle
import time
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from .documents import DocumentError, chunk_document, list_documents

# Project root = parent of this rag/ folder
ROOT = Path(__file__).resolve().parents[1]
KNOWLEDGE = ROOT / "knowledge"
INDEX_DIR = Path(__file__).resolve().parent / "index"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def chunks_from_lab_results(path: Path) -> list[dict]:
    """Turn the wide lab results CSV into a few readable summary chunks.

    Per-channel columns (channel_*) are skipped so retrieval focuses on
    overall metrics.
    """
    df = pd.read_csv(path)
    row = df.iloc[0]
    parts = []
    for col in df.columns:
        if col.startswith("channel_"):
            continue
        val = row[col]
        if pd.isna(val):
            continue
        parts.append(f"{col}: {val}")

    title = "Lab results (84 months)"
    base = {"source": title, "file": path.name, "where": "", "kind": "builtin"}
    return [
        {**base, "id": "lab_overview",
         "text": "Lab Telemanom-ESA full run summary. " + " | ".join(parts[:12])},
        {**base, "id": "lab_metrics",
         "text": "Lab Telemanom-ESA evaluation metrics (non-channel). " + " | ".join(parts[12:])},
    ]


def chunks_from_text(path: Path, title: str) -> list[dict]:
    """Split a plain-text file into chunks on blank lines."""
    text = path.read_text(encoding="utf-8").strip()
    blocks = [block.strip() for block in text.split("\n\n") if block.strip()] or [text]
    return [{"source": title, "file": path.name, "where": "", "kind": "builtin",
             "id": f"{path.stem}_{i}", "text": block} for i, block in enumerate(blocks)]


def load_all_chunks() -> Tuple[List[dict], dict]:
    """(chunks, per-document report {file: chunks or error})."""
    chunks: list[dict] = []
    report: dict = {}
    chunks += chunks_from_text(KNOWLEDGE / "model_card.txt", "Model card")
    chunks += chunks_from_lab_results(KNOWLEDGE / "lab_results_84months.csv")
    for doc in list_documents():
        try:
            doc_chunks = chunk_document(doc)
        except DocumentError as exc:
            report[doc.name] = {"error": str(exc)}
            continue
        report[doc.name] = {"chunks": len(doc_chunks)}
        chunks += doc_chunks
    return chunks, report


def fingerprint() -> list:
    """What the index was built from; a change means it needs rebuilding."""
    return sorted([d.kind, d.name, d.size, int(d.modified)] for d in list_documents())


def build(index_dir: Optional[Path] = None, embedder=None) -> dict:
    """Embed all chunks and write faiss.index + chunks.pkl + meta.json."""
    import faiss

    index_dir = Path(index_dir) if index_dir is not None else INDEX_DIR
    index_dir.mkdir(parents=True, exist_ok=True)
    chunks, report = load_all_chunks()
    if embedder is None:
        from sentence_transformers import SentenceTransformer

        try:
            embedder = SentenceTransformer(EMBED_MODEL, local_files_only=True)
        except Exception:
            embedder = SentenceTransformer(EMBED_MODEL)
    vectors = embedder.encode([c["text"] for c in chunks], convert_to_numpy=True, batch_size=32)
    vectors = np.asarray(vectors, dtype=np.float32)
    faiss.normalize_L2(vectors)      # inner product = cosine similarity

    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    # Write to temp names then swap, so a reader never sees half an index.
    faiss.write_index(index, str(index_dir / "faiss.index.tmp"))
    with open(index_dir / "chunks.pkl.tmp", "wb") as f:
        pickle.dump(chunks, f)
    (index_dir / "faiss.index.tmp").replace(index_dir / "faiss.index")
    (index_dir / "chunks.pkl.tmp").replace(index_dir / "chunks.pkl")

    meta = {
        "embed_model": EMBED_MODEL,
        "n_chunks": len(chunks),
        "dim": int(vectors.shape[1]),
        "built_at": time.time(),
        "documents": report,
        "fingerprint": fingerprint(),
    }
    (index_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main() -> None:
    meta = build()
    print(f"Indexed {meta['n_chunks']} chunks → {INDEX_DIR}")
    for name, info in meta["documents"].items():
        print(f"  {name}: {info}")


if __name__ == "__main__":
    main()
