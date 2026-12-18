"""Layer 2 — OFFLINE: turn the JSONL corpus into a FAISS vector index.

Run this on your own machine after ingest.py:

    python build_index.py

It loads data/hn_items.jsonl, embeds each story with the sentence-transformer
model named in config, and writes a FAISS index to data/faiss_index/.
That directory IS the search index — the live app opens it read-only and never
rebuilds it. Re-running this script wipes and rebuilds the index from
scratch, so it is safe to run whenever the corpus changes.

The first run downloads the embedding model (~90 MB for MiniLM); after that it
is cached locally by sentence-transformers.
"""
from __future__ import annotations

import json
import pickle
import shutil

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

import config

# Embed in batches so we don't hold every tensor in memory at once.
EMBED_BATCH_SIZE = 64


def load_records() -> list[dict]:
    """Read every story from the JSONL corpus."""
    if not config.ITEMS_PATH.exists():
        raise FileNotFoundError(
            f"{config.ITEMS_PATH} not found — run `python ingest.py` first."
        )
    records = []
    with open(config.ITEMS_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def embed_text(rec: dict) -> str:
    """Build the string we actually embed for a story.

    Structure is title-dominant by design (see README "Comment enrichment"):
    the title comes first and is never truncated, then the story body (Ask HN /
    text posts), then the top-ranked comments. Because the model reads
    left-to-right and truncates the tail, the title always leads and comments
    can only enrich — never hijack — the story's meaning.
    """
    parts = [rec.get("title", "")]
    if rec.get("text"):
        parts.append(rec["text"])
    parts.extend(rec.get("top_comments") or [])
    return "\n\n".join(p for p in parts if p).strip()


def record_metadata(rec: dict) -> dict:
    """The per-story fields stored next to the index for display and ranking.

    "text" holds ONLY the story's own body (the snippet source); comments are
    embedded for search but never stored here, so they are never displayed.
    """
    return {
        "title": rec.get("title", ""),
        "url": rec.get("url", ""),
        "author": rec.get("author", ""),
        "points": rec.get("points", 0),
        "num_comments": rec.get("num_comments", 0),
        "text": rec.get("text", ""),
        "created_at_i": rec.get("created_at_i", 0),  # for the recency boost
    }


def build() -> int:
    """Embed the corpus and write the FAISS index. Returns records indexed."""
    records = load_records()
    print(f"Loaded {len(records)} stories from {config.ITEMS_PATH}")

    print(f"Loading embedding model: {config.EMBED_MODEL}")
    model = SentenceTransformer(config.EMBED_MODEL)

    documents = [embed_text(r) for r in records]

    # normalize_embeddings=True makes cosine distance behave correctly.
    print("Embedding stories...")
    embeddings = model.encode(
        documents,
        batch_size=EMBED_BATCH_SIZE,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    # Convert to numpy array with float32 for FAISS
    embeddings_array = np.array(embeddings, dtype=np.float32)
    dimension = embeddings_array.shape[1]
    
    # Create FAISS index using IndexFlatIP (inner product) for cosine similarity
    # Since embeddings are normalized, inner product == cosine similarity
    print(f"Creating FAISS index (dimension={dimension})...")
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings_array)

    # Prepare metadata - same as ChromaDB version
    ids = [r["id"] for r in records]
    metadatas = [record_metadata(r) for r in records]

    # Write to disk
    print(f"Writing index to {config.INDEX_DIR}...")
    if config.INDEX_DIR.exists():
        shutil.rmtree(config.INDEX_DIR)
    config.INDEX_DIR.mkdir(parents=True, exist_ok=True)
    
    # Save FAISS index
    faiss.write_index(index, str(config.INDEX_DIR / "index.faiss"))
    
    # Save IDs and metadata as pickle files
    with open(config.INDEX_DIR / "ids.pkl", "wb") as f:
        pickle.dump(ids, f)
    
    with open(config.INDEX_DIR / "metadata.pkl", "wb") as f:
        pickle.dump(metadatas, f)

    return len(ids)


if __name__ == "__main__":
    count = build()
    print(f"Indexed {count} stories into {config.INDEX_DIR}")
