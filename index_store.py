"""Read and write the FAISS search index, safely shared between the app and the
nightly update job.

Two layouts are supported under config.INDEX_DIR:

- Plain (what build_index.py writes, and what ships in the Docker image):
  index.faiss, ids.pkl and metadata.pkl directly in the directory.
- Versioned (what update_index.py writes to the shared Azure Files mount): each
  update goes into its own folder (v20261219T050012Z/), and a small CURRENT
  file names the live one. The app reads CURRENT once at startup, so it never
  sees a half-written index: the new folder is complete before CURRENT is
  switched to it, and that switch is a single atomic rename.
"""
from __future__ import annotations

import os
import pickle
import shutil
import time
from pathlib import Path

import faiss

import config

CURRENT = "CURRENT"
# Versions to keep on disk. Older folders are deleted after each save; a running
# replica already holds its version in memory, so removing the files is safe.
KEEP_VERSIONS = 3


def active_dir(root: Path | None = None) -> Path:
    """Return the folder holding the live index files."""
    root = Path(root or config.INDEX_DIR)
    pointer = root / CURRENT
    if pointer.exists():
        name = pointer.read_text().strip()
        if name:
            return root / name
    return root


def load(root: Path | None = None):
    """Load (faiss index, ids, metadatas, folder) from the live version."""
    folder = active_dir(root)
    index_path = folder / "index.faiss"
    if not index_path.exists():
        raise RuntimeError(
            f"FAISS index file not found at {index_path}. "
            f"Run `python build_index.py` first."
        )
    index = faiss.read_index(str(index_path))
    with open(folder / "ids.pkl", "rb") as f:
        ids = pickle.load(f)
    with open(folder / "metadata.pkl", "rb") as f:
        metadatas = pickle.load(f)
    return index, ids, metadatas, folder


def save(index, ids: list[str], metadatas: list[dict], root: Path | None = None) -> Path:
    """Write a new version and make it live. Returns the new version's folder."""
    root = Path(root or config.INDEX_DIR)
    root.mkdir(parents=True, exist_ok=True)

    name = "v" + time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    folder = root / name
    folder.mkdir()
    faiss.write_index(index, str(folder / "index.faiss"))
    with open(folder / "ids.pkl", "wb") as f:
        pickle.dump(ids, f)
    with open(folder / "metadata.pkl", "wb") as f:
        pickle.dump(metadatas, f)

    # Switch CURRENT only once the new folder is complete.
    tmp = root / (CURRENT + ".tmp")
    tmp.write_text(name)
    os.replace(tmp, root / CURRENT)

    versions = sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith("v"))
    for old in versions[:-KEEP_VERSIONS]:
        shutil.rmtree(old, ignore_errors=True)
    return folder
