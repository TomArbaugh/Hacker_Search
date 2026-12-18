"""Layer 3 — LIVE: the reusable search function the app calls per request.

This is the heart of the app: `search(query)` runs hybrid retrieval — dense
(vector, meaning) + sparse (BM25, keywords) — fuses them with a weighted blend of
their normalized scores, applies a light popularity/recency boost, and returns
clean result objects. It has NO Flask imports on purpose, so it stays
independently testable and reusable.

Cost model: the embedding model, the FAISS index, and the in-memory BM25
index are all built ONCE at import time and kept warm. A request then only embeds
one short query string and scores it — tiny per-query work, which is what lets the
app run on a free host. FAISS is opened read-only; this module never writes.

Set HYBRID_ENABLED=false (and the boosts to 0) for pure semantic search.
"""
from __future__ import annotations

import logging
import math
import re
import sys
import time
from dataclasses import dataclass

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

import config
import index_store

logger = logging.getLogger(__name__)
# Ensure output goes to stdout
if not logger.handlers:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter('%(asctime)s [%(levelname)s] %(message)s'))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)

# Longest snippet (characters) we show under a result title.
SNIPPET_MAX = 200

# Simple word tokenizer for BM25: lowercase alphanumeric runs.
_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Filler words dropped before keyword matching. Without this, "why do
# programmers hate meetings" keyword-matched "Why do we love music?" on
# "why" + "do". Kept short on purpose: no tech words, so "go", "c" and "r" stay.
STOPWORDS = frozenset("""
a about after all also am an and any are as at be been but by can could did do
does for from had has have how i if in into is it its just me more most my no
not of on or our out over should so some such than that the their them then
there these they this those to too very was we were what when where which who
whom why will with would you your
""".split())


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall((text or "").lower())


def _terms(text: str) -> list[str]:
    """Tokens used for keyword matching: _tokenize() minus STOPWORDS."""
    return [t for t in _tokenize(text) if t not in STOPWORDS]


@dataclass
class Hit:
    """One search result, shaped for direct rendering in a template."""
    number: int          # 1-based rank in the result list
    title: str
    url: str
    author: str
    points: int
    num_comments: int
    snippet: str            # short body excerpt (empty for pure link posts)
    distance: float | None  # dense cosine distance (lower=closer); None if keyword-only


# --- Loaded once at import, kept warm ----------------------------------------
_model = SentenceTransformer(config.EMBED_MODEL)


def _load_index():
    """Load the live FAISS index and metadata (see index_store for the layout)."""
    if not config.INDEX_DIR.exists():
        raise RuntimeError(
            f"Index directory {config.INDEX_DIR} not found. "
            f"Run `python build_index.py` first."
        )
    index, ids, metadatas, folder = index_store.load()
    logger.info(f"Loaded {len(ids)} stories from {folder}")
    return index, ids, metadatas


_index, _ids, _metadatas = _load_index()
_meta_by_id: dict[str, dict] = dict(zip(_ids, _metadatas))
_pos_by_id: dict[str, int] = {story_id: i for i, story_id in enumerate(_ids)}

# BM25 index over each story's OWN words (title + body) — not comments, so
# keyword matching stays precise. Aligned positionally with _ids.
_bm25_docs = [_terms(f"{m.get('title', '')} {m.get('text', '')}") for m in _metadatas]
_bm25 = BM25Okapi(_bm25_docs) if _bm25_docs else None

# Precompute the corpus max of log1p(points) so the popularity boost is in [0,1].
_max_log_points = max(
    (math.log1p(m.get("points", 0) or 0) for m in _metadatas),
    default=0.0,
) or 1.0


def _snippet(text: str) -> str:
    """Build a short excerpt from a story's OWN body text.

    Sourced from the story's `text` metadata, never from comments (which are
    embedded for search but must not be displayed). Link posts have no body and
    yield an empty snippet (the UI hides the line).
    """
    body = (text or "").strip()
    if not body:
        return ""
    if len(body) <= SNIPPET_MAX:
        return body
    return body[:SNIPPET_MAX].rsplit(" ", 1)[0] + "…"


def _embed_query(query: str) -> np.ndarray:
    """Embed the query (with the model's retrieval prefix) as a (1, dim) array.

    Stories are embedded WITHOUT the prefix (build_index.py); only queries get it.
    """
    vec = _model.encode([config.QUERY_PREFIX + query], normalize_embeddings=True)
    return np.asarray(vec, dtype=np.float32)


def _dense_scores(qvec: np.ndarray, n: int) -> dict[str, float]:
    """Top-n stories by cosine similarity (inner product of normalized vectors)."""
    sims, idxs = _index.search(qvec, n)
    return {_ids[i]: float(s) for s, i in zip(sims[0], idxs[0]) if 0 <= i < len(_ids)}


def _sparse_scores(query: str, n: int) -> dict[str, float]:
    """Top-n stories by BM25 score; stories sharing no query term are dropped."""
    terms = _terms(query)
    if _bm25 is None or not terms:
        return {}
    scores = _bm25.get_scores(terms)
    top = np.argsort(scores)[::-1][:n]
    return {_ids[i]: float(scores[i]) for i in top if scores[i] > 0}


def _normalize(values: dict[str, float]) -> dict[str, float]:
    """Min-max scale to [0, 1] so dense and BM25 scores can be blended."""
    if not values:
        return {}
    lo, hi = min(values.values()), max(values.values())
    if hi <= lo:
        return {k: 1.0 for k in values}
    return {k: (v - lo) / (hi - lo) for k, v in values.items()}


def _boost(meta: dict, now: float) -> float:
    """Light multiplicative tie-breaker from popularity + recency (>= 1.0)."""
    points = meta.get("points", 0) or 0
    popularity = math.log1p(points) / _max_log_points  # in [0, 1]

    created = meta.get("created_at_i", 0) or 0
    recency = 0.0
    if created and config.RECENCY_HALFLIFE_DAYS > 0:
        age_days = max(0.0, (now - created) / 86400.0)
        recency = 0.5 ** (age_days / config.RECENCY_HALFLIFE_DAYS)  # in (0, 1]

    return 1.0 + config.POINTS_BOOST * popularity + config.RECENCY_BOOST * recency


def search(query: str, k: int = config.TOP_K) -> list[Hit]:
    """Return up to `k` stories most relevant to `query`.

    1. Candidates: the top HYBRID_CANDIDATES by meaning (FAISS) plus the top
       HYBRID_CANDIDATES by keywords (BM25).
    2. Every candidate gets a real meaning score, keyword-only ones included
       (their vectors are read back from the index), so meaning is never missing.
    3. Both scores are min-max scaled over the candidates and blended:
       HYBRID_DENSE_WEIGHT x meaning + (1 - HYBRID_DENSE_WEIGHT) x keywords.
       Unlike rank fusion (RRF), a strong meaning-only match can beat a weak
       story that merely shares a word with the query.
    4. A small popularity/recency boost breaks near-ties.

    With HYBRID_ENABLED=false it is meaning-only. Returns [] for a blank query.
    """
    query = (query or "").strip()
    if not query:
        return []
    started = time.time()

    qvec = _embed_query(query)
    dense = _dense_scores(qvec, config.HYBRID_CANDIDATES)
    sparse = _sparse_scores(query, config.HYBRID_CANDIDATES) if config.HYBRID_ENABLED else {}

    keyword_only = [c for c in sparse if c not in dense]
    if keyword_only:
        vecs = np.stack([_index.reconstruct(_pos_by_id[c]) for c in keyword_only])
        for c, sim in zip(keyword_only, vecs @ qvec[0]):
            dense[c] = float(sim)
    if not dense:
        return []

    dense_n = _normalize(dense)
    top_bm25 = max(sparse.values(), default=0.0)
    weight = config.HYBRID_DENSE_WEIGHT if sparse else 1.0
    now = time.time()
    scored = []
    for doc_id in dense:
        meta = _meta_by_id.get(doc_id, {})
        keyword = sparse.get(doc_id, 0.0) / top_bm25 if top_bm25 > 0 else 0.0
        blended = weight * dense_n[doc_id] + (1.0 - weight) * keyword
        scored.append((blended * _boost(meta, now), doc_id, meta))
    scored.sort(key=lambda t: t[0], reverse=True)

    hits = [
        Hit(
            number=i,
            title=meta.get("title", ""),
            url=meta.get("url", ""),
            author=meta.get("author", ""),
            points=meta.get("points", 0),
            num_comments=meta.get("num_comments", 0),
            snippet=_snippet(meta.get("text", "")),
            distance=1.0 - dense[doc_id],
        )
        for i, (_, doc_id, meta) in enumerate(scored[:k], start=1)
    ]
    logger.info(
        f"search q={query[:80]!r}: {len(dense)} candidates "
        f"({len(keyword_only)} keyword-only), {len(hits)} hits in {time.time() - started:.2f}s"
    )
    return hits


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "privacy risks in consumer gadgets"
    print(f'Query: "{q}"  (hybrid={config.HYBRID_ENABLED})\n')
    for hit in search(q, k=5):
        print(f"[{hit.number}] (d={hit.distance:.3f})  {hit.title}")
        if hit.snippet:
            print(f"      {hit.snippet}")
