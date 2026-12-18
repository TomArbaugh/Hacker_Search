"""Single source of truth for settings and paths.

Every other module imports from here, so changing the model, the corpus size,
or where things live on disk is a one-line edit in this file (or an override in
a local .env). Nothing else should hard-code a path or a model name.
"""
import os
from pathlib import Path

from dotenv import load_dotenv

# Load overrides from a local .env if present. Anything here can be overridden
# with an environment variable of the same name.
load_dotenv()

# --- Paths -------------------------------------------------------------------
# Everything generated lives under data/ so it is easy to gitignore and to ship.
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)

# Raw corpus pulled from Hacker News, one JSON object per line.
ITEMS_PATH = DATA_DIR / "hn_items.jsonl"
# Persisted FAISS vector index directory. On Azure this points at the shared
# Azure Files mount that the nightly update job writes to (see index_store.py).
INDEX_DIR = Path(os.getenv("INDEX_DIR", str(DATA_DIR / "faiss_index")))
# SQLite database for user accounts.
USERS_DB_PATH = DATA_DIR / "users.db"

# --- Hacker News ingest (Layer 1) --------------------------------------------
# Algolia's HN Search API: free, no API key, clean JSON. We page backwards
# through time using the created_at_i cursor (see ingest.py).
HN_API_BASE = "http://hn.algolia.com/api/v1"
# How many stories to pull in total. Bigger corpus = better recall but slower
# to embed later. Start small; raise once the pipeline works end to end.
INGEST_TARGET = int(os.getenv("INGEST_TARGET", "2000"))
# Algolia returns at most 1000 hits per page; 1000 keeps requests to a minimum.
INGEST_PAGE_SIZE = int(os.getenv("INGEST_PAGE_SIZE", "1000"))
# Only keep stories with at least this many points — filters out noise so the
# index is full of things people actually found worth reading.
INGEST_MIN_POINTS = int(os.getenv("INGEST_MIN_POINTS", "10"))
# Be polite to the free API: seconds to wait between page requests.
INGEST_REQUEST_DELAY = float(os.getenv("INGEST_REQUEST_DELAY", "0.5"))

# --- Nightly update (update_index.py) ----------------------------------------
# Each run adds stories posted in the last UPDATE_WINDOW_HOURS that already have
# INGEST_MIN_POINTS, and refreshes points/comment counts of ones already indexed.
UPDATE_WINDOW_HOURS = int(os.getenv("UPDATE_WINDOW_HOURS", "24"))
# The scheduler only speaks UTC, so the job is triggered at both UTC hours that
# can be local midnight and does real work only when this local hour matches.
UPDATE_TIMEZONE = os.getenv("UPDATE_TIMEZONE", "America/New_York")
UPDATE_LOCAL_HOUR = int(os.getenv("UPDATE_LOCAL_HOUR", "0"))
# Capacity: the most stories the app's memory can hold safely. Measured: each
# 1,000 stories adds ~14 MiB on top of a ~535 MiB base, so ~25,000 fit in the
# app's 1 GiB with headroom. Raise this if the app gets more memory.
MAX_STORIES = int(os.getenv("MAX_STORIES", "25000"))
# Once the index reaches this share of capacity (i.e. 20% or less remaining)...
PRUNE_THRESHOLD = float(os.getenv("PRUNE_THRESHOLD", "0.8"))
# ...delete this share of stories, oldest posts first.
PRUNE_FRACTION = float(os.getenv("PRUNE_FRACTION", "0.2"))

# --- Comment enrichment (Layer 1, optional) ----------------------------------
# Enrich each story's embed text with its top-ranked HN comments so the model
# understands what the story is about. See README "Comment enrichment" for why
# this is safe from trolling. Master switch: turn off for title-only embeddings.
COMMENTS_ENABLED = os.getenv("COMMENTS_ENABLED", "true").lower() in ("1", "true", "yes")
# Firebase HN API — a story item's `kids` array is HN's ranked comment order.
HN_FIREBASE_BASE = os.getenv("HN_FIREBASE_BASE", "https://hacker-news.firebaseio.com/v0")
# How many top comments to keep per story.
COMMENTS_PER_STORY = int(os.getenv("COMMENTS_PER_STORY", "3"))
# Skip comments shorter than this many words (drops "+1", "This.", etc.).
COMMENT_MIN_WORDS = int(os.getenv("COMMENT_MIN_WORDS", "15"))
# Truncate each kept comment to this many characters (at a word boundary).
COMMENT_MAX_CHARS = int(os.getenv("COMMENT_MAX_CHARS", "300"))
# Cap on how many kids to scan per story, so a huge thread can't stall ingest.
COMMENT_SCAN_LIMIT = int(os.getenv("COMMENT_SCAN_LIMIT", "30"))

# --- Embeddings (Layer 2/3) --------------------------------------------------
# BGE base: 768-dim, runs on CPU in ~535 MiB. Changing it means rebuilding the
# index (build_index.py), since stored vectors must come from the same model.
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-base-en-v1.5")
# Instruction BGE v1.5 was trained to see in front of short search QUERIES (not
# stories). Set QUERY_PREFIX="" to turn it off, e.g. for a model without one.
QUERY_PREFIX = os.getenv(
    "QUERY_PREFIX", "Represent this sentence for searching relevant passages: "
)

# --- Search (Layer 3) --------------------------------------------------------
# Default number of results to return from a query.
TOP_K = int(os.getenv("TOP_K", "20"))

# --- Hybrid search (Layer 3) -------------------------------------------------
# Combine dense (vector) + sparse (BM25 keyword) retrieval with a weighted blend
# of normalized scores, plus a light popularity/recency boost. See README "Hybrid search". Master switch:
# off = pure semantic (the original behavior).
HYBRID_ENABLED = os.getenv("HYBRID_ENABLED", "true").lower() in ("1", "true", "yes")
# How many candidates to pull from each retriever before fusing.
HYBRID_CANDIDATES = int(os.getenv("HYBRID_CANDIDATES", "50"))
# Share of the blended score from meaning (dense); the rest is keywords (BM25).
# Tested 2026-12-18 at 0.7-0.9: below ~0.85 a story sharing one word with the
# query ("big tech") still beat the best meaning match ("Anyone else burnt
# out?"); at 0.9 meaning wins, and exact names ("rust 1.97", "zig") stay #1
# because keyword-only candidates are still pulled in and lifted.
HYBRID_DENSE_WEIGHT = float(os.getenv("HYBRID_DENSE_WEIGHT", "0.9"))
# Tie-breaking boosts (0 disables). These can nudge ranking, not override it.
POINTS_BOOST = float(os.getenv("POINTS_BOOST", "0.15"))
RECENCY_BOOST = float(os.getenv("RECENCY_BOOST", "0.05"))
# Story age (days) at which the recency boost halves.
RECENCY_HALFLIFE_DAYS = float(os.getenv("RECENCY_HALFLIFE_DAYS", "365"))

# --- Flask / auth (Layer 4) --------------------------------------------------
SECRET_KEY_FILE = BASE_DIR / "secret.key"
# Minimum password length enforced at signup.
MIN_PASSWORD_LENGTH = int(os.getenv("MIN_PASSWORD_LENGTH", "8"))
