---
title: Hacker Search
emoji: 🔍
colorFrom: red
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
---

# Hacker_Search

Semantic search over Hacker News stories. Type a natural-language description of
an article ("a rust web framework that competes with actix") and get back the
stories that mean the same thing — not just the ones that share keywords.

## Goals & constraints

- **Free to build and run.** No paid APIs, no paid model hosting. Embeddings run
  locally on CPU; the vector store is on local disk.
- **Light at runtime.** All heavy work (pulling the corpus, embedding thousands
  of stories) happens *offline* on your own machine. The deployed app only embeds
  one short query string per request, so it fits a free host's RAM budget.

## Stack

| Layer        | Choice                                  | Why |
|--------------|-----------------------------------------|-----|
| HN data      | Algolia HN Search API + `requests`      | Free, no key, clean JSON — no scraping |
| Embeddings   | `sentence-transformers` (MiniLM-L6)     | Free, small, runs on CPU |
| Vector store | `chromadb`                              | Free, embedded, persists to disk |
| Web / auth   | `Flask` + `flask-login` + SQLite        | Free, simple, single-node |
| Reranker     | `bge-reranker-base` (optional, later)   | Better ordering when RAM allows |

## Architecture: offline index vs. live query

The expensive work happens **once, offline**. The server only does the cheap part.

```
┌─────────────── OFFLINE (your machine, run manually) ───────────────┐
│  ingest.py          build_index.py                                  │
│  Algolia HN API  →  load hn_items.jsonl                             │
│  paginate stories   → embed each (title + text) with MiniLM         │
│  write JSONL        → chroma.add(ids, embeddings, metadata)         │
│                     → persists to data/chroma/                      │
│         (commit / upload data/chroma to the host)                   │
└─────────────────────────────────────────────────────────────────────┘
                              │  deployed artifact, read-only
                              ▼
┌─────────────────── LIVE (free host, per request) ──────────────────┐
│  user query → search_core.search(q)                                 │
│      → embed ONE short string with MiniLM  (only ML work at runtime) │
│      → chroma.query(embedding, n=20) → nearest items + distances     │
│      → app.py renders results                                       │
└─────────────────────────────────────────────────────────────────────┘
```

Why this keeps it free: the server never ingests or bulk-embeds (the RAM/CPU-heavy
part lives offline), Chroma is opened read-only at runtime, and the embedding model
is loaded once at startup and kept warm.

## Module layout

```
Hacker_Search/
├── requirements.txt      # dependencies
├── .env                  # config overrides (gitignored)
├── .gitignore
│
├── config.py             # single source of truth for settings/paths
│
├── ingest.py             # OFFLINE: Algolia HN API → data/hn_items.jsonl
├── build_index.py        # OFFLINE: JSONL → embeddings → data/chroma/
│
├── update_index.py       # NIGHTLY: last 24h of stories → add to the live index, prune
├── index_store.py        # versioned read/write of the index (shared by app + job)
├── search_core.py        # LIVE: embed query → query FAISS → return hits
├── app.py                # LIVE: public Flask search route + /healthz
│
├── Dockerfile            # Container Apps image (bakes in model + index)
├── templates/            # Jinja templates (base, search)
│
└── data/                 # generated artifacts (big ones gitignored)
    ├── hn_items.jsonl    # raw pulled corpus (+ top_comments per story)
    └── chroma/           # persisted vector DB  ← the "index"
```

## Module responsibilities

- **`config.py`** — model name, data paths, top-K, Chroma collection name.
  Everything imports from here, so swapping MiniLM → bge is a one-line change.
- **`ingest.py`** — talks to Algolia only. Output: `hn_items.jsonl`, one story per
  line. Idempotent; safe to re-run to refresh the corpus.
- **`build_index.py`** — reads the JSONL, batches embeddings, writes Chroma.
  Re-runnable from scratch.
- **`search_core.py`** — `search(query, k) -> list[Hit]`. Loads model + opens
  Chroma at import time. No Flask imports (stays testable and reusable).
- **`app.py`** — a single public search route + `/healthz`, delegates to
  `search_core`. No accounts.

## Build order

1. **HN data** — `config.py` + `ingest.py` (get real data on disk).
2. **Index** — `build_index.py` (build + sanity-check the Chroma DB).
3. **Search** — `search_core.py` (nail search quality in isolation).
4. **Web** — `app.py` + templates (public, no login).

Each layer is verifiable before the next depends on it.

## Comment enrichment (planned)

Embedding the title alone (~10 words) is thin. We enrich each story's embed text
with a few of its **highest-ranked HN comments**, so the model understands what a
story is actually about — while guarding hard against low-quality/off-topic noise.

### Why this is safe from trolling
- HN already ranks comments by quality; trolls get downvoted and sink. We take
  only the **top few**, so we select from the pool trolls were filtered out of.
- We drop anything HN moderation killed (`dead` / `deleted` / flagged).
- The **title stays dominant** (see embed structure) — comments can only nudge a
  result's meaning, never hijack it. The real risk isn't trolls, it's an
  upvoted-but-off-topic joke; the title cap neutralizes it.

### Data source
Use the **Firebase HN API** (`/v0/item/{id}.json`), not Algolia, for comments.
A story item's `kids` array is HN's **ranked order** (best comment first), so we
never need per-comment scores (which HN doesn't expose anyway) — we just take the
front of `kids`.

### Filter rules (applied in order, per story)
1. Fetch the story item; read its `kids` (top-level comments, rank-ordered).
2. Walk `kids` in order, fetching each comment item, until we have
   `COMMENTS_PER_STORY` keepers. For each candidate, **skip** if:
   - `type != "comment"`, or `deleted` / `dead` is true (moderation filter)
   - the text (HTML stripped) has fewer than `COMMENT_MIN_WORDS` words
     (drops "This.", "+1", low-signal one-liners)
3. **Top-level only** — do not recurse into replies (lower-ranked, tangential).
4. Truncate each kept comment to `COMMENT_MAX_CHARS` at a word boundary.

### Embed-text structure (title-dominant)
```
<title>

<comment 1>
<comment 2>
<comment 3>
```
The title is always first and never truncated. Comments follow, capped so their
combined length can't overwhelm the title. Comments are used **for embedding
only** — never displayed in the UI (avoids copyright + keeps the results clean).
The snippet shown to users still comes from the story's own text.

### Config knobs (added to config.py)
- `COMMENTS_ENABLED` (default true) — master switch, so title-only is one flag away
- `COMMENTS_PER_STORY` (default 3) — how many top comments to keep
- `COMMENT_MIN_WORDS` (default 15) — junk/one-liner filter
- `COMMENT_MAX_CHARS` (default 300) — per-comment truncation
- `HN_FIREBASE_BASE` — Firebase API base URL

### Cost & caching
This adds one request per story plus one per kept comment — the slowest part of
ingest. Comments are stored in `hn_items.jsonl` (a `top_comments` field on each
record), so `build_index.py` never re-fetches, and re-running the index is fast.

### Validate before committing
Rebuilding is cheap, so A/B it on the same 5–10 queries: (1) title only,
(2) title + comments. Keep comments only if they measurably help *your* corpus.

## Hybrid search

Pure semantic (dense-vector) search is strong on *meaning* (synonyms, paraphrase)
but weak on *exact tokens* — product names, acronyms, versions, rare jargon. On
Hacker News people search exact strings (`Zig`, `SQLite`, `Postgres 17`, a company
name) where the literal match is the point. Keyword search is the mirror image:
great at exact terms, blind to meaning. Best practice is to **combine them** so
each covers the other's blind spot.

Our approach (all runs inside `search_core.py`, at query time):

### 1. Two retrievers
- **Dense** — FAISS vector search (meaning). Queries get BGE's retrieval
  instruction prefix (`QUERY_PREFIX`); stories are embedded without it.
- **Sparse** — **BM25** keyword search (`rank_bm25`, pure Python, in-memory) over
  each story's own words (`title + text`, *not* comments — keeps keyword matching
  precise), with common filler words (`why`, `do`, `at`, ...) removed. Built once
  at startup from the index.

### 2. Blend normalized scores
Candidates are the top `HYBRID_CANDIDATES` from each retriever. Every candidate
gets a real meaning score (keyword-only finds are scored against their stored
vectors), both scores are min-max scaled to 0–1 over the candidates, and:
```
blended = HYBRID_DENSE_WEIGHT × meaning + (1 − HYBRID_DENSE_WEIGHT) × keywords
```
This replaced Reciprocal Rank Fusion (2026-12-18). RRF adds up rank positions,
so a story that is #10 by meaning and #5 by keywords beat the #1 meaning match
when that one shared no words with the query: "burnout at big tech companies"
ranked "Big Tech is stoking unrest in the UK" above "Ask HN: Anyone Else Burnt
Out?". With the blend at 0.9, meaning wins, while exact names and versions
("rust 1.97", "zig") still come first because keyword-only candidates are pulled
in and lifted.

### 3. Light signal boost (HN-specific)
A small multiplicative nudge using data we already store, so a highly-upvoted or
fresh match edges out an obscure one. It only breaks near-ties:
```
final = blended × (1 + POINTS_BOOST·popularity + RECENCY_BOOST·recency)
```
- `popularity` = `log1p(points)` normalized to the corpus max
- `recency` = half-life decay on story age (`RECENCY_HALFLIFE_DAYS`)

### Held in reserve: cross-encoder reranking
The quality ceiling is a cross-encoder that rescores the top ~50 fused candidates
by reading `(query, document)` jointly. Biggest single quality jump, but it's a
second model (+~80 MB, +latency on CPU). **Not built yet** — add
`cross-encoder/ms-marco-MiniLM-L-6-v2` only if hybrid alone isn't enough.

### Config knobs (added to config.py)
- `HYBRID_ENABLED` (default true) — master switch; off = pure semantic
- `HYBRID_CANDIDATES` (default 50) — candidates pulled from each retriever
- `HYBRID_DENSE_WEIGHT` (default 0.9) — meaning's share of the blend; the rest is keywords
- `QUERY_PREFIX` (default BGE's instruction) — set to `""` to turn it off
- `POINTS_BOOST` (default 0.15) — popularity weight (0 disables)
- `RECENCY_BOOST` (default 0.05) — recency weight (0 disables)
- `RECENCY_HALFLIFE_DAYS` (default 365) — how fast recency decays

### Validate before committing
A/B on queries with **exact tech names** (where pure semantic should visibly lose)
plus meaning-based queries. Set `HYBRID_ENABLED=false`, `POINTS_BOOST=0`,
`RECENCY_BOOST=0` to reproduce pure semantic for comparison.

## Rejecting code in queries

`input_guard.py` turns away search text that looks like an injection attempt
(HTML/script tags, `javascript:` URLs, template syntax like `{{ }}`, a quote
breaking out into SQL, shell commands after `;`/`|`/`&&`, `../`, `eval(`-style
calls, control characters). The page answers **"no code please"** with HTTP 400
and runs no search. The patterns are narrow so normal searches such as
`C++ templates`, `node.js vs deno`, `SELECT performance in Postgres` or
`rust && go` still work.

This is an extra layer, not the main defence: Jinja escapes everything it
renders, and the app has no SQL database or shell for a query to reach. (The old
`/test` debug route echoed `q` into raw HTML without escaping, a reflected-XSS
hole; it was removed on 2026-12-18.)

## Running (offline steps, once)

```bash
pip install -r requirements.txt
python ingest.py          # pull HN stories → data/hn_items.jsonl
python build_index.py     # embed + index → data/faiss_index/
```

## Running the app

```bash
flask --app app run
```

## Deploying (Azure Container Apps, scale to zero)

Live at **https://ai-hybridsearch.com** (also `www.ai-hybridsearch.com`, and the
default address https://hacker-search.delightfulsmoke-0bc3b0c5.canadacentral.azurecontainerapps.io).
Deployed 2026-12-18; it moved here from Hugging Face Spaces.

Runs on the **Azure for Students** subscription as a Container App that scales
to zero when nobody is searching, so it normally costs **$0**: the monthly free
grant (180,000 vCPU-seconds + 360,000 GiB-seconds per subscription) covers ~100
active hours at 0.5 vCPU / 1 GiB, and an app at zero replicas is not billed.
Past the grant it is about $0.05 per active hour. The trade-off is a cold
start: the first search after ~5 idle minutes waits while a replica starts and
loads the model (18–35 s measured); searches after that take ~0.3–0.6 s.
Idle replicas are removed ~5 minutes after the last request.

| Piece | Resource | Cost |
|---|---|---|
| App | Container App `hacker-search` in env `hacker-search-env` (resource group `hacker-search-rg`, Canada Central), 0.5 vCPU / 1 GiB (the app uses ~680 MiB), 0–1 replicas | free grant |
| Environment | **Consumption-only** mode, no workload profiles, so no fixed fee | $0 |
| Image | `mcfgisacr.azurecr.io/hacker-search:<tag>` in the MCF_GIS registry (Basic, already paid for). The app pulls with the ACR token `hacker-search-pull` (scope map `hacker-search-pull`: read-only, this repository only), stored as an app secret | $0 extra |
| Index | Azure Files share `index` on storage account `hackersearch18342` (Standard LRS), mounted at `/mnt/index` in the app and the job (`INDEX_DIR`). The image still bakes `data/faiss_index` as a fallback | ~$0.01–0.02/month |
| Nightly update | Container Apps Job `hacker-search-update`, 1 vCPU / 2 GiB, cron `0 4,5 * * *` (UTC) running `python update_index.py --scheduled`; ~3 minutes a run | ~5% of the free grant |
| Domain | `ai-hybridsearch.com` (registered at Namecheap, DNS on Namecheap's servers): A `@` → `20.220.156.51` (the environment's IP), CNAME `www` → the app's default address, TXT `asuid` and `asuid.www` = the environment's verification ID. Free Azure-managed certificates on both names, renewed automatically; plain http redirects to https | domain only |
| Budget alert | `hacker-search-monthly` on `hacker-search-rg`: $5/month, emails the account owner at $1 actual, $5 actual and $5 forecast | $0 |
| Logs | none (no Log Analytics workspace, which would bill per GB); `az containerapp logs show -g hacker-search-rg -n hacker-search --type console` streams live output | $0 |

Gotchas found while deploying:
- `az containerapp env create` now defaults to **Express** mode. Express
  rejected this image ("unsupported MIME type for compression": it only takes
  OCI-format layers, and the classic `docker build` writes Docker-format ones)
  and ran a placeholder instead; it also cannot pull with a managed identity.
  The environment is created with `--environment-mode ConsumptionOnly`.
- Do **not** point an uptime pinger at it: that keeps a replica running and
  uses up the free grant.
- ACR Tasks (`az acr build`) are blocked on this subscription, so build on your
  machine (an arm64 Mac builds amd64 under emulation: slow, but it works).

Ship a new version:

```bash
TAG=$(git rev-parse --short HEAD)
docker build --platform linux/amd64 -t mcfgisacr.azurecr.io/hacker-search:$TAG .
az acr login -n mcfgisacr && docker push mcfgisacr.azurecr.io/hacker-search:$TAG
az containerapp update -g hacker-search-rg -n hacker-search --image mcfgisacr.azurecr.io/hacker-search:$TAG
```

Ship the same image to the nightly job too:

```bash
az containerapp job update -g hacker-search-rg -n hacker-search-update --image mcfgisacr.azurecr.io/hacker-search:$TAG
```

## Nightly update (update_index.py)

Every night at **midnight Eastern** the job adds new stories to the live index:

1. Asks Algolia for stories posted in the **last 24 hours** with **10+ points**
   (`numericFilters=points>=10,created_at_i>{now-24h}`); about 90–120 a night.
2. Refreshes points and comment counts for any of those already indexed.
3. Fetches top comments for the new ones and embeds only those; existing
   vectors are reused.
4. **Capacity rule:** capacity is `MAX_STORIES` = 25,000, the most the app's
   1 GiB holds safely (measured: ~535 MiB base + ~14 MiB per 1,000 stories).
   Once the index reaches 80% of it (20,000 stories, i.e. 20% or less
   remaining), the **oldest 20%** of stories by posting time are deleted. At
   ~120 stories a night that first happens around March 2027. Raise
   `MAX_STORIES` if the app gets more memory.
5. Saves a new version folder on the share and switches `CURRENT` to it (see
   `index_store.py`); the last 3 versions are kept. App replicas that start
   afterwards load it, and since the app scales to zero that is usually the
   next visit.

Container Apps cron runs in UTC only, so the job fires at 04:00 and 05:00 UTC
and `--scheduled` exits unless it is 00:xx in `America/New_York`: in winter
the 05:00 run does the work, in summer the 04:00 one. The skipped trigger
costs a few seconds.

Run it by hand, or test it, on your machine:

```bash
python update_index.py            # run now (uses INDEX_DIR, default data/faiss_index)
python update_index.py --dry-run  # everything except saving
MAX_STORIES=12000 python update_index.py --dry-run   # see what pruning would delete
```

On Azure, follow a run's output with
`az containerapp job logs show -g hacker-search-rg -n hacker-search-update --execution <name> --container update --follow`
(executions: `az containerapp job execution list -g hacker-search-rg -n hacker-search-update -o table`).

A full rebuild (`ingest.py` + `build_index.py`) still works locally; to make it
live, upload `data/faiss_index/*` to a new `v...` folder on the share and
write that folder's name into `CURRENT`.
