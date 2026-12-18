"""Nightly: add new Hacker News stories to the live index, and prune when full.

Each run:
1. Fetches stories posted in the last UPDATE_WINDOW_HOURS (24) that already have
   INGEST_MIN_POINTS (10) or more, using Algolia's numericFilters.
2. Refreshes points and comment counts for any of those already indexed.
3. Fetches top comments for the new ones and embeds only those (the existing
   vectors are reused, never re-embedded).
4. If the index is at PRUNE_THRESHOLD (80%) of MAX_STORIES or more, deletes the
   oldest PRUNE_FRACTION (20%) of stories by posting time.
5. Saves a new version with index_store.save(); app replicas that start after
   that load it (the app scales to zero, so that is usually the next visit).

    python update_index.py              # run now
    python update_index.py --scheduled  # run only if it is local midnight
    python update_index.py --dry-run    # do everything except save

On Azure this runs as the Container Apps Job `hacker-search-update`, triggered
at 04:00 and 05:00 UTC; --scheduled makes exactly one of those do the work
(midnight Eastern is 05:00 UTC in winter, 04:00 UTC in summer).
"""
from __future__ import annotations

import argparse
import datetime
import logging
import sys
import time
from zoneinfo import ZoneInfo

import config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("update_index")


def is_scheduled_hour(now: datetime.datetime | None = None) -> bool:
    """True if `now` (default: the current time) is in UPDATE_LOCAL_HOUR locally."""
    now = now or datetime.datetime.now(datetime.timezone.utc)
    return now.astimezone(ZoneInfo(config.UPDATE_TIMEZONE)).hour == config.UPDATE_LOCAL_HOUR


def fetch_recent(since_ts: int) -> list[dict]:
    """Stories created after since_ts with INGEST_MIN_POINTS+, newest first."""
    import requests

    from ingest import _clean

    hits: list[dict] = []
    cursor: int | None = None
    while True:
        filters = f"points>={config.INGEST_MIN_POINTS},created_at_i>{since_ts}"
        if cursor is not None:
            filters += f",created_at_i<{cursor}"
        resp = requests.get(
            f"{config.HN_API_BASE}/search_by_date",
            params={
                "tags": "story",
                "hitsPerPage": config.INGEST_PAGE_SIZE,
                "numericFilters": filters,
            },
            timeout=30,
        )
        resp.raise_for_status()
        page = resp.json().get("hits", [])
        hits.extend(page)
        # One page (up to 1000) covers a day many times over; page backwards by
        # time anyway in case the window or volume ever grows.
        if len(page) < config.INGEST_PAGE_SIZE:
            break
        oldest = min(h.get("created_at_i") or 0 for h in page)
        if cursor is not None and oldest >= cursor:
            break
        cursor = oldest
        time.sleep(config.INGEST_REQUEST_DELAY)

    records: dict[str, dict] = {}
    for hit in hits:
        rec = _clean(hit)
        if rec is not None:
            records[rec["id"]] = rec
    return list(records.values())


def prune(vectors, ids: list[str], metadatas: list[dict]):
    """Drop the oldest PRUNE_FRACTION of stories once at PRUNE_THRESHOLD of capacity.

    Returns (vectors, ids, metadatas, number_dropped).
    """
    total = len(ids)
    if total < config.PRUNE_THRESHOLD * config.MAX_STORIES:
        return vectors, ids, metadatas, 0
    drop = int(total * config.PRUNE_FRACTION)
    oldest_first = sorted(range(total), key=lambda i: metadatas[i].get("created_at_i") or 0)
    dropped = set(oldest_first[:drop])
    keep = [i for i in range(total) if i not in dropped]
    return vectors[keep], [ids[i] for i in keep], [metadatas[i] for i in keep], drop


def update(dry_run: bool = False) -> dict:
    """Run one update. Returns counts of what changed."""
    import faiss
    import numpy as np

    import index_store
    from build_index import EMBED_BATCH_SIZE, embed_text, record_metadata
    from ingest import fetch_top_comments

    index, ids, metadatas, folder = index_store.load()
    log.info(f"Loaded {len(ids)} stories from {folder}")
    vectors = index.reconstruct_n(0, index.ntotal)
    position = {story_id: i for i, story_id in enumerate(ids)}

    since = int(time.time()) - config.UPDATE_WINDOW_HOURS * 3600
    recent = fetch_recent(since)
    new = [r for r in recent if r["id"] not in position]
    refreshed = 0
    for rec in recent:
        if rec["id"] in position:
            meta = metadatas[position[rec["id"]]]
            meta["points"] = rec["points"]
            meta["num_comments"] = rec["num_comments"]
            refreshed += 1
    log.info(
        f"Algolia: {len(recent)} stories in the last {config.UPDATE_WINDOW_HOURS}h "
        f"with {config.INGEST_MIN_POINTS}+ points; {len(new)} new, {refreshed} refreshed"
    )

    if new:
        for rec in new:
            rec["top_comments"] = fetch_top_comments(rec["id"]) if config.COMMENTS_ENABLED else []
        log.info(f"Fetched comments; embedding {len(new)} new stories")

        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(config.EMBED_MODEL)
        embeddings = model.encode(
            [embed_text(r) for r in new],
            batch_size=EMBED_BATCH_SIZE,
            normalize_embeddings=True,
        )
        vectors = np.vstack([vectors, np.asarray(embeddings, dtype=np.float32)])
        ids = ids + [r["id"] for r in new]
        metadatas = metadatas + [record_metadata(r) for r in new]

    vectors, ids, metadatas, pruned = prune(vectors, ids, metadatas)
    if pruned:
        log.info(
            f"At {config.PRUNE_THRESHOLD:.0%}+ of capacity ({config.MAX_STORIES}): "
            f"deleted the oldest {pruned} stories"
        )

    result = {"new": len(new), "refreshed": refreshed, "pruned": pruned, "total": len(ids)}
    if dry_run:
        log.info(f"Dry run, not saving: {result}")
        return result
    if not (new or refreshed or pruned):
        log.info("Nothing changed; keeping the current version")
        return result

    out = faiss.IndexFlatIP(vectors.shape[1])
    out.add(np.ascontiguousarray(vectors, dtype=np.float32))
    saved = index_store.save(out, ids, metadatas)
    log.info(f"Saved {len(ids)} stories to {saved}: {result}")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--scheduled", action="store_true",
                        help=f"exit unless it is {config.UPDATE_LOCAL_HOUR}:00 in {config.UPDATE_TIMEZONE}")
    parser.add_argument("--dry-run", action="store_true", help="do everything except save")
    args = parser.parse_args()

    if args.scheduled and not is_scheduled_hour():
        log.info(f"Not {config.UPDATE_LOCAL_HOUR}:00 in {config.UPDATE_TIMEZONE}; skipping this trigger")
        return 0
    update(dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
