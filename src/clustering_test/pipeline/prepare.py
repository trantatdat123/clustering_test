"""Global chronological preparation of raw post/comment CSV files.

Reads all ``*.csv`` files (columns ``post, comment1..comment20``, each cell a
JSON string or empty), normalizes ``content``, resolves reliable timestamps
(handling ``published_timestamp == 0`` via ``published_time``), sorts **all**
posts globally in ascending chronological order (oldest -> newest), sorts
comments chronologically within each post, and writes Parquet + CSR offset
files into ``data/``.
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
from typing import Any, Optional, Sequence
import unicodedata

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

from .dataset import (
    COMMENT_EMBEDDINGS_FILENAME,
    COMMENT_OFFSETS_FILENAME,
    COMMENTS_PARQUET_FILENAME,
    MANIFEST_FILENAME,
    POST_EMBEDDINGS_FILENAME,
    POSTS_PARQUET_FILENAME,
    DatasetManifest,
)
from .dedup import canonicalize_for_dedup

_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff]")
_WHITESPACE_RE = re.compile(r"\s+")

_TIME_FORMATS = (
    "%Y/%m/%d %H:%M:%S",
    "%Y-%m-%d %H:%M:%S",
    "%Y/%m/%d %H:%M:%S.%f",
    "%Y-%m-%d %H:%M:%S.%f",
    "%Y-%m-%dT%H:%M:%S",
    "%Y-%m-%dT%H:%M:%S.%f",
)


def _configure_csv_field_limit() -> None:
    limit = 2**31 - 1
    while limit > 0:
        try:
            csv.field_size_limit(limit)
            break
        except OverflowError:
            limit //= 10


def normalize_content(text: Optional[str]) -> str:
    """Normalize text to Unicode NFC, strip zero-width chars, and collapse whitespace."""
    if not text:
        return ""
    cleaned = _ZERO_WIDTH_RE.sub("", str(text))
    cleaned = unicodedata.normalize("NFC", cleaned)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def _parse_datetime_string_ms(raw: Any) -> Optional[int]:
    if not raw or not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text:
        return None

    for fmt in _TIME_FORMATS:
        try:
            dt = datetime.strptime(text, fmt).replace(tzinfo=timezone.utc)
            return int(dt.timestamp() * 1000)
        except ValueError:
            continue

    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return int(dt.timestamp() * 1000)
    except ValueError:
        return None


def parse_record_timestamp_ms(record: dict[str, Any]) -> int:
    """Resolve record timestamp in epoch milliseconds.

    Priority:
    1. ``published_time`` string (handles rows where ``published_timestamp == 0``).
    2. ``published_timestamp`` numeric value if ``> 0`` (auto-scales sec -> ms).
    3. ``first_crawled_time`` or ``created_time`` string.
    4. Fallback ``0``.
    """
    ts = _parse_datetime_string_ms(record.get("published_time"))
    if ts is not None and ts > 0:
        return ts

    raw_ts = record.get("published_timestamp")
    if raw_ts is not None:
        try:
            num_ts = int(raw_ts)
            if num_ts > 0:
                return num_ts * 1000 if num_ts < 10**11 else num_ts
        except (TypeError, ValueError):
            pass

    for fallback_key in ("first_crawled_time", "created_time", "last_updated_time"):
        ts = _parse_datetime_string_ms(record.get(fallback_key))
        if ts is not None and ts > 0:
            return ts

    return 0


def iter_input_csv_files(input_path: str | Path | Sequence[str | Path]) -> list[Path]:
    """Resolve one CSV file, a list of CSV files, or a folder containing CSVs."""
    if isinstance(input_path, (list, tuple)):
        files = [Path(p) for p in input_path]
        for p in files:
            if not p.exists():
                raise FileNotFoundError(f"CSV file not found: {p}")
        return sorted(files)

    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Input path does not exist: {path}")
    if path.is_file():
        return [path]

    direct = sorted(p for p in path.glob("*.csv") if p.is_file())
    if direct:
        return direct
    return sorted(p for p in path.rglob("*.csv") if p.is_file())


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None:
        return default
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def prepare_sorted_dataset(
    raw_csv_input: str | Path | Sequence[str | Path],
    output_dir: str | Path,
    *,
    overwrite: bool = False,
    dedup_posts: bool = True,
    dedup_comments: bool = True,
    fallback_post_title: bool = True,
    parquet_row_group_size: int = 4096,
    show_progress: bool = True,
) -> DatasetManifest:
    """Parse all input CSVs, globally sort posts chronologically, and save to ``output_dir``.

    Input:
        raw_csv_input (str | Path | Sequence[str | Path]): Single CSV file, list of CSV files,
            or folder containing raw ``article_*.csv`` files.
        output_dir (str | Path): Destination directory for sorted Parquet, CSR offsets, and manifest.
        overwrite (bool): Re-prepare and replace existing prepared files when True (default False).
        dedup_posts (bool): Drop duplicate crawl post records by ``id`` / ``post_id`` while
            preserving cross-account reposts so event hotness & comments stay intact (default True).
        dedup_comments (bool): Drop duplicate comments by global comment UID and identical
            canonical text within the same parent post (default True).
        fallback_post_title (bool): Use normalized ``title`` when post ``content`` is empty (default True).
        parquet_row_group_size (int): Maximum rows per Parquet row-group for low-RAM slicing (default 4096).
        show_progress (bool): Display a tqdm progress bar across input files (default True).

    Output:
        DatasetManifest: Summary manifest containing counts, timestamp bounds, and initial cursor state.

    Logic:
        1. Validate ``parquet_row_group_size >= 1`` and short-circuit by loading existing manifest if
           all required artifacts exist and ``overwrite=False``.
        2. Stream every CSV file, parse ``post`` and ``comment1..comment20`` JSON cells, normalize
           text (NFC + strip zero-width chars), deduplicate crawl post UIDs and duplicate comments,
           resolve timestamps, drop empty comments, and sort comments chronologically within each post.
           comments chronologically within each post.
        3. Sort all extracted posts globally in ascending order by ``(timestamp_ms, id)`` and verify
           the monotonic non-decreasing timestamp invariant.
        4. Build columnar PyArrow tables and CSR ``comment_offsets``, then write ``posts.parquet``
           and ``comments.parquet`` using ``row_group_size=parquet_row_group_size`` alongside
           ``comment_offsets.npy`` and ``manifest.json``.
    """
    if parquet_row_group_size < 1:
        raise ValueError(f"parquet_row_group_size must be >= 1, got {parquet_row_group_size}.")
    out_dir = Path(output_dir)
    manifest_path = out_dir / MANIFEST_FILENAME
    posts_path = out_dir / POSTS_PARQUET_FILENAME
    comments_path = out_dir / COMMENTS_PARQUET_FILENAME
    offsets_path = out_dir / COMMENT_OFFSETS_FILENAME

    if (
        not overwrite
        and manifest_path.exists()
        and posts_path.exists()
        and comments_path.exists()
        and offsets_path.exists()
    ):
        return DatasetManifest.load(manifest_path)

    _configure_csv_field_limit()
    csv_files = iter_input_csv_files(raw_csv_input)
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {raw_csv_input}")

    seen_post_ids: set[str] = set()
    seen_comment_ids: set[str] = set()
    # Compact tuples to keep memory usage low across 300k+ posts:
    # post_tuple = (ts_ms, id_str, post_id_str, pub_time_str, content_str, sentiment_float, domain_str, comments_list)
    # cmt_tuple  = (ts_ms, id_str, comment_id_str, post_id_str, pub_time_str, content_str, sentiment_float)
    extracted: list[tuple[int, str, str, str, str, float, str, list[tuple[int, str, str, str, str, str, float]]]] = []

    file_iter: Any = (
        tqdm(csv_files, desc="Parsing CSV files", unit="file")
        if (show_progress and tqdm is not None and len(csv_files) > 1)
        else csv_files
    )

    for csv_file in file_iter:
        with csv_file.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.reader(f)
            header = next(reader, None)
            if not header:
                continue

            post_col_idx = header.index("post") if "post" in header else 0
            comment_col_indices = [
                i for i, col in enumerate(header) if i != post_col_idx and col.lower().startswith("comment")
            ]

            for row in reader:
                if not row or post_col_idx >= len(row):
                    continue
                raw_post = row[post_col_idx].strip()
                if not raw_post:
                    continue

                post_obj = json.loads(raw_post)
                post_uid = str(post_obj.get("id") or post_obj.get("post_id") or "")
                if dedup_posts and post_uid:
                    if post_uid in seen_post_ids:
                        continue
                    seen_post_ids.add(post_uid)

                content = normalize_content(post_obj.get("content"))
                if not content and fallback_post_title:
                    content = normalize_content(post_obj.get("title"))
                if not content:
                    continue

                post_ts = parse_record_timestamp_ms(post_obj)
                post_pid = str(post_obj.get("post_id") or post_uid)
                post_pub_time = str(post_obj.get("published_time") or "")
                post_sent = _safe_float(post_obj.get("sentiment_score"), 0.0)
                post_domain = str(post_obj.get("domain") or "")

                post_comments: list[tuple[int, str, str, str, str, str, float]] = []
                seen_post_cmt_texts: set[str] = set()
                row_len = len(row)
                for c_idx in comment_col_indices:
                    if c_idx >= row_len:
                        continue
                    raw_cmt = row[c_idx].strip()
                    if not raw_cmt:
                        continue
                    cmt_obj = json.loads(raw_cmt)
                    cmt_content = normalize_content(cmt_obj.get("content"))
                    if not cmt_content:
                        continue
                    cmt_ts = parse_record_timestamp_ms(cmt_obj)
                    cmt_uid = str(cmt_obj.get("id") or cmt_obj.get("comment_id") or "")
                    cmt_cid = str(cmt_obj.get("comment_id") or cmt_uid)
                    if dedup_comments:
                        if cmt_uid and cmt_uid in seen_comment_ids:
                            continue
                        if cmt_cid and cmt_cid in seen_comment_ids:
                            continue
                        cmt_key = canonicalize_for_dedup(cmt_content)
                        if cmt_key and cmt_key in seen_post_cmt_texts:
                            continue
                        if cmt_uid:
                            seen_comment_ids.add(cmt_uid)
                        if cmt_cid:
                            seen_comment_ids.add(cmt_cid)
                        if cmt_key:
                            seen_post_cmt_texts.add(cmt_key)
                    cmt_pid = str(cmt_obj.get("post_id") or post_pid)
                    cmt_pub_time = str(cmt_obj.get("published_time") or "")
                    cmt_sent = _safe_float(cmt_obj.get("sentiment_score"), 0.0)
                    post_comments.append(
                        (cmt_ts, cmt_uid, cmt_cid, cmt_pid, cmt_pub_time, cmt_content, cmt_sent)
                    )

                if len(post_comments) > 1:
                    post_comments.sort(key=lambda c: (c[0], c[1]))

                extracted.append(
                    (
                        post_ts,
                        post_uid,
                        post_pid,
                        post_pub_time,
                        content,
                        post_sent,
                        post_domain,
                        post_comments,
                    )
                )

    # Global chronological sort across ALL posts in the entire dataset (oldest -> newest)
    extracted.sort(key=lambda item: (item[0], item[1]))

    num_posts = len(extracted)
    post_idx_col = np.arange(num_posts, dtype=np.int64)
    post_id_col: list[str] = []
    post_pid_col: list[str] = []
    post_ts_col = np.empty(num_posts, dtype=np.int64)
    post_pub_col: list[str] = []
    post_content_col: list[str] = []
    post_sent_col = np.empty(num_posts, dtype=np.float32)
    post_domain_col: list[str] = []
    post_ncmt_col = np.empty(num_posts, dtype=np.int32)

    comment_offsets = np.empty(num_posts + 1, dtype=np.int64)
    comment_offsets[0] = 0

    cmt_parent_col: list[int] = []
    cmt_id_col: list[str] = []
    cmt_cid_col: list[str] = []
    cmt_pid_col: list[str] = []
    cmt_ts_col: list[int] = []
    cmt_pub_col: list[str] = []
    cmt_content_col: list[str] = []
    cmt_sent_col: list[float] = []

    cursor = 0
    for i, item in enumerate(extracted):
        p_ts, p_uid, p_pid, p_pub, p_content, p_sent, p_domain, p_cmts = item
        post_ts_col[i] = p_ts
        post_id_col.append(p_uid)
        post_pid_col.append(p_pid)
        post_pub_col.append(p_pub)
        post_content_col.append(p_content)
        post_sent_col[i] = p_sent
        post_domain_col.append(p_domain)
        post_ncmt_col[i] = len(p_cmts)

        for c in p_cmts:
            cmt_parent_col.append(i)
            cmt_ts_col.append(c[0])
            cmt_id_col.append(c[1])
            cmt_cid_col.append(c[2])
            cmt_pid_col.append(c[3])
            cmt_pub_col.append(c[4])
            cmt_content_col.append(c[5])
            cmt_sent_col.append(c[6])
            cursor += 1
        comment_offsets[i + 1] = cursor

    # Verify global chronological invariant
    if num_posts > 1 and not bool(np.all(np.diff(post_ts_col) >= 0)):
        raise RuntimeError("Global chronological sort invariant violated.")

    num_comments = cursor
    posts_table = pa.table(
        {
            "post_idx": pa.array(post_idx_col, type=pa.int64()),
            "id": pa.array(post_id_col, type=pa.string()),
            "post_id": pa.array(post_pid_col, type=pa.string()),
            "timestamp_ms": pa.array(post_ts_col, type=pa.int64()),
            "published_time": pa.array(post_pub_col, type=pa.string()),
            "content": pa.array(post_content_col, type=pa.string()),
            "sentiment_score": pa.array(post_sent_col, type=pa.float32()),
            "domain": pa.array(post_domain_col, type=pa.string()),
            "num_comments": pa.array(post_ncmt_col, type=pa.int32()),
        }
    )

    comments_table = pa.table(
        {
            "comment_idx": pa.array(np.arange(num_comments, dtype=np.int64), type=pa.int64()),
            "parent_post_idx": pa.array(np.asarray(cmt_parent_col, dtype=np.int64), type=pa.int64()),
            "id": pa.array(cmt_id_col, type=pa.string()),
            "comment_id": pa.array(cmt_cid_col, type=pa.string()),
            "post_id": pa.array(cmt_pid_col, type=pa.string()),
            "timestamp_ms": pa.array(np.asarray(cmt_ts_col, dtype=np.int64), type=pa.int64()),
            "published_time": pa.array(cmt_pub_col, type=pa.string()),
            "content": pa.array(cmt_content_col, type=pa.string()),
            "sentiment_score": pa.array(np.asarray(cmt_sent_col, dtype=np.float32), type=pa.float32()),
        }
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    # If overwriting prepared rows, remove any stale embedding arrays so indices stay aligned.
    for stale_name in (POST_EMBEDDINGS_FILENAME, COMMENT_EMBEDDINGS_FILENAME):
        stale_file = out_dir / stale_name
        if stale_file.exists():
            stale_file.unlink()

    pq.write_table(
        posts_table,
        posts_path,
        compression="snappy",
        row_group_size=parquet_row_group_size,
    )
    pq.write_table(
        comments_table,
        comments_path,
        compression="snappy",
        row_group_size=parquet_row_group_size,
    )
    np.save(offsets_path, comment_offsets)

    source_str = (
        str(raw_csv_input)
        if isinstance(raw_csv_input, (str, Path))
        else f"{len(csv_files)} csv files"
    )
    manifest = DatasetManifest(
        version=1,
        source_dir=source_str,
        num_posts=num_posts,
        num_comments=num_comments,
        min_timestamp_ms=int(post_ts_col[0]) if num_posts > 0 else 0,
        max_timestamp_ms=int(post_ts_col[-1]) if num_posts > 0 else 0,
        embedding_dim=None,
        dtype="float32",
        normalized=False,
        posts_cursor=0,
        comments_cursor=0,
        completed=False,
    )
    manifest.save(manifest_path)
    return manifest


def rechunk_existing_parquet_files(
    dataset_dir: str | Path,
    *,
    row_group_size: int = 4096,
) -> dict[str, int]:
    """Re-write single-row-group Parquet files in ``dataset_dir`` into fine-grained row groups.

    Input:
        dataset_dir (str | Path): Directory containing existing ``posts.parquet`` and/or
            ``comments.parquet`` files.
        row_group_size (int): Target maximum number of rows per row-group (>= 1, default 4096).

    Output:
        dict[str, int]: Mapping from each Parquet filename to its resulting ``num_row_groups``.

    Logic:
        1. Validate ``row_group_size >= 1``.
        2. For each existing Parquet file (``posts.parquet``, ``comments.parquet``), inspect
           metadata via ``pq.ParquetFile``. If the file already has multiple row groups or
           ``num_rows <= row_group_size``, keep it unchanged.
        3. Otherwise, stream record batches of size ``row_group_size`` into a temporary file via
           ``pq.ParquetWriter(..., compression='snappy')`` so each batch forms one row group,
           close all file handles, and atomically swap via ``os.replace``.
        4. Never modifies ``post_embeddings.npy``, ``comment_embeddings.npy``, or ``manifest.json``.
    """
    if row_group_size < 1:
        raise ValueError(f"row_group_size must be >= 1, got {row_group_size}.")

    root = Path(dataset_dir)
    result: dict[str, int] = {}

    for filename in (POSTS_PARQUET_FILENAME, COMMENTS_PARQUET_FILENAME):
        target_path = root / filename
        if not target_path.exists():
            continue

        pf = pq.ParquetFile(target_path)
        num_rows = pf.metadata.num_rows
        num_rgs = pf.num_row_groups
        schema = pf.schema_arrow

        if num_rgs > 1 or num_rows <= row_group_size:
            del pf
            result[filename] = num_rgs
            continue

        tmp_path = target_path.with_suffix(".parquet.tmp")
        try:
            with pq.ParquetWriter(tmp_path, schema, compression="snappy") as writer:
                for batch in pf.iter_batches(batch_size=row_group_size):
                    writer.write_batch(batch)
        finally:
            del pf

        os.replace(tmp_path, target_path)
        new_pf = pq.ParquetFile(target_path)
        result[filename] = new_pf.num_row_groups
        del new_pf

    return result
