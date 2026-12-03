"""Lightweight HTTP server and CSR backend for inspecting posts inside clusters from saved ``.npy`` files."""

from __future__ import annotations

from collections import Counter
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
from typing import Any, Literal, Optional
from urllib.parse import parse_qs, urlparse
import webbrowser

import numpy as np
import torch

from ..experiments.runner import SUMMARY_CSV_FILENAME
from ..pipeline.dataset import PostCommentDataset
from ..pipeline.dedup import (
    BOILERPLATE_LABEL,
    NOISE_LABEL,
    PostDedupIndex,
    build_post_dedup_index,
)

_INDEX_HTML_PATH = Path(__file__).with_name("index.html")


def _format_utc_ms(ts_ms: int) -> str:
    """Format epoch milliseconds into ``YYYY/MM/DD HH:MM:SS`` UTC string.

    Input:
        ts_ms (int): Timestamp in epoch milliseconds.

    Output:
        str: Formatted UTC datetime string.

    Logic:
        Convert milliseconds to seconds and format with ``datetime.fromtimestamp(..., timezone.utc)``.
    """
    if ts_ms <= 0:
        return ""
    return datetime.fromtimestamp(float(ts_ms) / 1000.0, tz=timezone.utc).strftime("%Y/%m/%d %H:%M:%S")


@dataclass
class LoadedLabelIndex:
    """Compact CSR inverted index and per-cluster summary built from a saved ``.npy`` label array."""

    labels_path: Path
    meta: dict[str, Any]
    labels: np.ndarray
    n_posts: int
    n_assigned: int
    n_noise: int
    n_boilerplate: int
    cluster_ids: np.ndarray
    cluster_total_posts: np.ndarray
    cluster_unique_posts: np.ndarray
    cluster_comments: np.ndarray
    cluster_first_ts: np.ndarray
    cluster_last_ts: np.ndarray
    cluster_rep_post: np.ndarray
    csr_members: np.ndarray
    csr_offsets: dict[int, tuple[int, int]]


def build_loaded_label_index(
    dataset: PostCommentDataset,
    labels_path: str | Path,
    dedup_index: Optional[PostDedupIndex] = None,
) -> LoadedLabelIndex:
    """Load a saved ``.npy`` label file and build a fast CSR inverted index for UI queries.

    Input:
        dataset (PostCommentDataset): Open lazy dataset providing ``post_timestamps`` and ``comment_offsets``.
        labels_path (str | Path): Path to a 1D integer ``.npy`` label file.
        dedup_index (Optional[PostDedupIndex]): Optional dedup index for computing exact
            ``unique_posts`` counts per cluster alongside ``total_posts`` (event hotness).

    Output:
        LoadedLabelIndex: Compact in-memory index supporting O(1) cluster member lookup and
        millisecond vectorized sorting/filtering across thousands of clusters.

    Logic:
        1. Load ``labels`` via ``np.load(labels_path)`` and load sibling ``.meta.json`` if present.
        2. Sort valid post indices ``labels >= 0`` by ascending ``(cluster_id, post_idx)`` using
           ``np.argsort(..., kind='mergesort')`` to produce a flat CSR array ``csr_members``.
        3. Compute per-cluster ``total_posts`` (event hotness), ``unique_posts``, ``total_comments``
           (from CSR ``comment_offsets``), timestamp span, and earliest representative ``post_idx``.
    """
    path = Path(labels_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Label file not found: {path}")

    labels = np.asarray(np.load(path), dtype=np.int32).reshape(-1)
    n_posts = min(int(len(labels)), int(dataset.num_posts))
    labels = labels[:n_posts]

    meta: dict[str, Any] = {}
    meta_path = path.with_suffix(".meta.json")
    if meta_path.exists():
        try:
            with meta_path.open("r", encoding="utf-8") as f:
                meta = json.load(f)
        except Exception:
            meta = {}

    n_bp = int((labels == BOILERPLATE_LABEL).sum())
    n_noise = int((labels == NOISE_LABEL).sum())
    valid_pos = np.flatnonzero(labels >= 0).astype(np.int32)
    n_assigned = int(len(valid_pos))

    if n_assigned == 0:
        empty32 = np.empty((0,), dtype=np.int32)
        empty64 = np.empty((0,), dtype=np.int64)
        return LoadedLabelIndex(
            labels_path=path,
            meta=meta,
            labels=labels,
            n_posts=n_posts,
            n_assigned=0,
            n_noise=n_noise,
            n_boilerplate=n_bp,
            cluster_ids=empty32,
            cluster_total_posts=empty32,
            cluster_unique_posts=empty32,
            cluster_comments=empty64,
            cluster_first_ts=empty64,
            cluster_last_ts=empty64,
            cluster_rep_post=empty32,
            csr_members=empty32,
            csr_offsets={},
        )

    valid_cids = labels[valid_pos]
    order = np.argsort(valid_cids, kind="mergesort")
    sorted_cids = valid_cids[order]
    csr_members = valid_pos[order]

    uniq_cids, start_idx, counts = np.unique(
        sorted_cids, return_index=True, return_counts=True
    )
    k = len(uniq_cids)
    ts_all = dataset.post_timestamps
    offsets = dataset.comment_offsets
    cmt_per_post = offsets[1 : n_posts + 1] - offsets[:n_posts]
    units_all = dedup_index.post_to_global_unit if dedup_index is not None else None
    units_limit = len(units_all) if units_all is not None else 0

    cluster_unique = np.empty(k, dtype=np.int32)
    cluster_comments = np.empty(k, dtype=np.int64)
    cluster_first_ts = np.empty(k, dtype=np.int64)
    cluster_last_ts = np.empty(k, dtype=np.int64)
    cluster_rep_post = np.empty(k, dtype=np.int32)
    csr_offsets: dict[int, tuple[int, int]] = {}

    for i in range(k):
        cid = int(uniq_cids[i])
        s = int(start_idx[i])
        e = s + int(counts[i])
        members = csr_members[s:e]
        csr_offsets[cid] = (s, e)
        cluster_rep_post[i] = int(members[0])
        cluster_first_ts[i] = int(ts_all[members[0]])
        cluster_last_ts[i] = int(ts_all[members[-1]])
        cluster_comments[i] = int(cmt_per_post[members].sum())
        if units_all is not None and int(members[-1]) < units_limit:
            u_vals = units_all[members]
            cluster_unique[i] = int(len(np.unique(u_vals[u_vals >= 0]))) or int(counts[i])
        else:
            cluster_unique[i] = int(counts[i])

    return LoadedLabelIndex(
        labels_path=path,
        meta=meta,
        labels=labels,
        n_posts=n_posts,
        n_assigned=n_assigned,
        n_noise=n_noise,
        n_boilerplate=n_bp,
        cluster_ids=uniq_cids.astype(np.int32, copy=False),
        cluster_total_posts=counts.astype(np.int32, copy=False),
        cluster_unique_posts=cluster_unique,
        cluster_comments=cluster_comments,
        cluster_first_ts=cluster_first_ts,
        cluster_last_ts=cluster_last_ts,
        cluster_rep_post=cluster_rep_post,
        csr_members=csr_members,
        csr_offsets=csr_offsets,
    )


class ClusterViewerBackend:
    """Thread-safe lazy backend serving cluster summaries, post contents, and comments for the Web UI."""

    def __init__(
        self,
        dataset_dir: str | Path,
        runs_dir: str | Path,
        *,
        preload_file: Optional[str | Path] = None,
        min_meaningful_words: int = 4,
    ) -> None:
        """Open the lazy dataset and optionally preload a saved ``.npy`` label file.

        Input:
            dataset_dir (str | Path): Directory containing prepared Parquet & ``post_embeddings.npy``.
            runs_dir (str | Path): Default directory scanned for saved ``*.npy`` label files.
            preload_file (Optional[str | Path]): Specific ``.npy`` file to load immediately on startup
                (if None, automatically loads the newest ``.npy`` in ``runs_dir`` if any exist).
            min_meaningful_words (int): Threshold for building the lightweight ``PostDedupIndex``
                used to report ``unique_posts`` & group exact reposts in the viewer (default 4).

        Output:
            None (initializes ``dataset``, ``dedup_index``, and ``loaded`` state).

        Logic:
            1. Open ``PostCommentDataset.load(..., lazy=True, stream_embeddings=True)``.
            2. Build ``PostDedupIndex`` lazily once (`< 8 MB` RAM) to enable repost grouping.
            3. Load ``preload_file`` (or newest ``*.npy`` in ``runs_dir``) when available.
        """
        self.dataset_dir = Path(dataset_dir).resolve()
        self.runs_dir = Path(runs_dir).resolve()
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.dataset = PostCommentDataset.load(
            self.dataset_dir, lazy=True, stream_embeddings=True, require_embeddings=False
        )
        self.dedup_index: PostDedupIndex = build_post_dedup_index(
            self.dataset,
            n_posts=self.dataset.num_posts,
            min_meaningful_words=min_meaningful_words,
        )
        self.loaded: Optional[LoadedLabelIndex] = None

        target: Optional[Path] = None
        if preload_file is not None and Path(preload_file).exists():
            target = Path(preload_file)
        else:
            npy_files = sorted(
                self.runs_dir.glob("*.npy"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            if npy_files:
                target = npy_files[0]

        if target is not None:
            self.load_label_file(str(target))

    def close(self) -> None:
        """Release open dataset file handles cleanly.

        Input:
            None.
        Output:
            None.
        Logic:
            Acquire lock and close ``self.dataset``.
        """
        with self._lock:
            self.dataset.close()

    def _current_summary(self) -> dict[str, Any]:
        """Serialize summary statistics of the currently loaded label file.

        Input:
            None.
        Output:
            dict[str, Any]: Summary payload describing the active ``.npy`` file.
        Logic:
            Compute cluster-size counts (``>=2``, ``>=5``, ``>=20``) and attach ``meta`` if present.
        """
        idx = self.loaded
        if idx is None:
            return {"loaded": False, "path": None}
        sizes = idx.cluster_total_posts
        denom = max(idx.n_posts, 1)
        return {
            "loaded": True,
            "path": str(idx.labels_path),
            "filename": idx.labels_path.name,
            "n_posts": idx.n_posts,
            "n_assigned": idx.n_assigned,
            "n_noise": idx.n_noise,
            "noise_pct": round(idx.n_noise / denom * 100.0, 2),
            "n_boilerplate": idx.n_boilerplate,
            "boilerplate_pct": round(idx.n_boilerplate / denom * 100.0, 2),
            "n_clusters": int(len(sizes)),
            "n_ge2": int((sizes >= 2).sum()) if len(sizes) else 0,
            "n_ge5": int((sizes >= 5).sum()) if len(sizes) else 0,
            "n_ge20": int((sizes >= 20).sum()) if len(sizes) else 0,
            "max_size": int(sizes.max()) if len(sizes) else 0,
            "meta": idx.meta,
        }

    def list_saved_runs(self) -> dict[str, Any]:
        """List all saved ``*.npy`` label files in ``runs_dir`` alongside ``ablation_summary.csv``.

        Input:
            None.

        Output:
            dict[str, Any]: Dict with ``runs_dir``, ``current``, ``files`` (list of file entries
            with optional ``.meta.json`` metrics), and ``ablation_summary`` rows.

        Logic:
            1. Scan ``runs_dir.glob('*.npy')`` sorted newest-first and pair each with its sibling
               ``.meta.json`` if available.
            2. Parse ``ablation_summary.csv`` if present.
            3. Return structured JSON payload.
        """
        files: list[dict[str, Any]] = []
        for npy_p in sorted(
            self.runs_dir.glob("*.npy"), key=lambda p: p.stat().st_mtime, reverse=True
        ):
            meta_p = npy_p.with_suffix(".meta.json")
            meta: dict[str, Any] = {}
            if meta_p.exists():
                try:
                    with meta_p.open("r", encoding="utf-8") as f:
                        meta = json.load(f)
                except Exception:
                    meta = {}
            metrics = meta.get("metrics") or {}
            files.append(
                {
                    "filename": npy_p.name,
                    "path": str(npy_p.resolve()),
                    "size_mb": round(npy_p.stat().st_size / (1024.0 * 1024.0), 2),
                    "algorithm": meta.get("algorithm", ""),
                    "run_type": meta.get("run_type", ""),
                    "config_name": meta.get("config_name", npy_p.stem),
                    "window_minutes": meta.get("window_minutes"),
                    "n_clusters": metrics.get("n_clusters"),
                    "n_ge5": metrics.get("n_ge5"),
                    "intra_cos": metrics.get("intra_cos"),
                    "silhouette": metrics.get("silhouette"),
                    "top1_pct": metrics.get("top1_pct"),
                }
            )

        ablation_rows: list[dict[str, Any]] = []
        csv_p = self.runs_dir / SUMMARY_CSV_FILENAME
        if csv_p.exists():
            try:
                with csv_p.open("r", encoding="utf-8-sig", newline="") as f:
                    ablation_rows = list(csv.DictReader(f))
            except Exception:
                ablation_rows = []

        with self._lock:
            current = self._current_summary()

        return {
            "runs_dir": str(self.runs_dir),
            "dataset_dir": str(self.dataset_dir),
            "current": current,
            "files": files,
            "ablation_summary": ablation_rows,
        }

    def load_label_file(self, path_str: str) -> dict[str, Any]:
        """Load any saved ``.npy`` label file into active viewer state.

        Input:
            path_str (str): Filename inside ``runs_dir`` or absolute/relative path to a ``.npy`` file.

        Output:
            dict[str, Any]: Active run summary JSON produced by ``_current_summary()``.

        Logic:
            Resolve ``path_str`` (checking direct path first, then ``runs_dir / path_str``),
            validate ``.npy`` extension, build ``LoadedLabelIndex``, store under lock, and return summary.
        """
        raw = Path(path_str.strip())
        candidate = raw if raw.exists() else (self.runs_dir / raw)
        if not candidate.exists():
            raise FileNotFoundError(f"Không tìm thấy file nhãn: {path_str}")
        if candidate.suffix.lower() != ".npy":
            raise ValueError(f"Chỉ hỗ trợ file nhãn định dạng .npy, nhận được: {candidate.name}")

        with self._lock:
            self.loaded = build_loaded_label_index(
                self.dataset, candidate, dedup_index=self.dedup_index
            )
            return self._current_summary()

    def query_clusters(
        self,
        *,
        sort_by: Literal["hotness", "unique", "comments", "id"] = "hotness",
        min_size: int = 1,
        max_size: int = 0,
        cluster_id: Optional[int] = None,
        random_sample: int = 0,
        page: int = 1,
        page_size: int = 40,
        seed: Optional[int] = None,
    ) -> dict[str, Any]:
        """Filter, sort, and paginate clusters with lazy representative text previews.

        Input:
            sort_by (Literal['hotness', 'unique', 'comments', 'id']): Sort criterion:
                ``'hotness'`` (total posts incl. reposts desc), ``'unique'`` (distinct content desc),
                ``'comments'`` (total comments desc), or ``'id'`` (cluster ID asc).
            min_size (int): Minimum ``total_posts`` inclusive (default 1).
            max_size (int): Maximum ``total_posts`` inclusive (``<= 0`` means unbounded).
            cluster_id (Optional[int]): Exact cluster ID filter when provided.
            random_sample (int): When ``> 0``, return this many random clusters matching the filters.
            page (int): 1-based page number (default 1).
            page_size (int): Clusters per page (clamped to ``1 .. 100``, default 40).
            seed (Optional[int]): Optional RNG seed for random cluster sampling.

        Output:
            dict[str, Any]: Paginated payload ``{'total_matching', 'page', 'page_size', 'items'}``.

        Logic:
            1. Apply vectorized numpy masks over ``cluster_total_posts`` and optional ``cluster_id``.
            2. Either randomly sample ``random_sample`` positions or sort by ``sort_by`` and slice page.
            3. Lazily read ONLY the representative ``content`` strings of the visible page rows via
               ``dataset.read_post_rows`` and attach formatted time spans.
        """
        with self._lock:
            idx = self.loaded
            if idx is None or len(idx.cluster_ids) == 0:
                return {"total_matching": 0, "page": 1, "page_size": page_size, "items": []}

            mask = idx.cluster_total_posts >= max(1, int(min_size))
            if max_size > 0:
                mask &= idx.cluster_total_posts <= int(max_size)
            if cluster_id is not None:
                mask &= idx.cluster_ids == int(cluster_id)

            pos = np.flatnonzero(mask)
            total_matching = int(len(pos))
            if total_matching == 0:
                return {"total_matching": 0, "page": 1, "page_size": page_size, "items": []}

            p_size = max(1, min(100, int(page_size)))
            p_num = max(1, int(page))

            if random_sample > 0:
                rng = np.random.default_rng(seed)
                k_take = min(int(random_sample), total_matching)
                chosen = rng.choice(pos, size=k_take, replace=False)
                # Sort sampled clusters by hotness for readability
                chosen = chosen[np.argsort(idx.cluster_total_posts[chosen])[::-1]]
            else:
                if sort_by == "unique":
                    order = np.argsort(idx.cluster_unique_posts[pos], kind="mergesort")[::-1]
                elif sort_by == "comments":
                    order = np.argsort(idx.cluster_comments[pos], kind="mergesort")[::-1]
                elif sort_by == "id":
                    order = np.argsort(idx.cluster_ids[pos], kind="mergesort")
                else:  # hotness
                    order = np.argsort(idx.cluster_total_posts[pos], kind="mergesort")[::-1]
                ordered = pos[order]
                start = (p_num - 1) * p_size
                chosen = ordered[start : start + p_size]

            if len(chosen) == 0:
                return {
                    "total_matching": total_matching,
                    "page": p_num,
                    "page_size": p_size,
                    "items": [],
                }

            rep_indices = idx.cluster_rep_post[chosen].tolist()
            rep_rows = self.dataset.read_post_rows(rep_indices, columns=["content", "domain"])

            items: list[dict[str, Any]] = []
            for p_i, rec in zip(chosen.tolist(), rep_rows):
                txt = str(rec.get("content") or "").replace("\n", " ").strip()
                preview = txt[:135] + ("..." if len(txt) > 135 else "")
                items.append(
                    {
                        "cluster_id": int(idx.cluster_ids[p_i]),
                        "total_posts": int(idx.cluster_total_posts[p_i]),
                        "unique_posts": int(idx.cluster_unique_posts[p_i]),
                        "total_comments": int(idx.cluster_comments[p_i]),
                        "start_time": _format_utc_ms(int(idx.cluster_first_ts[p_i])),
                        "end_time": _format_utc_ms(int(idx.cluster_last_ts[p_i])),
                        "rep_domain": str(rec.get("domain") or ""),
                        "preview": preview,
                    }
                )

            return {
                "total_matching": total_matching,
                "page": p_num,
                "page_size": p_size,
                "items": items,
            }

    def get_cluster_posts(
        self,
        cluster_id: int,
        *,
        limit: int = 10,
        strategy: Literal["spread", "centroid", "head", "random"] = "spread",
        dedup_view: Literal["group", "all"] = "group",
        seed: int = 42,
    ) -> dict[str, Any]:
        """Lazily fetch post contents, cosine similarity to centroid, and repost counts for one cluster.

        Input:
            cluster_id (int): Target cluster ID.
            limit (int): Maximum posts to return (clamped to ``1 .. 200``, default 10).
            strategy (Literal['spread', 'centroid', 'head', 'random']): Post sampling strategy:
                - ``'spread'``: evenly spaced chronologically from earliest to latest;
                - ``'centroid'``: closest to the cluster's unit embedding centroid;
                - ``'head'``: earliest posts;
                - ``'random'``: random sample.
            dedup_view (Literal['group', 'all']):
                - ``'group'``: collapse exact reposts within this cluster to 1 card each with
                  ``repost_count_in_cluster`` badge (shows diverse content while preserving hotness);
                - ``'all'``: show every individual post occurrence.
            seed (int): RNG seed for ``'random'`` strategy.

        Output:
            dict[str, Any]: Cluster metadata plus ``posts`` list with full ``content``, timestamps,
            domain, sentiment, ``num_comments``, ``cosine_to_centroid``, and ``repost_count_in_cluster``.

        Logic:
            1. Lookup ``(s, e) = csr_offsets[cluster_id]`` to obtain chronological ``members``.
            2. If ``dedup_view == 'group'``, collapse members by ``dedup_index.post_to_global_unit``
               keeping the earliest post of each unique content and recording ``repost_count``.
            3. Estimate the cluster's unit centroid from up to 512 evenly spread members via
               ``read_post_embedding_rows``, pick ``limit`` posts per ``strategy``, compute exact
               ``cosine_to_centroid``, and lazily read full text rows from ``posts.parquet``.
        """
        with self._lock:
            idx = self.loaded
            if idx is None or int(cluster_id) not in idx.csr_offsets:
                raise KeyError(f"Cluster ID {cluster_id} không tồn tại trong file nhãn hiện tại.")

            s, e = idx.csr_offsets[int(cluster_id)]
            all_members = idx.csr_members[s:e]
            total_posts = int(len(all_members))

            units_all = self.dedup_index.post_to_global_unit
            repost_counts: dict[int, int] = {}
            if dedup_view == "group" and int(all_members[-1]) < len(units_all):
                unit_counts: Counter[int] = Counter()
                first_by_unit: dict[int, int] = {}
                for p_i in all_members.tolist():
                    u = int(units_all[p_i])
                    key_u = u if u >= 0 else -(p_i + 1)
                    unit_counts[key_u] += 1
                    if key_u not in first_by_unit:
                        first_by_unit[key_u] = p_i
                pool = np.asarray(list(first_by_unit.values()), dtype=np.int32)
                for key_u, rep_p in first_by_unit.items():
                    repost_counts[rep_p] = int(unit_counts[key_u])
                unique_posts = len(pool)
            else:
                pool = all_members
                if int(all_members[-1]) < len(units_all):
                    u_slice = units_all[all_members]
                    unique_posts = int(len(np.unique(u_slice[u_slice >= 0]))) or total_posts
                else:
                    unique_posts = total_posts

            k_take = min(max(1, min(200, int(limit))), len(pool))
            has_emb = (
                (self.dataset.post_embeddings is not None or self.dataset._post_emb_reader is not None)
                and self.dataset.manifest.posts_cursor > 0
                and int(pool.max()) < self.dataset.manifest.posts_cursor
            )

            centroid: Optional[np.ndarray] = None
            picked: Optional[np.ndarray] = None
            if has_emb:
                if len(pool) > 512:
                    ref_pos = np.linspace(0, len(pool) - 1, 512, dtype=np.int64)
                    ref_members = pool[ref_pos]
                else:
                    ref_members = pool
                ref_vecs = self.dataset.read_post_embedding_rows(
                    ref_members.tolist(), dtype=torch.float32
                ).numpy()
                ref_vecs = ref_vecs / np.maximum(
                    np.linalg.norm(ref_vecs, axis=1, keepdims=True), 1e-12
                )
                c_raw = ref_vecs.mean(axis=0)
                centroid = c_raw / max(float(np.linalg.norm(c_raw)), 1e-12)
                if strategy == "centroid":
                    sims = ref_vecs @ centroid
                    top_local = np.argsort(sims)[::-1][:k_take]
                    picked = ref_members[top_local]
                del ref_vecs

            if picked is None:
                if strategy == "head":
                    picked = pool[:k_take]
                elif strategy == "random":
                    rng = np.random.default_rng(seed)
                    picked = np.sort(rng.choice(pool, size=k_take, replace=False))
                else:  # spread
                    pos = np.linspace(0, len(pool) - 1, k_take, dtype=np.int64)
                    picked = pool[pos]

            cos_scores: list[Optional[float]]
            if centroid is not None:
                p_vecs = self.dataset.read_post_embedding_rows(
                    picked.tolist(), dtype=torch.float32
                ).numpy()
                p_vecs = p_vecs / np.maximum(
                    np.linalg.norm(p_vecs, axis=1, keepdims=True), 1e-12
                )
                cos_scores = [round(float(v), 4) for v in (p_vecs @ centroid).tolist()]
                del p_vecs
            else:
                cos_scores = [None] * len(picked)

            records = self.dataset.read_post_rows(
                picked.tolist(),
                columns=["id", "published_time", "domain", "sentiment_score", "num_comments", "content"],
            )
            ts_all = self.dataset.post_timestamps
            offsets = self.dataset.comment_offsets
            total_comments = int((offsets[all_members + 1] - offsets[all_members]).sum())

            posts_out: list[dict[str, Any]] = []
            for p_idx, cos_val, rec in zip(picked.tolist(), cos_scores, records):
                posts_out.append(
                    {
                        "post_idx": int(p_idx),
                        "id": str(rec.get("id") or ""),
                        "published_time": str(rec.get("published_time") or _format_utc_ms(int(ts_all[p_idx]))),
                        "domain": str(rec.get("domain") or ""),
                        "cosine_to_centroid": cos_val,
                        "sentiment_score": round(float(rec.get("sentiment_score") or 0.0), 3),
                        "num_comments": int(rec.get("num_comments") or 0),
                        "repost_count_in_cluster": int(repost_counts.get(int(p_idx), 1)),
                        "content": str(rec.get("content") or ""),
                    }
                )

            return {
                "cluster_id": int(cluster_id),
                "total_posts": total_posts,
                "unique_posts": unique_posts,
                "total_comments": total_comments,
                "start_time": _format_utc_ms(int(ts_all[all_members[0]])),
                "end_time": _format_utc_ms(int(ts_all[all_members[-1]])),
                "dedup_view": dedup_view,
                "strategy": strategy,
                "showing": len(posts_out),
                "posts": posts_out,
            }

    def get_post_comments(self, post_idx: int, *, limit: int = 50) -> list[dict[str, Any]]:
        """Lazily load comments attached to a single post via CSR ``comment_offsets``.

        Input:
            post_idx (int): Global 0-based post index.
            limit (int): Maximum comments returned (default 50).

        Output:
            list[dict[str, Any]]: Chronological comment dicts (``published_time``, ``sentiment_score``, ``content``).

        Logic:
            Call ``dataset.get_post_comments(post_idx, ...)`` under lock and format up to ``limit`` rows.
        """
        with self._lock:
            recs, _ = self.dataset.get_post_comments(
                int(post_idx),
                columns=["published_time", "sentiment_score", "content"],
                as_tensor=False,
            )
        out: list[dict[str, Any]] = []
        for rec in recs[: max(1, min(200, int(limit)))]:
            out.append(
                {
                    "published_time": str(rec.get("published_time") or ""),
                    "sentiment_score": round(float(rec.get("sentiment_score") or 0.0), 3),
                    "content": str(rec.get("content") or ""),
                }
            )
        return out


def create_viewer_server(
    backend: ClusterViewerBackend,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> ThreadingHTTPServer:
    """Create a configured ``ThreadingHTTPServer`` bound to ``(host, port)`` for the cluster viewer.

    Input:
        backend (ClusterViewerBackend): Initialized lazy viewer backend.
        host (str): Bind IP/hostname (default ``'127.0.0.1'``).
        port (int): TCP port (use ``0`` for an ephemeral free port in tests).

    Output:
        ThreadingHTTPServer: Ready-to-serve HTTP server instance.

    Logic:
        Attach a custom ``BaseHTTPRequestHandler`` subclass serving ``index.html`` at ``/`` and
        JSON REST endpoints ``/api/files``, ``/api/load``, ``/api/clusters``, ``/api/cluster/<id>``,
        and ``/api/post/<idx>/comments``.
    """
    html_bytes = _INDEX_HTML_PATH.read_bytes()

    class _ViewerHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            route = parsed.path.rstrip("/") or "/"
            qs = parse_qs(parsed.query)

            try:
                if route == "/" or route == "/index.html":
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(html_bytes)))
                    self.end_headers()
                    self.wfile.write(html_bytes)
                    return

                if route == "/api/files":
                    self._send_json(backend.list_saved_runs())
                    return

                if route == "/api/clusters":
                    sort_by = qs.get("sort_by", ["hotness"])[0]
                    min_size = int(qs.get("min_size", ["1"])[0])
                    max_size = int(qs.get("max_size", ["0"])[0])
                    cid_raw = qs.get("cluster_id", [""])[0].strip()
                    cid_val = int(cid_raw) if cid_raw != "" else None
                    random_sample = int(qs.get("random_sample", ["0"])[0])
                    page = int(qs.get("page", ["1"])[0])
                    page_size = int(qs.get("page_size", ["40"])[0])
                    seed_raw = qs.get("seed", [""])[0].strip()
                    seed_val = int(seed_raw) if seed_raw != "" else None
                    self._send_json(
                        backend.query_clusters(
                            sort_by=sort_by,  # type: ignore[arg-type]
                            min_size=min_size,
                            max_size=max_size,
                            cluster_id=cid_val,
                            random_sample=random_sample,
                            page=page,
                            page_size=page_size,
                            seed=seed_val,
                        )
                    )
                    return

                if route.startswith("/api/cluster/"):
                    cid = int(route.split("/api/cluster/", 1)[1])
                    limit = int(qs.get("limit", ["10"])[0])
                    strategy = qs.get("strategy", ["spread"])[0]
                    dedup_view = qs.get("dedup_view", ["group"])[0]
                    seed = int(qs.get("seed", ["42"])[0])
                    self._send_json(
                        backend.get_cluster_posts(
                            cid,
                            limit=limit,
                            strategy=strategy,  # type: ignore[arg-type]
                            dedup_view=dedup_view,  # type: ignore[arg-type]
                            seed=seed,
                        )
                    )
                    return

                if route.startswith("/api/post/") and route.endswith("/comments"):
                    mid = route[len("/api/post/") : -len("/comments")]
                    p_idx = int(mid)
                    limit = int(qs.get("limit", ["50"])[0])
                    self._send_json({"post_idx": p_idx, "comments": backend.get_post_comments(p_idx, limit=limit)})
                    return

                self._send_json({"error": f"Unknown route: {route}"}, status=HTTPStatus.NOT_FOUND)
            except KeyError as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.NOT_FOUND)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            route = parsed.path.rstrip("/")
            try:
                content_len = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(content_len) if content_len > 0 else b"{}"
                payload = json.loads(raw_body.decode("utf-8"))
                if route == "/api/load":
                    path_str = str(payload.get("path") or "").strip()
                    if not path_str:
                        raise ValueError("Thiếu tham số 'path' tới file nhãn .npy.")
                    self._send_json(backend.load_label_file(path_str))
                    return
                self._send_json({"error": f"Unknown POST route: {route}"}, status=HTTPStatus.NOT_FOUND)
            except FileNotFoundError as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.NOT_FOUND)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)

    return ThreadingHTTPServer((host, int(port)), _ViewerHandler)


def run_viewer_server(
    dataset_dir: str | Path,
    runs_dir: str | Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    preload_file: Optional[str | Path] = None,
    open_browser: bool = True,
) -> None:
    """Start the local Cluster Post Viewer Web UI and serve until Ctrl+C.

    Input:
        dataset_dir (str | Path): Prepared dataset directory.
        runs_dir (str | Path): Directory containing saved ``.npy`` label files.
        host (str): Host address to bind (default ``'127.0.0.1'``).
        port (int): Port number (default 8765).
        preload_file (Optional[str | Path]): Optional ``.npy`` label file to load on startup.
        open_browser (bool): Automatically open the URL in the default browser (default True).

    Output:
        None (blocks serving HTTP requests until interrupted).

    Logic:
        Initialize ``ClusterViewerBackend`` and ``ThreadingHTTPServer``, print the local URL,
        optionally launch the system browser, and clean up file handles on ``KeyboardInterrupt``.
    """
    backend = ClusterViewerBackend(dataset_dir, runs_dir, preload_file=preload_file)
    server = create_viewer_server(backend, host=host, port=port)
    actual_port = server.server_address[1]
    url = f"http://{host}:{actual_port}/"
    print(f"[Cluster Viewer] Đang chạy tại: {url}", flush=True)
    print(f"[Cluster Viewer] Dataset: {backend.dataset_dir}", flush=True)
    print(f"[Cluster Viewer] RunsDir: {backend.runs_dir}", flush=True)
    if backend.loaded is not None:
        print(f"[Cluster Viewer] Đã nạp sẵn: {backend.loaded.labels_path.name}", flush=True)
    print("[Cluster Viewer] Nhấn Ctrl+C để dừng server.", flush=True)

    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[Cluster Viewer] Đang đóng server...", flush=True)
    finally:
        server.server_close()
        backend.close()
