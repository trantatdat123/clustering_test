"""Windowed 2-level hierarchical clustering (Pillar B), ablation runner, and cluster post viewer.

Enables clustering all 304k+ high-dimensional (2048-dim) posts on low-RAM CPU
machines by executing 3 bounded-memory phases:
1. Phase 1: Local clustering per chronological time window (e.g. 30 minutes),
   extracting only core cluster prototypes (size >= ``min_local_size``) and
   immediately freeing each window's model buffers.
2. Phase 2: Global reclustering of the compact cross-day local prototypes to
   link recurring topics across all 24 hours into unified Global Cluster IDs.
3. Phase 3: Streaming nearest-centroid absorption of orphan/singleton posts
   across batches, preserving cross-window singletons while keeping RAM flat.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import gc
import math
from pathlib import Path
import time
from typing import Any, Callable, Literal, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score
import torch
import torch.nn.functional as F

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

from ..pipeline.dataset import PostCommentDataset
from ..pipeline.dedup import BOILERPLATE_LABEL, NOISE_LABEL, PostDedupIndex
from .base import ClustererFactory


@dataclass(slots=True)
class WindowStats:
    """Summary statistics recorded after processing one chronological time window."""

    window_idx: int
    start_idx: int
    end_idx: int
    window_start_ms: int
    window_end_ms: int
    n_posts: int
    n_local_clusters: int
    n_core_prototypes: int
    elapsed_sec: float


@dataclass
class HierarchicalClusterResult:
    """Full output of :func:`run_windowed_hierarchical_clustering`."""

    labels: np.ndarray
    n_global_core_clusters: int
    n_total_local_prototypes: int
    n_absorbed_orphans: int
    n_remaining_singletons: int
    window_history: list[WindowStats]
    elapsed_sec: float


def compute_window_prototypes(
    dataset: PostCommentDataset,
    w_start: int,
    w_end: int,
    local_labels: np.ndarray,
    *,
    row_indices: Optional[np.ndarray] = None,
    sample_weights: Optional[np.ndarray] = None,
    min_local_size: int = 2,
    batch_size: int = 512,
    normalize_prototypes: bool = True,
) -> Tuple[np.ndarray, np.ndarray, dict[int, int]]:
    """Compute weighted prototype centroids for core local clusters within ``[w_start, w_end)``.

    Input:
        dataset (PostCommentDataset): Open dataset supporting ``read_post_embedding_slice`` and
            ``read_post_embedding_rows``.
        w_start (int): Inclusive starting post index of the time window.
        w_end (int): Exclusive ending post index of the time window.
        local_labels (np.ndarray): 1D integer array of local cluster labels matching either
            ``[w_start, w_end)`` (when ``row_indices is None``) or ``row_indices`` (when provided).
        row_indices (Optional[np.ndarray]): Optional 1D int32 array of deduplicated global post
            indices inside the window. When None, reads contiguous slice ``[w_start, w_end)``.
        sample_weights (Optional[np.ndarray]): Optional 1D int32 multiplicity weights (event
            hotness counts) aligned with ``local_labels``. When None, each item has weight 1.
        min_local_size (int): Minimum weighted member count required for a local cluster to be
            promoted to Phase 2 as a prototype (default 2).
        batch_size (int): Maximum rows read per disk slice during centroid accumulation (default 512).
        normalize_prototypes (bool): L2-normalize each resulting prototype vector when True.

    Output:
        Tuple[np.ndarray, np.ndarray, dict[int, int]]:
            - ``prototypes``: float32 array of shape ``(M_w, D)``.
            - ``counts``: int32 array of shape ``(M_w,)`` holding weighted member counts per prototype.
            - ``cid_to_offset``: mapping from local ``cluster_id`` to row index ``0 .. M_w - 1``.

    Logic:
        1. Sum ``sample_weights`` (or unit counts) per non-negative ID in ``local_labels`` and keep
           IDs with ``weighted_count >= min_local_size`` in deterministic ascending ID order.
        2. Allocate a float64 accumulator ``sums`` of shape ``(M_w, D)`` and stream rows in
           ``batch_size`` slices via ``read_post_embedding_rows`` (or ``read_post_embedding_slice``),
           accumulating weighted vectors ``w_i * x_i`` via ``np.add.at``.
        3. Divide by weighted ``counts``, optionally L2-normalize each row, cast to float32, and return.
    """
    n_items = len(row_indices) if row_indices is not None else (w_end - w_start)
    lbl = np.asarray(local_labels, dtype=np.int64)
    if len(lbl) != n_items:
        raise ValueError(
            f"local_labels length ({len(lbl)}) must match item count ({n_items})."
        )
    if sample_weights is not None:
        weights = np.asarray(sample_weights, dtype=np.int64)
        if len(weights) != n_items:
            raise ValueError(
                f"sample_weights length ({len(weights)}) must match item count ({n_items})."
            )
    else:
        weights = None

    dim = int(dataset.embedding_dim or 0)
    if dim <= 0:
        raise RuntimeError("Dataset embedding_dim is unavailable.")

    counts_map: dict[int, int] = {}
    if weights is None:
        for c in lbl.tolist():
            if c >= 0:
                counts_map[c] = counts_map.get(c, 0) + 1
    else:
        for c, w in zip(lbl.tolist(), weights.tolist()):
            if c >= 0:
                counts_map[c] = counts_map.get(c, 0) + int(w)

    kept_cids = sorted(cid for cid, cnt in counts_map.items() if cnt >= min_local_size)
    m_w = len(kept_cids)
    if m_w == 0:
        return (
            np.empty((0, dim), dtype=np.float32),
            np.empty((0,), dtype=np.int32),
            {},
        )

    cid_to_offset = {cid: i for i, cid in enumerate(kept_cids)}
    counts = np.array([counts_map[cid] for cid in kept_cids], dtype=np.int32)
    sums = np.zeros((m_w, dim), dtype=np.float64)

    for rel_s in range(0, n_items, batch_size):
        rel_e = min(rel_s + batch_size, n_items)
        sub_lbl = lbl[rel_s:rel_e]
        target_rows = np.array(
            [cid_to_offset.get(int(c), -1) for c in sub_lbl.tolist()], dtype=np.int64
        )
        valid_mask = target_rows >= 0
        if not bool(valid_mask.any()):
            continue
        if row_indices is not None:
            sub_idx = row_indices[rel_s:rel_e][valid_mask]
            x_valid = dataset.read_post_embedding_rows(
                sub_idx.tolist(), dtype=torch.float32
            ).numpy()
            if weights is not None:
                w_valid = weights[rel_s:rel_e][valid_mask].astype(np.float64)[:, None]
                np.add.at(sums, target_rows[valid_mask], x_valid * w_valid)
            else:
                np.add.at(sums, target_rows[valid_mask], x_valid)
            del x_valid
        else:
            x_batch = dataset.read_post_embedding_slice(
                w_start + rel_s, w_start + rel_e, dtype=torch.float32
            ).numpy()
            if weights is not None:
                w_valid = weights[rel_s:rel_e][valid_mask].astype(np.float64)[:, None]
                np.add.at(sums, target_rows[valid_mask], x_batch[valid_mask] * w_valid)
            else:
                np.add.at(sums, target_rows[valid_mask], x_batch[valid_mask])
            del x_batch

    means = sums / np.maximum(counts[:, None].astype(np.float64), 1.0)
    if normalize_prototypes:
        norms = np.maximum(np.linalg.norm(means, axis=1, keepdims=True), 1e-12)
        means = means / norms
    return means.astype(np.float32, copy=False), counts, cid_to_offset


def merge_prototypes_globally(
    prototypes: np.ndarray,
    proto_counts: np.ndarray,
    *,
    method: Literal["ogmc", "dbstream"] = "ogmc",
    merge_params: Optional[dict[str, Any]] = None,
    normalize_centroids: bool = True,
) -> Tuple[np.ndarray, torch.Tensor]:
    """Merge local prototypes across all time windows into Global Macro-Clusters (Phase 2).

    Input:
        prototypes (np.ndarray): Float32 matrix of shape ``(M_total, D)`` from all windows.
        proto_counts (np.ndarray): Int32 weights of shape ``(M_total,)`` (posts per prototype).
        method (Literal['ogmc', 'dbstream']): Phase-2 global merging algorithm (default 'ogmc').
        merge_params (Optional[dict[str, Any]]): Hyperparameters forwarded to the Phase-2 clusterer.
        normalize_centroids (bool): L2-normalize final weighted global centroids when True.

    Output:
        Tuple[np.ndarray, torch.Tensor]:
            - ``proto_global_labels``: int32 array of shape ``(M_total,)`` in ``[0, K_global - 1]``.
            - ``global_centroids``: float32 CPU tensor of shape ``(K_global, D)``.

    Logic:
        1. Handle empty input immediately.
        2. Instantiate Phase-2 ``OGMC`` or ``DBSTREAM`` (with minimal decay for ``dbstream`` so
           morning prototypes are never forgotten before evening), feed ``prototypes`` in
           1024-row chunks, and predict raw cluster IDs.
        3. Promote any prototype assigned ``-1`` (unmerged with other windows) into its own
           standalone global cluster ID since it already represents ``>= min_local_size`` posts,
           then compact IDs to ``0 .. K_global - 1``.
        4. Compute sample-count-weighted global centroids, L2-normalize if enabled, free the
           Phase-2 model, and return.
    """
    m_total = int(prototypes.shape[0])
    dim = int(prototypes.shape[1]) if prototypes.ndim == 2 else 0
    if m_total == 0:
        return np.empty((0,), dtype=np.int32), torch.empty((0, dim), dtype=torch.float32)

    params = dict(merge_params or {})
    if method == "ogmc":
        cfg = {
            "dim": dim,
            "thr_f": 0.92,
            "thr_sc": 1.00,
            "thr_wc": 1.08,
            "ns_r": 2,
            "nc_r": 2,
            "normalize_inputs": True,
            "store_sample_indices": False,
            "assign_noise": True,
        }
        cfg.update(params)
        merger = ClustererFactory.create("ogmc", **cfg)
    elif method == "dbstream":
        cfg = {
            "r": 1.00,
            "decay_lambda": 1e-6,
            "t_gap": max(m_total + 10, 100_000),
            "w_min": 1.0,
            "alpha": 0.2,
            "assign_noise": True,
            "normalize_inputs": True,
        }
        cfg.update(params)
        merger = ClustererFactory.create("dbstream", **cfg)
    else:
        raise ValueError(f"Unsupported Phase-2 merge method {method!r}. Use 'ogmc' or 'dbstream'.")

    chunk = 1_024
    for s in range(0, m_total, chunk):
        e = min(s + chunk, m_total)
        merger.update_batch(torch.from_numpy(np.ascontiguousarray(prototypes[s:e], dtype=np.float32)))

    merger.recluster()
    raw_labels = np.empty(m_total, dtype=np.int64)
    for s in range(0, m_total, chunk):
        e = min(s + chunk, m_total)
        raw_labels[s:e] = merger.predict_batch(
            torch.from_numpy(np.ascontiguousarray(prototypes[s:e], dtype=np.float32))
        ).numpy()

    del merger
    gc.collect()

    # Compact non-negative IDs and give unmerged prototypes their own global cluster ID
    remap: dict[int, int] = {}
    proto_global = np.empty(m_total, dtype=np.int32)
    next_gid = 0
    for i, raw_cid in enumerate(raw_labels.tolist()):
        if raw_cid < 0:
            proto_global[i] = next_gid
            next_gid += 1
        else:
            gid = remap.get(raw_cid)
            if gid is None:
                gid = next_gid
                remap[raw_cid] = gid
                next_gid += 1
            proto_global[i] = gid

    k_global = next_gid
    weights = np.asarray(proto_counts, dtype=np.float64)
    cent_sums = np.zeros((k_global, dim), dtype=np.float64)
    cent_weights = np.zeros(k_global, dtype=np.float64)
    np.add.at(cent_sums, proto_global, prototypes.astype(np.float64) * weights[:, None])
    np.add.at(cent_weights, proto_global, weights)

    centroids = cent_sums / np.maximum(cent_weights[:, None], 1.0)
    if normalize_centroids:
        norms = np.maximum(np.linalg.norm(centroids, axis=1, keepdims=True), 1e-12)
        centroids = centroids / norms

    return proto_global, torch.from_numpy(centroids.astype(np.float32, copy=False))


@torch.no_grad()
def assign_orphans_streaming(
    dataset: PostCommentDataset,
    global_labels: np.ndarray,
    global_centroids: torch.Tensor,
    *,
    n_posts: int,
    assign_radius: float,
    keep_singletons: bool,
    candidate_indices: Optional[np.ndarray] = None,
    batch_size: int = 1_024,
    cent_chunk_size: int = 2_048,
) -> Tuple[int, int]:
    """Absorb unassigned/singleton posts into nearest Global Clusters in streaming batches (Phase 3).

    Input:
        dataset (PostCommentDataset): Open dataset for streaming embedding reads.
        global_labels (np.ndarray): Mutable int32 array of shape ``(n_posts,)`` where ``>= 0``
            marks already-assigned core posts, ``-1`` marks orphan/singleton candidates, and
            ``-2`` marks filtered boilerplate (never absorbed).
        global_centroids (torch.Tensor): L2-normalized global cluster centroids ``(K_global, D)``.
        n_posts (int): Total number of posts covered by ``global_labels``.
        assign_radius (float): Maximum L2 distance on the unit sphere to absorb an orphan into
            its nearest global centroid (``<= 0`` skips absorption).
        keep_singletons (bool): If True, assign remaining ``-1`` posts sequential singleton IDs
            starting at ``K_global``; if False, leave them labeled ``-1`` (noise).
        candidate_indices (Optional[np.ndarray]): Optional 1D int32 array of unique representative
            indices to inspect (skips redundant disk reads for exact reposts).
        batch_size (int): Maximum posts scanned per outer batch (default 1024).
        cent_chunk_size (int): Centroid block size for bounded-RAM GEMM (default 2048).

    Output:
        Tuple[int, int]: ``(n_absorbed_orphans, n_remaining_singletons)``.

    Logic:
        1. Build the candidate pool: either ``candidate_indices`` filtered to ``label == -1``, or
           all positions in ``[0, n_posts)`` with ``label == -1`` (strictly excluding ``-2``).
        2. Stream candidates in chunks of ``batch_size``, read embeddings via
           ``read_post_embedding_rows``, compute squared spherical distance
           ``max(0, 2 - 2 * (x @ C.T))`` in ``cent_chunk_size`` blocks, and absorb when
           ``min_d_sq <= assign_radius ** 2``.
        3. Count remaining ``label == -1`` entries in the candidate scope; if ``keep_singletons=True``,
           assign consecutive singleton IDs ``K_global .. K_global + n_remaining - 1``.
    """
    k_global = int(global_centroids.shape[0])
    n_absorbed = 0

    if candidate_indices is not None:
        cand_arr = np.asarray(candidate_indices, dtype=np.int64)
        cand_arr = cand_arr[(cand_arr >= 0) & (cand_arr < n_posts)]
        orphan_pool = cand_arr[global_labels[cand_arr] == NOISE_LABEL]
    else:
        orphan_pool = np.flatnonzero(global_labels[:n_posts] == NOISE_LABEL)

    if k_global > 0 and assign_radius > 0.0 and len(orphan_pool) > 0:
        cents = F.normalize(global_centroids.to(torch.float32), p=2.0, dim=1, eps=1e-12)
        radius_sq = float(assign_radius * assign_radius)

        for b_s in range(0, len(orphan_pool), batch_size):
            abs_orphans = orphan_pool[b_s : min(b_s + batch_size, len(orphan_pool))]
            x_orph = dataset.read_post_embedding_rows(abs_orphans.tolist(), dtype=torch.float32)
            x_orph = F.normalize(x_orph, p=2.0, dim=1, eps=1e-12)

            best_d_sq = torch.full((len(abs_orphans),), float("inf"), dtype=torch.float32)
            best_cid = torch.full((len(abs_orphans),), -1, dtype=torch.long)

            for c_s in range(0, k_global, cent_chunk_size):
                c_e = min(c_s + cent_chunk_size, k_global)
                d_sq = (2.0 - 2.0 * (x_orph @ cents[c_s:c_e].T)).clamp_min_(0.0)
                chunk_min, chunk_arg = d_sq.min(dim=1)
                improved = chunk_min < best_d_sq
                best_d_sq = torch.where(improved, chunk_min, best_d_sq)
                best_cid = torch.where(improved, chunk_arg + c_s, best_cid)
                del d_sq

            matched = (best_d_sq <= radius_sq).numpy()
            if bool(matched.any()):
                matched_idx = abs_orphans[matched]
                global_labels[matched_idx] = best_cid.numpy()[matched].astype(np.int32)
                n_absorbed += int(matched.sum())
            del x_orph

    if candidate_indices is not None:
        rem_idx = orphan_pool[global_labels[orphan_pool] == NOISE_LABEL]
    else:
        rem_idx = np.flatnonzero(global_labels[:n_posts] == NOISE_LABEL)
    n_remaining = int(len(rem_idx))
    if keep_singletons and n_remaining > 0:
        global_labels[rem_idx] = np.arange(
            k_global, k_global + n_remaining, dtype=np.int32
        )

    return n_absorbed, n_remaining


def run_windowed_hierarchical_clustering(
    dataset: PostCommentDataset,
    local_cluster_fn: Callable[..., np.ndarray],
    *,
    n_posts: Optional[int] = None,
    window_minutes: float = 30.0,
    min_local_size: int = 2,
    global_merge_method: Literal["ogmc", "dbstream"] = "ogmc",
    global_merge_params: Optional[dict[str, Any]] = None,
    orphan_assign_radius: float = 1.04,
    keep_singletons: bool = False,
    dedup_index: Optional[PostDedupIndex] = None,
    local_fn_accepts_indices: bool = False,
    batch_size: int = 512,
    save_labels_path: Optional[str | Path] = None,
    show_progress: bool = True,
) -> HierarchicalClusterResult:
    """Execute 3-phase Windowed Hierarchical Clustering across all posts with bounded RAM (Pillar B).

    Input:
        dataset (PostCommentDataset): Lazy dataset (recommended ``lazy=True, stream_embeddings=True``).
        local_cluster_fn (Callable[..., np.ndarray]): Callback receiving either
            ``(dataset, w_start, w_end)`` (default) or ``(dataset, unique_post_indices_1d)``
            (when ``local_fn_accepts_indices=True``) and returning a 1D integer label array.
        n_posts (Optional[int]): Leading posts to cluster (None = all ``manifest.posts_cursor``).
        window_minutes (float): Phase-1 time-window width in minutes (default 30.0 -> 48 windows/day).
        min_local_size (int): Minimum weighted local cluster size promoted to Phase 2 (default 2).
        global_merge_method (Literal['ogmc', 'dbstream']): Phase-2 global prototype merger.
        global_merge_params (Optional[dict[str, Any]]): Phase-2 merger hyperparameters.
        orphan_assign_radius (float): Phase-3 L2 absorption radius for orphan/singleton posts.
        keep_singletons (bool): Assign standalone IDs to unabsorbed posts (True) or keep ``-1`` (False).
        dedup_index (Optional[PostDedupIndex]): Optional boilerplate & exact-repost index preserving
            event hotness via multiplicity weights and map-back propagation.
        local_fn_accepts_indices (bool): When True, invokes ``local_cluster_fn(dataset, indices_1d)``.
        batch_size (int): Disk-read batch size for prototype accumulation & orphan pass (default 512).
        save_labels_path (Optional[str | Path]): If set, persist final int32 labels to this ``.npy`` file.
        show_progress (bool): Display a tqdm bar over Phase-1 time windows (default True).

    Output:
        HierarchicalClusterResult: Final global int32 labels (``>= 0`` cluster, ``-1`` noise,
        ``-2`` boilerplate), phase counts, window stats, and runtime.

    Logic:
        1. Partition ``[0, total_posts)`` into non-empty chronological windows using ``np.searchsorted``
           over ``dataset.post_timestamps``.
        2. Phase 1: For each window, optionally deduplicate via ``dedup_index.slice_window``, invoke
           ``local_cluster_fn``, extract weighted core prototypes via ``compute_window_prototypes``
           (preserving exact repost counts as event hotness), record temporary prototype indices,
           and call ``gc.collect()``.
        3. Phase 2: Stack all window prototypes and weighted counts, run ``merge_prototypes_globally``,
           and map core posts to global cluster IDs (propagating exact duplicates when ``dedup_index``
           is set so reposts across windows inherit core membership before Phase 3).
        4. Phase 3: Run ``assign_orphans_streaming`` on remaining ``-1`` unique candidates, propagate
           exact duplicates to restore full event hotness across all ``total_posts``, optionally save
           int32 ``.npy``, and return ``HierarchicalClusterResult``.
    """
    if window_minutes <= 0.0:
        raise ValueError(f"window_minutes must be > 0, got {window_minutes}.")
    if min_local_size < 1:
        raise ValueError(f"min_local_size must be >= 1, got {min_local_size}.")

    t_total_0 = time.perf_counter()
    max_avail = min(dataset.num_posts, int(dataset.manifest.posts_cursor))
    total_posts = max_avail if n_posts is None else min(int(n_posts), max_avail)
    if total_posts <= 0:
        empty = np.empty((0,), dtype=np.int32)
        return HierarchicalClusterResult(empty, 0, 0, 0, 0, [], 0.0)

    ts = dataset.post_timestamps
    step_ms = max(1, int(round(float(window_minutes) * 60_000.0)))

    windows: list[tuple[int, int, int, int, int]] = []
    cur = 0
    win_start_ms = int(ts[0])
    w_idx = 0
    while cur < total_posts:
        cur_ts = int(ts[cur])
        if cur_ts >= win_start_ms + step_ms:
            win_start_ms += ((cur_ts - win_start_ms) // step_ms) * step_ms
        win_end_ms = win_start_ms + step_ms
        w_end = int(np.searchsorted(ts, win_end_ms, side="left"))
        if w_end > total_posts:
            w_end = total_posts
        if w_end <= cur:
            w_end = cur + 1
        windows.append((w_idx, win_start_ms, win_end_ms, cur, w_end))
        w_idx += 1
        cur = w_end
        win_start_ms = win_end_ms

    # Phase 1: Local clustering per time window
    post_proto_idx = np.full(total_posts, NOISE_LABEL, dtype=np.int32)
    proto_blocks: list[np.ndarray] = []
    count_blocks: list[np.ndarray] = []
    window_history: list[WindowStats] = []
    proto_offset = 0

    win_iter: Any = (
        tqdm(windows, desc=f"Phase 1 ({len(windows)} windows)", unit="win")
        if (show_progress and tqdm is not None and len(windows) > 1)
        else windows
    )

    for w_i, ws_ms, we_ms, row_s, row_e in win_iter:
        tw0 = time.perf_counter()
        if dedup_index is not None:
            win_slice = dedup_index.slice_window(row_s, row_e)
            u_idx = win_slice.unique_post_indices
            rel_to_u = win_slice.rel_to_local_u
            bp_mask = rel_to_u == BOILERPLATE_LABEL
            if bool(bp_mask.any()):
                post_proto_idx[row_s:row_e][bp_mask] = BOILERPLATE_LABEL

            if len(u_idx) == 0:
                window_history.append(
                    WindowStats(
                        window_idx=w_i,
                        start_idx=row_s,
                        end_idx=row_e,
                        window_start_ms=ws_ms,
                        window_end_ms=we_ms,
                        n_posts=row_e - row_s,
                        n_local_clusters=0,
                        n_core_prototypes=0,
                        elapsed_sec=round(time.perf_counter() - tw0, 3),
                    )
                )
                continue

            if local_fn_accepts_indices:
                local_lbl_u = np.asarray(local_cluster_fn(dataset, u_idx), dtype=np.int64)
            else:
                local_lbl_full = np.asarray(local_cluster_fn(dataset, row_s, row_e), dtype=np.int64)
                local_lbl_u = local_lbl_full[u_idx - row_s]

            # Preserve event hotness: if an exact-repost group appeared >= min_local_size times
            # inside this window yet the local clusterer marked its single unique representative
            # as noise (-1), promote it to its own local cluster ID so Phase 2 can merge it.
            hot_noise = np.flatnonzero(
                (local_lbl_u < 0) & (win_slice.window_multiplicities >= min_local_size)
            )
            if len(hot_noise) > 0:
                next_loc_id = int(local_lbl_u.max()) + 1 if len(local_lbl_u) > 0 else 0
                if next_loc_id < 0:
                    next_loc_id = 0
                for pos_i in hot_noise.tolist():
                    local_lbl_u[pos_i] = next_loc_id
                    next_loc_id += 1

            n_local_valid = len({int(c) for c in local_lbl_u.tolist() if c >= 0})
            protos, counts, cid_to_off = compute_window_prototypes(
                dataset,
                row_s,
                row_e,
                local_lbl_u,
                row_indices=u_idx,
                sample_weights=win_slice.window_multiplicities,
                min_local_size=min_local_size,
                batch_size=batch_size,
                normalize_prototypes=True,
            )
            m_w = len(counts)
            if m_w > 0:
                proto_blocks.append(protos)
                count_blocks.append(counts)
                u_mapped = np.array(
                    [
                        (proto_offset + cid_to_off[int(c)]) if int(c) in cid_to_off else NOISE_LABEL
                        for c in local_lbl_u.tolist()
                    ],
                    dtype=np.int32,
                )
                valid_rel = rel_to_u >= 0
                win_proto_view = post_proto_idx[row_s:row_e]
                win_proto_view[valid_rel] = u_mapped[rel_to_u[valid_rel]]
                proto_offset += m_w
            del local_lbl_u, win_slice
        else:
            if local_fn_accepts_indices:
                idx_arr = np.arange(row_s, row_e, dtype=np.int32)
                local_lbl = np.asarray(local_cluster_fn(dataset, idx_arr), dtype=np.int64)
            else:
                local_lbl = np.asarray(local_cluster_fn(dataset, row_s, row_e), dtype=np.int64)
            n_local_valid = len({int(c) for c in local_lbl.tolist() if c >= 0})

            protos, counts, cid_to_off = compute_window_prototypes(
                dataset,
                row_s,
                row_e,
                local_lbl,
                min_local_size=min_local_size,
                batch_size=batch_size,
                normalize_prototypes=True,
            )
            m_w = len(counts)
            if m_w > 0:
                proto_blocks.append(protos)
                count_blocks.append(counts)
                mapped = np.array(
                    [
                        (proto_offset + cid_to_off[int(c)]) if int(c) in cid_to_off else NOISE_LABEL
                        for c in local_lbl.tolist()
                    ],
                    dtype=np.int32,
                )
                post_proto_idx[row_s:row_e] = mapped
                proto_offset += m_w
            del local_lbl

        window_history.append(
            WindowStats(
                window_idx=w_i,
                start_idx=row_s,
                end_idx=row_e,
                window_start_ms=ws_ms,
                window_end_ms=we_ms,
                n_posts=row_e - row_s,
                n_local_clusters=n_local_valid,
                n_core_prototypes=m_w,
                elapsed_sec=round(time.perf_counter() - tw0, 3),
            )
        )
        gc.collect()

    # Phase 2: Global reclustering of compact local prototypes
    dim = int(dataset.embedding_dim or 0)
    if proto_blocks:
        all_protos = np.vstack(proto_blocks)
        all_counts = np.concatenate(count_blocks)
        del proto_blocks, count_blocks
        proto_global_labels, global_centroids = merge_prototypes_globally(
            all_protos,
            all_counts,
            method=global_merge_method,
            merge_params=global_merge_params,
            normalize_centroids=True,
        )
        del all_protos, all_counts
    else:
        proto_global_labels = np.empty((0,), dtype=np.int32)
        global_centroids = torch.empty((0, dim), dtype=torch.float32)

    n_global_core = int(global_centroids.shape[0])
    global_labels = np.full(total_posts, NOISE_LABEL, dtype=np.int32)
    bp_all_mask = post_proto_idx == BOILERPLATE_LABEL
    if bool(bp_all_mask.any()):
        global_labels[bp_all_mask] = BOILERPLATE_LABEL
    core_mask = post_proto_idx >= 0
    if bool(core_mask.any()):
        global_labels[core_mask] = proto_global_labels[post_proto_idx[core_mask]]
    del post_proto_idx, proto_global_labels, core_mask, bp_all_mask
    gc.collect()

    # Pre-Phase-3 duplicate propagation so any repost already in a core cluster lifts its earlier copy
    candidate_indices: Optional[np.ndarray] = None
    if dedup_index is not None:
        global_labels = dedup_index.propagate_exact_duplicates(global_labels)
        candidate_indices = dedup_index.unit_rep_post_idx[
            dedup_index.unit_rep_post_idx < total_posts
        ]

    # Phase 3: Streaming orphan / singleton absorption
    n_absorbed, n_remaining = assign_orphans_streaming(
        dataset,
        global_labels,
        global_centroids,
        n_posts=total_posts,
        assign_radius=orphan_assign_radius,
        keep_singletons=keep_singletons,
        candidate_indices=candidate_indices,
        batch_size=max(batch_size, 1_024),
    )
    del global_centroids
    gc.collect()

    if dedup_index is not None:
        global_labels = dedup_index.propagate_exact_duplicates(global_labels)
        n_remaining = int((global_labels == NOISE_LABEL).sum()) if not keep_singletons else n_remaining

    if save_labels_path is not None:
        save_p = Path(save_labels_path)
        save_p.parent.mkdir(parents=True, exist_ok=True)
        np.save(save_p, global_labels)

    return HierarchicalClusterResult(
        labels=global_labels,
        n_global_core_clusters=n_global_core,
        n_total_local_prototypes=proto_offset,
        n_absorbed_orphans=n_absorbed,
        n_remaining_singletons=n_remaining,
        window_history=window_history,
        elapsed_sec=round(time.perf_counter() - t_total_0, 2),
    )


def compute_sampled_cluster_cohesion(
    dataset: PostCommentDataset,
    labels: np.ndarray,
    *,
    max_eval_samples: int = 2_000,
    min_cluster_size: int = 2,
    seed: int = 42,
) -> dict[str, float]:
    """Compute bounded-RAM unsupervised cluster cohesion metrics (intra-cosine & silhouette).

    Input:
        dataset (PostCommentDataset): Open dataset supporting ``read_post_embedding_rows``.
        labels (np.ndarray): 1D integer cluster labels (``< 0`` treated as noise).
        max_eval_samples (int): Maximum assigned posts sampled for evaluation (default 2000).
        min_cluster_size (int): Minimum cluster size included in evaluation (default 2).
        seed (int): Random seed for reproducible sampling.

    Output:
        dict[str, float]: ``{'mean_intra_cosine': float, 'sampled_silhouette': float}``
        (``nan`` when fewer than 2 valid multi-post clusters exist).

    Logic:
        1. Identify posts belonging to clusters with ``size >= min_cluster_size``.
        2. Sample up to ``max_eval_samples`` post indices, load their embeddings via
           ``read_post_embedding_rows``, and L2-normalize.
        3. Compute each cluster's unit centroid on the sampled subset to obtain
           ``mean_intra_cosine``, and compute ``silhouette_score(..., metric='cosine')``
           whenever ``2 <= n_unique_sampled_clusters < n_sampled``.
    """
    y = np.asarray(labels, dtype=np.int64)
    counts = Counter(int(c) for c in y.tolist() if c >= 0)
    valid_cids = {cid for cid, cnt in counts.items() if cnt >= min_cluster_size}
    if len(valid_cids) < 2:
        return {"mean_intra_cosine": float("nan"), "sampled_silhouette": float("nan")}

    cand_indices = np.array(
        [i for i, cid in enumerate(y.tolist()) if cid in valid_cids], dtype=np.int64
    )
    if len(cand_indices) < 4:
        return {"mean_intra_cosine": float("nan"), "sampled_silhouette": float("nan")}

    rng = np.random.default_rng(seed)
    if len(cand_indices) > max_eval_samples:
        chosen = np.sort(rng.choice(cand_indices, size=max_eval_samples, replace=False))
    else:
        chosen = cand_indices

    y_sub = y[chosen]
    # Keep only clusters appearing >= 2 times in the sampled subset so intra-cluster cohesion is meaningful
    sub_counts = Counter(y_sub.tolist())
    keep_mask = np.array([sub_counts[int(c)] >= 2 for c in y_sub.tolist()], dtype=bool)
    chosen = chosen[keep_mask]
    y_sub = y_sub[keep_mask]
    unique_sub = np.unique(y_sub)
    if len(unique_sub) < 2 or len(chosen) <= len(unique_sub):
        return {"mean_intra_cosine": float("nan"), "sampled_silhouette": float("nan")}

    vecs = dataset.read_post_embedding_rows(chosen.tolist(), dtype=torch.float32).numpy()
    norms = np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-12)
    vecs = vecs / norms

    intra_sims: list[float] = []
    for cid in unique_sub.tolist():
        members = vecs[y_sub == cid]
        c_vec = members.mean(axis=0)
        c_norm = max(float(np.linalg.norm(c_vec)), 1e-12)
        c_vec = c_vec / c_norm
        intra_sims.extend((members @ c_vec).tolist())

    mean_intra = float(np.mean(intra_sims)) if intra_sims else float("nan")
    sil = float(silhouette_score(vecs, y_sub, metric="cosine"))
    return {
        "mean_intra_cosine": round(mean_intra, 4),
        "sampled_silhouette": round(sil, 4),
    }


def run_hyperparameter_ablation(
    dataset: PostCommentDataset,
    algo_name: str,
    param_grid: Sequence[dict[str, Any]],
    runner_fn: Callable[[PostCommentDataset, int, dict[str, Any]], np.ndarray],
    *,
    ablation_n_posts: int = 15_000,
    eval_cohesion: bool = True,
    max_eval_samples: int = 1_500,
    rss_fn: Optional[Callable[[], float]] = None,
) -> pd.DataFrame:
    """Run a structured low-RAM hyperparameter ablation study for a clustering algorithm.

    Input:
        dataset (PostCommentDataset): Open lazy dataset.
        algo_name (str): Algorithm display name.
        param_grid (Sequence[dict[str, Any]]): List of hyperparameter dicts to evaluate
            (optional ``'config_name'`` key labels each ablation variant).
        runner_fn (Callable[[PostCommentDataset, int, dict[str, Any]], np.ndarray]):
            Executes one config on ``ablation_n_posts`` leading posts and returns 1D int32 labels.
        ablation_n_posts (int): Leading posts used for ablation comparison (default 15,000).
        eval_cohesion (bool): Compute ``mean_intra_cosine`` and ``sampled_silhouette`` per config.
        max_eval_samples (int): Sample cap passed to ``compute_sampled_cluster_cohesion``.
        rss_fn (Optional[Callable[[], float]]): Optional callback returning current process RSS (MiB).

    Output:
        pd.DataFrame: Summary table comparing every hyperparameter config on cluster counts,
        concentration, effective clusters ``exp(H)``, noise %, cohesion, runtime, and peak RSS.

    Logic:
        1. Clamp ``n_eval = min(ablation_n_posts, dataset.manifest.posts_cursor)``.
        2. For each config in ``param_grid``: run ``runner_fn``, measure elapsed seconds & RSS,
           compute standardized cluster-count metrics and optional cohesion, append row, and
           immediately free ``labels`` + ``gc.collect()`` before the next config.
    """
    n_eval = min(int(ablation_n_posts), int(dataset.manifest.posts_cursor))
    rows: list[dict[str, Any]] = []

    for idx, cfg in enumerate(param_grid):
        cfg_copy = dict(cfg)
        cfg_name = str(cfg_copy.pop("config_name", f"cfg_{idx + 1}"))

        t0 = time.perf_counter()
        labels = np.asarray(runner_fn(dataset, n_eval, cfg_copy), dtype=np.int32)
        elapsed = time.perf_counter() - t0
        rss_mb = float(rss_fn()) if rss_fn is not None else float("nan")

        n_total = len(labels)
        n_noise = int((labels < 0).sum())
        valid = labels[labels >= 0]
        n_assigned = len(valid)
        counts_map = Counter(valid.tolist())
        sizes = np.array(sorted(counts_map.values(), reverse=True), dtype=np.int32)
        n_clusters = len(sizes)

        if n_clusters > 0 and n_assigned > 0:
            probs = sizes / float(n_assigned)
            eff_h = float(math.exp(-np.sum(probs * np.log(np.maximum(probs, 1e-15)))))
            med_s = float(np.median(sizes))
            max_s = int(sizes[0])
            top1_pct = float(sizes[0] / max(n_total, 1) * 100.0)
        else:
            eff_h = med_s = top1_pct = 0.0
            max_s = 0

        cohesion = (
            compute_sampled_cluster_cohesion(
                dataset, labels, max_eval_samples=max_eval_samples
            )
            if eval_cohesion
            else {"mean_intra_cosine": float("nan"), "sampled_silhouette": float("nan")}
        )

        row: dict[str, Any] = {"algorithm": algo_name, "config": cfg_name}
        for k, v in cfg_copy.items():
            row[k] = v
        row.update(
            {
                "n_clusters": n_clusters,
                "n_ge2": int((sizes >= 2).sum()) if n_clusters > 0 else 0,
                "n_ge5": int((sizes >= 5).sum()) if n_clusters > 0 else 0,
                "n_ge20": int((sizes >= 20).sum()) if n_clusters > 0 else 0,
                "exp_H": round(eff_h, 2),
                "noise_pct": round(n_noise / max(n_total, 1) * 100.0, 2),
                "median_size": round(med_s, 1),
                "max_size": max_s,
                "top1_pct": round(top1_pct, 2),
                "intra_cos": cohesion["mean_intra_cosine"],
                "silhouette": cohesion["sampled_silhouette"],
                "sec": round(elapsed, 2),
                "rss_mb": round(rss_mb, 1) if not math.isnan(rss_mb) else float("nan"),
            }
        )
        rows.append(row)
        del labels, valid, sizes
        gc.collect()

    return pd.DataFrame(rows)


def inspect_cluster_posts(
    dataset: PostCommentDataset,
    labels_or_path: Union[np.ndarray, str, Path],
    *,
    cluster_ids: Optional[Sequence[int]] = None,
    select_mode: Literal["top", "random", "medium", "small"] = "random",
    n_clusters: int = 3,
    n_posts_per_cluster: int = 8,
    sample_strategy: Literal["spread", "random", "head", "centroid"] = "spread",
    min_cluster_size: int = 5,
    max_chars: Optional[int] = 280,
    seed: int = 42,
) -> pd.DataFrame:
    """Lazily inspect 5-10 posts belonging to arbitrary (specified or sampled) clusters.

    Input:
        dataset (PostCommentDataset): Open lazy dataset.
        labels_or_path (np.ndarray | str | Path): 1D cluster label array or path to saved ``.npy``.
        cluster_ids (Optional[Sequence[int]]): Explicit cluster IDs to inspect (e.g. ``[12, 45]``);
            when None, selects ``n_clusters`` automatically via ``select_mode``.
        select_mode (Literal['top', 'random', 'medium', 'small']): Cluster selection mode when
            ``cluster_ids`` is None:
            - ``'top'``: largest clusters;
            - ``'random'``: random clusters with ``size >= min_cluster_size``;
            - ``'medium'``: random clusters with ``min_cluster_size <= size <= 50``;
            - ``'small'``: random clusters with ``2 <= size < max(min_cluster_size, 5)``.
        n_clusters (int): Number of clusters to display when ``cluster_ids`` is None (default 3).
        n_posts_per_cluster (int): Posts to display per cluster (e.g. 5-10, default 8).
        sample_strategy (Literal['spread', 'random', 'head', 'centroid']):
            - ``'spread'``: evenly spaced chronologically from earliest to latest post in cluster;
            - ``'random'``: random subset inside the cluster;
            - ``'head'``: earliest posts in the cluster;
            - ``'centroid'``: posts closest to the cluster's unit embedding centroid.
        min_cluster_size (int): Minimum cluster size for automatic selection (default 5).
        max_chars (Optional[int]): Maximum content characters shown per post (None = full text).
        seed (int): Random seed for reproducible sampling.

    Output:
        pd.DataFrame: Table with columns ``['cluster_id', 'cluster_size', 'post_idx',
        'published_time', 'domain', 'cosine_to_centroid', 'sentiment_score',
        'num_comments', 'content']``.

    Logic:
        1. Load ``labels`` (via ``np.load(...)`` if a path is passed; 304k int32 is only ~1.2 MB).
        2. Resolve target ``cluster_ids`` either from the explicit list or via ``select_mode``.
        3. For each target cluster, find member post indices, estimate the cluster's unit
           centroid on at most 512 sampled members (to stay < 4 MB RAM even for mega-clusters),
           select up to ``n_posts_per_cluster`` indices per ``sample_strategy``, compute exact
           ``cosine_to_centroid``, and lazily read ONLY those post rows from ``posts.parquet``.
    """
    if isinstance(labels_or_path, (str, Path)):
        labels_arr = np.load(Path(labels_or_path))
    else:
        labels_arr = np.asarray(labels_or_path)

    valid_labels = labels_arr[labels_arr >= 0]
    counts_map = Counter(valid_labels.tolist())
    rng = np.random.default_rng(seed)

    if cluster_ids is not None:
        chosen_cids = [int(c) for c in cluster_ids if int(c) in counts_map]
    else:
        if select_mode == "top":
            chosen_cids = [cid for cid, _ in counts_map.most_common(n_clusters)]
        elif select_mode == "medium":
            pool = [cid for cid, cnt in counts_map.items() if min_cluster_size <= cnt <= 50]
            if not pool:
                pool = [cid for cid, cnt in counts_map.items() if cnt >= 2]
            chosen_cids = (
                rng.choice(pool, size=min(n_clusters, len(pool)), replace=False).tolist()
                if pool
                else []
            )
        elif select_mode == "small":
            upper = max(min_cluster_size, 5)
            pool = [cid for cid, cnt in counts_map.items() if 2 <= cnt <= upper]
            chosen_cids = (
                rng.choice(pool, size=min(n_clusters, len(pool)), replace=False).tolist()
                if pool
                else []
            )
        else:  # "random"
            pool = [cid for cid, cnt in counts_map.items() if cnt >= min_cluster_size]
            if not pool:
                pool = [cid for cid, cnt in counts_map.items() if cnt >= 2]
            chosen_cids = (
                rng.choice(pool, size=min(n_clusters, len(pool)), replace=False).tolist()
                if pool
                else []
            )

    out_rows: list[dict[str, Any]] = []
    has_emb = (
        (dataset.post_embeddings is not None or dataset._post_emb_reader is not None)
        and dataset.manifest.posts_cursor > 0
    )

    for cid in chosen_cids:
        members = np.flatnonzero(labels_arr == cid)
        c_size = int(len(members))
        if c_size == 0:
            continue

        k_take = min(int(n_posts_per_cluster), c_size)

        # Estimate cluster centroid from <= 512 evenly spread members for O(1) RAM
        centroid: Optional[np.ndarray] = None
        if has_emb and int(members.max()) < dataset.manifest.posts_cursor:
            if c_size > 512:
                ref_pos = np.linspace(0, c_size - 1, 512, dtype=np.int64)
                ref_members = members[ref_pos]
            else:
                ref_members = members
            ref_vecs = dataset.read_post_embedding_rows(ref_members.tolist(), dtype=torch.float32).numpy()
            ref_vecs = ref_vecs / np.maximum(np.linalg.norm(ref_vecs, axis=1, keepdims=True), 1e-12)
            c_raw = ref_vecs.mean(axis=0)
            centroid = c_raw / max(float(np.linalg.norm(c_raw)), 1e-12)
            if sample_strategy == "centroid":
                sims_ref = ref_vecs @ centroid
                top_local = np.argsort(sims_ref)[::-1][:k_take]
                picked = ref_members[top_local]
            else:
                picked = None
            del ref_vecs
        else:
            picked = None

        if picked is None:
            if sample_strategy == "head":
                picked = members[:k_take]
            elif sample_strategy == "random":
                picked = np.sort(rng.choice(members, size=k_take, replace=False))
            else:  # "spread" (or fallback when embeddings unavailable)
                pos = np.linspace(0, c_size - 1, k_take, dtype=np.int64)
                picked = members[pos]

        # Compute exact cosine_to_centroid for the picked 5-10 posts
        cos_scores: list[Optional[float]]
        if centroid is not None:
            p_vecs = dataset.read_post_embedding_rows(picked.tolist(), dtype=torch.float32).numpy()
            p_vecs = p_vecs / np.maximum(np.linalg.norm(p_vecs, axis=1, keepdims=True), 1e-12)
            cos_scores = [round(float(v), 4) for v in (p_vecs @ centroid).tolist()]
            del p_vecs
        else:
            cos_scores = [None] * len(picked)

        records = dataset.read_post_rows(
            picked.tolist(),
            columns=["published_time", "domain", "sentiment_score", "num_comments", "content"],
        )
        for p_idx, cos_val, rec in zip(picked.tolist(), cos_scores, records):
            txt = str(rec.get("content") or "").replace("\n", " ")
            if max_chars is not None and len(txt) > max_chars:
                txt = txt[:max_chars] + "..."
            out_rows.append(
                {
                    "cluster_id": int(cid),
                    "cluster_size": c_size,
                    "post_idx": int(p_idx),
                    "published_time": rec.get("published_time", ""),
                    "domain": rec.get("domain", ""),
                    "cosine_to_centroid": cos_val,
                    "sentiment_score": round(float(rec.get("sentiment_score") or 0.0), 3),
                    "num_comments": int(rec.get("num_comments") or 0),
                    "content": txt,
                }
            )

    return pd.DataFrame(out_rows)
