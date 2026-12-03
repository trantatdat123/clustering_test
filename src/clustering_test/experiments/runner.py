"""Standalone low-RAM ablation and clustering experiment runner (no Jupyter notebooks).

Runs systematic hyperparameter ablation and chronological chunk-size (``window_minutes``)
ablation across all 5 clustering algorithms on up to 304,539+ posts in raw 2048-dim space,
persisting every run's compact int32 label array (``.npy``), sidecar metadata (``.meta.json``),
and cumulative ``ablation_summary.csv``.
"""

from __future__ import annotations

from collections import Counter
import csv
import ctypes
from ctypes import wintypes
from datetime import datetime, timezone
import gc
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Callable, Literal, Optional, Sequence

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import numpy as np
from scipy.stats import chi2
from sklearn.decomposition import IncrementalPCA
import torch

from ..clustering import (
    ClustererFactory,
    compute_sampled_cluster_cohesion,
    run_windowed_hierarchical_clustering,
    simple_tokenize,
)
from ..pipeline.dataset import PostCommentDataset
from ..pipeline.dedup import (
    BOILERPLATE_LABEL,
    NOISE_LABEL,
    PostDedupIndex,
    build_post_dedup_index,
)

ALL_ALGORITHMS: tuple[str, ...] = ("ogmc", "dbstream", "igmm", "sdedpmm", "gaussian_lda")
SUMMARY_CSV_FILENAME = "ablation_summary.csv"

_SAFE_TAG_RE = re.compile(r"[^a-zA-Z0-9_.-]+")


def _sanitize_tag(raw: str) -> str:
    """Convert an arbitrary label into a filesystem-safe filename component.

    Input:
        raw (str): Raw tag string.

    Output:
        str: Sanitized ASCII token safe for Windows/POSIX filenames.

    Logic:
        Replace disallowed characters with '_' and strip leading/trailing underscores.
    """
    cleaned = _SAFE_TAG_RE.sub("_", str(raw).strip()).strip("_")
    return cleaned or "run"


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write a UTF-8 JSON file using a temporary sibling file.

    Input:
        path (Path): Destination JSON path.
        payload (dict[str, Any]): JSON-serializable mapping.

    Output:
        None.

    Logic:
        Write to ``path + '.tmp'`` and atomically swap into place via ``os.replace``.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, path)


def get_process_memory_mb() -> tuple[float, float]:
    """Measure current and peak physical RAM (RSS / Working Set) of this process in MiB.

    Input:
        None.

    Output:
        tuple[float, float]: ``(current_rss_mb, peak_rss_mb)``.

    Logic:
        On Windows, query Win32 ``GetProcessMemoryInfo`` with explicit 64-bit ``wintypes.HANDLE``
        prototypes; on POSIX, query ``resource.getrusage(RUSAGE_SELF).ru_maxrss``.
    """
    if os.name == "nt":
        class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        get_proc = ctypes.windll.kernel32.GetCurrentProcess
        get_proc.restype = wintypes.HANDLE
        get_mem = ctypes.windll.psapi.GetProcessMemoryInfo
        get_mem.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(_PROCESS_MEMORY_COUNTERS),
            wintypes.DWORD,
        ]
        get_mem.restype = wintypes.BOOL
        counters = _PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(counters)
        if get_mem(get_proc(), ctypes.byref(counters), counters.cb):
            denom = 1024.0 * 1024.0
            return float(counters.WorkingSetSize) / denom, float(counters.PeakWorkingSetSize) / denom
        return 0.0, 0.0

    import resource

    rss_raw = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    mb = rss_raw / (1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0)
    return mb, mb


def default_hyperparam_grids() -> dict[str, list[dict[str, Any]]]:
    """Return structured default hyperparameter ablation grids for all 5 algorithms.

    Input:
        None.

    Output:
        dict[str, list[dict[str, Any]]]: Mapping from canonical algorithm key
        (``'ogmc'``, ``'dbstream'``, ``'igmm'``, ``'sdedpmm'``, ``'gaussian_lda'``) to a list of
        independent hyperparameter dicts, each labeled with ``'config_name'``.

    Logic:
        Construct calibrated parameter sweeps spanning tight -> balanced -> loose clustering
        regimes based on empirical 2048-dim unit-sphere distances (1-NN median ~1.10, p25 ~0.93).
    """
    return {
        "ogmc": [
            {"config_name": "tight_0.84", "thr_f": 0.84, "thr_sc": 0.92, "thr_wc": 1.00, "ns_r": 4, "nc_r": 4},
            {"config_name": "bal_0.90", "thr_f": 0.90, "thr_sc": 0.98, "thr_wc": 1.06, "ns_r": 4, "nc_r": 4},
            {"config_name": "mid_0.94", "thr_f": 0.94, "thr_sc": 1.02, "thr_wc": 1.10, "ns_r": 4, "nc_r": 4},
            {"config_name": "loose_1.00", "thr_f": 1.00, "thr_sc": 1.08, "thr_wc": 1.14, "ns_r": 4, "nc_r": 4},
            {"config_name": "nsr8_0.90", "thr_f": 0.90, "thr_sc": 0.98, "thr_wc": 1.06, "ns_r": 8, "nc_r": 8},
        ],
        "dbstream": [
            {"config_name": "r0.82_a0.30", "r": 0.82, "w_min": 2.0, "alpha": 0.30, "decay_lambda": 0.0005},
            {"config_name": "r0.88_a0.30", "r": 0.88, "w_min": 2.0, "alpha": 0.30, "decay_lambda": 0.0005},
            {"config_name": "r0.94_a0.30", "r": 0.94, "w_min": 2.0, "alpha": 0.30, "decay_lambda": 0.0005},
            {"config_name": "r1.00_a0.30", "r": 1.00, "w_min": 2.0, "alpha": 0.30, "decay_lambda": 0.0005},
            {"config_name": "r0.88_w4.0", "r": 0.88, "w_min": 4.0, "alpha": 0.30, "decay_lambda": 0.0005},
            {"config_name": "r0.88_a0.40", "r": 0.88, "w_min": 2.0, "alpha": 0.40, "decay_lambda": 0.0005},
        ],
        "igmm": [
            {"config_name": "k6_d24", "pca_dim": 24, "k_local": 6, "de1_large": 6.0, "de2_large": 12.0},
            {"config_name": "k10_d24", "pca_dim": 24, "k_local": 10, "de1_large": 6.0, "de2_large": 12.0},
            {"config_name": "k15_d24", "pca_dim": 24, "k_local": 15, "de1_large": 6.0, "de2_large": 12.0},
            {"config_name": "strict_de", "pca_dim": 24, "k_local": 10, "de1_large": 4.0, "de2_large": 8.0},
            {"config_name": "k10_d16", "pca_dim": 16, "k_local": 10, "de1_large": 6.0, "de2_large": 12.0},
            {"config_name": "k10_d32", "pca_dim": 32, "k_local": 10, "de1_large": 6.0, "de2_large": 12.0},
        ],
        "sdedpmm": [
            {"config_name": "a0.01_b0.01", "alpha": 0.01, "beta": 0.01, "sentiment_weight": 1.0, "max_clusters": 300},
            {"config_name": "a0.05_b0.01", "alpha": 0.05, "beta": 0.01, "sentiment_weight": 1.0, "max_clusters": 300},
            {"config_name": "a0.20_b0.01", "alpha": 0.20, "beta": 0.01, "sentiment_weight": 1.0, "max_clusters": 300},
            {"config_name": "a0.05_b0.002", "alpha": 0.05, "beta": 0.002, "sentiment_weight": 1.0, "max_clusters": 300},
            {"config_name": "a0.05_nosent", "alpha": 0.05, "beta": 0.01, "sentiment_weight": 0.0, "max_clusters": 300},
        ],
        "gaussian_lda": [
            {"config_name": "K15_a0.1", "n_topics": 15, "alpha": 0.1, "psi_scale": 1.0, "n_iters": 6, "max_reps": 800, "pca_dim": 20},
            {"config_name": "K25_a0.1", "n_topics": 25, "alpha": 0.1, "psi_scale": 1.0, "n_iters": 6, "max_reps": 800, "pca_dim": 20},
            {"config_name": "K40_a0.1", "n_topics": 40, "alpha": 0.1, "psi_scale": 1.0, "n_iters": 6, "max_reps": 800, "pca_dim": 20},
            {"config_name": "K25_a0.05", "n_topics": 25, "alpha": 0.05, "psi_scale": 1.0, "n_iters": 6, "max_reps": 800, "pca_dim": 20},
            {"config_name": "K25_psi3", "n_topics": 25, "alpha": 0.1, "psi_scale": 3.0, "n_iters": 6, "max_reps": 800, "pca_dim": 20},
        ],
    }


def fit_local_ipca(
    dataset: PostCommentDataset,
    *,
    n_components: int,
    warmup_posts: int,
    dedup_index: Optional[PostDedupIndex] = None,
    batch_size: int = 512,
) -> IncrementalPCA:
    """Fit a low-RAM ``IncrementalPCA`` projection for local ``IGMM`` windows.

    Input:
        dataset (PostCommentDataset): Open lazy dataset.
        n_components (int): Target reduced dimensionality.
        warmup_posts (int): Maximum leading posts used for incremental fitting.
        dedup_index (Optional[PostDedupIndex]): When provided, fits only on unique non-boilerplate posts.
        batch_size (int): Rows per ``partial_fit`` batch (at least ``2 * n_components``).

    Output:
        IncrementalPCA: Fitted projection model.

    Logic:
        Select up to ``warmup_posts`` unique valid row indices (or leading contiguous indices),
        read in ``step`` batches via ``read_post_embedding_rows``, and call ``partial_fit``.
    """
    if dedup_index is not None:
        pool = dedup_index.unit_rep_post_idx[: min(warmup_posts, len(dedup_index.unit_rep_post_idx))]
    else:
        max_n = min(warmup_posts, int(dataset.manifest.posts_cursor))
        pool = np.arange(max_n, dtype=np.int32)

    eff_dim = min(int(n_components), max(2, len(pool) - 1), int(dataset.embedding_dim or n_components))
    step = max(int(batch_size), eff_dim * 2)
    ipca = IncrementalPCA(n_components=eff_dim, batch_size=step)
    for s in range(0, len(pool), step):
        sub = pool[s : min(s + step, len(pool))]
        if len(sub) < eff_dim:
            break
        x = dataset.read_post_embedding_rows(sub.tolist(), dtype=torch.float32).numpy()
        ipca.partial_fit(x)
        del x
    return ipca


def make_window_cluster_fn(
    algo: str,
    cfg: dict[str, Any],
    *,
    batch_size: int = 512,
    ipca: Optional[IncrementalPCA] = None,
    seed: int = 42,
) -> Callable[[PostCommentDataset, np.ndarray], np.ndarray]:
    """Create a Phase-1 local window clustering callback operating on deduplicated row indices.

    Input:
        algo (str): Algorithm name (``'ogmc'``, ``'dbstream'``, ``'igmm'``, or ``'sdedpmm'``).
        cfg (dict[str, Any]): Algorithm-specific hyperparameter dictionary.
        batch_size (int): Maximum rows read per disk batch inside each window (default 512).
        ipca (Optional[IncrementalPCA]): Fitted PCA projection required when ``algo == 'igmm'``.
        seed (int): Random seed for reproducible local clustering.

    Output:
        Callable[[PostCommentDataset, np.ndarray], np.ndarray]: Callback ``fn(dataset, indices_1d)``
        returning 1D ``int32`` local cluster labels aligned with ``indices_1d``.

    Logic:
        Dispatch by ``algo`` to construct a bounded-memory local model, stream ``indices_1d`` in
        ``batch_size`` slices via ``read_post_embedding_rows`` (or ``read_post_rows`` for SDEDPMM),
        predict local labels, explicitly delete the local model, and return ``int32`` labels.
    """
    key = algo.lower().strip()

    if key == "ogmc":
        def _local_ogmc(dataset: PostCommentDataset, indices: np.ndarray) -> np.ndarray:
            n_u = len(indices)
            model = ClustererFactory.create(
                "ogmc",
                dim=int(dataset.embedding_dim),
                thr_f=float(cfg.get("thr_f", 0.90)),
                thr_sc=float(cfg.get("thr_sc", 0.98)),
                thr_wc=float(cfg.get("thr_wc", 1.06)),
                ns_r=int(cfg.get("ns_r", 4)),
                nc_r=int(cfg.get("nc_r", 4)),
                normalize_inputs=True,
                store_sample_indices=False,
                assign_noise=True,
            )
            for s in range(0, n_u, batch_size):
                sub = indices[s : min(s + batch_size, n_u)]
                model.update_batch(dataset.read_post_embedding_rows(sub.tolist(), dtype=torch.float32))
            model.recluster()
            lbl = np.empty(n_u, dtype=np.int32)
            for s in range(0, n_u, batch_size):
                e = min(s + batch_size, n_u)
                sub = indices[s:e]
                lbl[s:e] = model.predict_batch(
                    dataset.read_post_embedding_rows(sub.tolist(), dtype=torch.float32)
                ).numpy()
            del model
            return lbl

        return _local_ogmc

    if key == "dbstream":
        def _local_dbstream(dataset: PostCommentDataset, indices: np.ndarray) -> np.ndarray:
            n_u = len(indices)
            model = ClustererFactory.create(
                "dbstream",
                r=float(cfg.get("r", 0.88)),
                decay_lambda=float(cfg.get("decay_lambda", 0.0005)),
                t_gap=int(cfg.get("t_gap", 1_000)),
                w_min=float(cfg.get("w_min", 2.0)),
                alpha=float(cfg.get("alpha", 0.30)),
                assign_noise=True,
                normalize_inputs=True,
            )
            for s in range(0, n_u, batch_size):
                sub = indices[s : min(s + batch_size, n_u)]
                model.update_batch(dataset.read_post_embedding_rows(sub.tolist(), dtype=torch.float32))
            model.recluster()
            lbl = np.empty(n_u, dtype=np.int32)
            for s in range(0, n_u, batch_size):
                e = min(s + batch_size, n_u)
                sub = indices[s:e]
                lbl[s:e] = model.predict_batch(
                    dataset.read_post_embedding_rows(sub.tolist(), dtype=torch.float32)
                ).numpy()
            del model
            return lbl

        return _local_dbstream

    if key == "igmm":
        if ipca is None:
            raise ValueError("IGMM window callback requires a fitted IncrementalPCA instance.")
        eff_dim = int(ipca.n_components_)
        maha_thresh = float(math.sqrt(chi2.ppf(0.995, df=eff_dim)))

        def _local_igmm(dataset: PostCommentDataset, indices: np.ndarray) -> np.ndarray:
            n_u = len(indices)
            k_loc = min(int(cfg.get("k_local", 10)), max(2, n_u // 12))
            if n_u < max(k_loc + 2, 4):
                return np.full(n_u, NOISE_LABEL, dtype=np.int32)
            model = ClustererFactory.create(
                "igmm",
                k_local=k_loc,
                n_nearest_candidates=4,
                min_points_large_cluster=15,
                de1_thresh_large=float(cfg.get("de1_large", 6.0)),
                de2_thresh_large=float(cfg.get("de2_large", 12.0)),
                de1_thresh_small=float(cfg.get("de2_large", 12.0)),
                mahalanobis_thresh=maha_thresh,
                max_base_clusters=40,
                random_state=seed,
            )
            sub_chunk = max(1_000, k_loc * 20)
            for s in range(0, n_u, sub_chunk):
                sub = indices[s : min(s + sub_chunk, n_u)]
                if len(sub) < k_loc:
                    continue
                x_low = torch.from_numpy(
                    ipca.transform(
                        dataset.read_post_embedding_rows(sub.tolist(), dtype=torch.float32).numpy()
                    ).astype(np.float64)
                )
                model.process_chunk(x_low)
                del x_low

            lbl = np.full(n_u, NOISE_LABEL, dtype=np.int32)
            if model.n_clusters > 0:
                for s in range(0, n_u, batch_size):
                    e = min(s + batch_size, n_u)
                    sub = indices[s:e]
                    x_low = torch.from_numpy(
                        ipca.transform(
                            dataset.read_post_embedding_rows(sub.tolist(), dtype=torch.float32).numpy()
                        ).astype(np.float64)
                    )
                    p_lbl, p_dist = model.predict_batch(x_low, return_distances=True)
                    lbl[s:e] = torch.where(p_dist <= maha_thresh, p_lbl, NOISE_LABEL).numpy()
                    del x_low
            del model
            return lbl

        return _local_igmm

    if key == "sdedpmm":
        def _local_sdedpmm(dataset: PostCommentDataset, indices: np.ndarray) -> np.ndarray:
            n_u = len(indices)
            model = ClustererFactory.create(
                "sde_dpmm",
                alpha=float(cfg.get("alpha", 0.05)),
                beta=float(cfg.get("beta", 0.01)),
                eps0=0.05,
                sentiment_weight=float(cfg.get("sentiment_weight", 1.0)),
                idle_ttl=2_500,
                min_cluster_size_for_prune=2,
                max_clusters=int(cfg.get("max_clusters", 300)),
                maintenance_interval=500,
                seed=seed,
            )
            lbl = np.empty(n_u, dtype=np.int32)
            for s in range(0, n_u, batch_size):
                e = min(s + batch_size, n_u)
                sub = indices[s:e]
                recs = dataset.read_post_rows(sub.tolist(), columns=["content", "sentiment_score"])
                for off, rec in enumerate(recs):
                    lbl[s + off] = model.partial_fit_predict_one(
                        simple_tokenize(str(rec.get("content") or ""))[:25],
                        float(rec.get("sentiment_score") or 0.0),
                    )
            del model
            return lbl

        return _local_sdedpmm

    raise ValueError(f"Unsupported windowed algorithm {algo!r}.")


def _run_gaussian_lda_from_base(
    dataset: PostCommentDataset,
    base_labels: np.ndarray,
    cfg: dict[str, Any],
    *,
    dedup_index: Optional[PostDedupIndex] = None,
    seed: int = 42,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Fit ``GaussianLDA`` on representative super-documents of base clusters and project to all posts.

    Input:
        dataset (PostCommentDataset): Open lazy dataset.
        base_labels (np.ndarray): Base Stage-1 int32 cluster labels (length ``n_posts``).
        cfg (dict[str, Any]): Keys ``n_topics``, ``alpha``, ``psi_scale``, ``n_iters``,
            ``max_reps``, ``pca_dim``.
        dedup_index (Optional[PostDedupIndex]): Optional dedup index to preserve ``-2`` boilerplate.
        seed (int): Random seed.

    Output:
        tuple[np.ndarray, dict[str, Any]]: ``(topic_labels_int32, extra_phase_stats)``.

    Logic:
        1. Pick the first post of up to ``max_reps`` largest base clusters (``>= 0``).
        2. Read their embeddings + text lazily, fit local PCA, build unit-norm contextual
           vocabulary embeddings, and fit ``GaussianLDA(alias_cholesky)``.
        3. Map each representative cluster to its dominant topic ID, broadcast back to all
           ``len(base_labels)`` posts while preserving ``BOILERPLATE_LABEL (-2)``.
    """
    n_posts = len(base_labels)
    valid = base_labels[base_labels >= 0]
    counts = Counter(valid.tolist())
    max_reps = int(cfg.get("max_reps", 800))
    top_cids = [cid for cid, _ in counts.most_common(max_reps)]
    if len(top_cids) < 2:
        out = np.where(base_labels == BOILERPLATE_LABEL, BOILERPLATE_LABEL, NOISE_LABEL).astype(np.int32)
        return out, {"n_rep_clusters": len(top_cids), "vocab_size": 0}

    cid_set = set(top_cids)
    first_post: dict[int, int] = {}
    for idx, cid in enumerate(base_labels.tolist()):
        if cid in cid_set and cid not in first_post:
            first_post[cid] = idx
            if len(first_post) == len(cid_set):
                break

    rep_cids = [c for c in top_cids if c in first_post]
    rep_indices = [first_post[c] for c in rep_cids]
    x_rep = dataset.read_post_embedding_rows(rep_indices, dtype=torch.float32).numpy()
    eff_dim = min(int(cfg.get("pca_dim", 20)), max(2, len(rep_indices) - 1), x_rep.shape[1])
    ipca = IncrementalPCA(n_components=eff_dim).fit(x_rep)
    x_low = ipca.transform(x_rep).astype(np.float64)
    del x_rep

    rows = dataset.read_post_rows(rep_indices, columns=["content"])
    tok_docs = [simple_tokenize(str(r.get("content") or ""))[:20] for r in rows]
    df_cnt = Counter(w for toks in tok_docs for w in set(toks))
    vocab_words = [w for w, df in df_cnt.most_common(2_000) if df >= 2]
    if len(vocab_words) < 2:
        vocab_words = [w for w, _ in df_cnt.most_common(2_000)]
    w2i = {w: i for i, w in enumerate(vocab_words)}

    v_sums = np.zeros((len(vocab_words), eff_dim), dtype=np.float64)
    v_cnts = np.zeros(len(vocab_words), dtype=np.float64)
    valid_docs: list[np.ndarray] = []
    valid_pos: list[int] = []
    for pos, toks in enumerate(tok_docs):
        wids = [w2i[w] for w in toks if w in w2i]
        if wids:
            for wid in set(wids):
                v_sums[wid] += x_low[pos]
                v_cnts[wid] += 1.0
            valid_docs.append(np.asarray(wids, dtype=np.int32))
            valid_pos.append(pos)

    if not valid_docs or len(vocab_words) == 0:
        out = np.where(base_labels == BOILERPLATE_LABEL, BOILERPLATE_LABEL, NOISE_LABEL).astype(np.int32)
        return out, {"n_rep_clusters": len(rep_cids), "vocab_size": len(vocab_words)}

    vocab_emb = v_sums / np.maximum(v_cnts[:, None], 1.0)
    vocab_emb = vocab_emb / np.maximum(np.linalg.norm(vocab_emb, axis=1, keepdims=True), 1e-12)
    n_topics = min(int(cfg.get("n_topics", 25)), max(2, len(valid_docs)))

    glda = ClustererFactory.create(
        "gaussian_lda",
        n_topics=n_topics,
        embeddings=vocab_emb,
        alpha=float(cfg.get("alpha", 0.1)),
        kappa=0.1,
        psi_scale=float(cfg.get("psi_scale", 1.0)),
        sampler="alias_cholesky",
        mh_steps=2,
        seed=seed,
    )
    glda.fit(valid_docs, n_iters=int(cfg.get("n_iters", 6)))
    theta = glda.doc_topic_distribution()
    cid_to_topic: dict[int, int] = {}
    for doc_i, pos in enumerate(valid_pos):
        cid_to_topic[rep_cids[pos]] = int(np.argmax(theta[doc_i]))

    out = np.full(n_posts, NOISE_LABEL, dtype=np.int32)
    for idx, cid in enumerate(base_labels.tolist()):
        if cid == BOILERPLATE_LABEL:
            out[idx] = BOILERPLATE_LABEL
        elif cid in cid_to_topic:
            out[idx] = cid_to_topic[cid]

    if dedup_index is not None:
        out = dedup_index.propagate_exact_duplicates(out)

    del glda, theta, vocab_emb
    gc.collect()
    return out, {"n_rep_clusters": len(valid_docs), "vocab_size": len(vocab_words)}


def evaluate_and_persist_run(
    dataset: PostCommentDataset,
    *,
    labels: np.ndarray,
    run_id: str,
    algorithm: str,
    run_type: Literal["hyperparam_ablation", "window_ablation", "single_run"],
    window_minutes: float,
    hyperparams: dict[str, Any],
    elapsed_sec: float,
    output_dir: Path,
    phase_stats: Optional[dict[str, Any]] = None,
    dedup_index: Optional[PostDedupIndex] = None,
    max_eval_samples: int = 2_000,
) -> dict[str, Any]:
    """Compute full quality/hotness metrics, persist ``.npy`` labels + ``.meta.json``, and return summary row.

    Input:
        dataset (PostCommentDataset): Open lazy dataset.
        labels (np.ndarray): 1D int32 cluster labels aligned with ``posts.parquet``
            (``>= 0`` cluster, ``-1`` noise, ``-2`` boilerplate).
        run_id (str): Unique filesystem-safe run identifier.
        algorithm (str): Algorithm name.
        run_type (Literal['hyperparam_ablation', 'window_ablation', 'single_run']): Experiment stage.
        window_minutes (float): Phase-1 chronological chunk width in minutes.
        hyperparams (dict[str, Any]): Algorithm hyperparameters used for this run.
        elapsed_sec (float): Wall-clock runtime in seconds.
        output_dir (Path): Directory where ``<run_id>.npy`` and ``<run_id>.meta.json`` are written.
        phase_stats (Optional[dict[str, Any]]): Optional 3-phase statistics dict.
        dedup_index (Optional[PostDedupIndex]): Optional dedup index for summary telemetry.
        max_eval_samples (int): Sample cap passed to ``compute_sampled_cluster_cohesion``.

    Output:
        dict[str, Any]: Flat summary row suitable for ``ablation_summary.csv`` and console reporting.

    Logic:
        1. Save ``labels`` as compact ``int32`` ``<run_id>.npy``.
        2. Compute cluster-count breakdown (total, ``>=2``, ``>=5``, ``>=20``), ``exp(H)``,
           ``noise_pct``, ``boilerplate_pct``, ``median_size``, ``max_size``, ``top1_pct``,
           sampled cohesion (``intra_cos``, ``silhouette``), and current/peak RSS MiB.
        3. Atomically persist ``<run_id>.meta.json`` containing full config, metrics, and dedup stats.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    safe_id = _sanitize_tag(run_id)
    labels_arr = np.asarray(labels, dtype=np.int32)
    labels_path = output_dir / f"{safe_id}.npy"
    meta_path = output_dir / f"{safe_id}.meta.json"
    np.save(labels_path, labels_arr)

    n_total = int(len(labels_arr))
    n_bp = int((labels_arr == BOILERPLATE_LABEL).sum())
    n_noise = int((labels_arr == NOISE_LABEL).sum())
    valid = labels_arr[labels_arr >= 0]
    n_assigned = int(len(valid))
    counts_map = Counter(valid.tolist())
    sizes = np.array(sorted(counts_map.values(), reverse=True), dtype=np.int32)
    n_clusters = int(len(sizes))

    if n_clusters > 0 and n_assigned > 0:
        probs = sizes / float(n_assigned)
        eff_h = float(math.exp(-np.sum(probs * np.log(np.maximum(probs, 1e-15)))))
        med_s = float(np.median(sizes))
        max_s = int(sizes[0])
        top1_pct = float(sizes[0] / max(n_total, 1) * 100.0)
    else:
        eff_h = med_s = top1_pct = 0.0
        max_s = 0

    cohesion = compute_sampled_cluster_cohesion(
        dataset, labels_arr, max_eval_samples=max_eval_samples
    )
    cur_rss, peak_rss = get_process_memory_mb()
    denom = max(n_total, 1)
    config_name = str(hyperparams.get("config_name", safe_id))

    row: dict[str, Any] = {
        "run_id": safe_id,
        "algorithm": algorithm,
        "run_type": run_type,
        "config_name": config_name,
        "window_minutes": float(window_minutes),
        "n_posts": n_total,
        "n_assigned": n_assigned,
        "n_clusters": n_clusters,
        "n_ge2": int((sizes >= 2).sum()) if n_clusters > 0 else 0,
        "n_ge5": int((sizes >= 5).sum()) if n_clusters > 0 else 0,
        "n_ge20": int((sizes >= 20).sum()) if n_clusters > 0 else 0,
        "exp_H": round(eff_h, 2),
        "noise_pct": round(n_noise / denom * 100.0, 2),
        "boilerplate_pct": round(n_bp / denom * 100.0, 2),
        "median_size": round(med_s, 1),
        "max_size": max_s,
        "top1_pct": round(top1_pct, 2),
        "intra_cos": cohesion["mean_intra_cosine"],
        "silhouette": cohesion["sampled_silhouette"],
        "elapsed_sec": round(float(elapsed_sec), 2),
        "current_rss_mb": round(cur_rss, 1),
        "peak_rss_mb": round(peak_rss, 1),
        "labels_file": labels_path.name,
        "hyperparams_json": json.dumps(hyperparams, ensure_ascii=False, sort_keys=True),
    }

    meta_payload = {
        "run_id": safe_id,
        "algorithm": algorithm,
        "run_type": run_type,
        "config_name": config_name,
        "window_minutes": float(window_minutes),
        "hyperparams": hyperparams,
        "labels_file": labels_path.name,
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "metrics": {k: v for k, v in row.items() if k not in ("hyperparams_json",)},
        "phase_stats": phase_stats or {},
        "dedup_stats": dedup_index.summary_dict() if dedup_index is not None else {},
    }
    _atomic_write_json(meta_path, meta_payload)
    return row


def _upsert_summary_csv(csv_path: Path, row: dict[str, Any]) -> None:
    """Insert or update a run summary row in ``ablation_summary.csv`` atomically.

    Input:
        csv_path (Path): Path to ``ablation_summary.csv``.
        row (dict[str, Any]): Flat summary row keyed by ``run_id``.

    Output:
        None.

    Logic:
        Read existing rows (if file exists), replace any existing row with matching ``run_id``
        or append the new row, and write atomically via a temp file.
    """
    existing: list[dict[str, Any]] = []
    if csv_path.exists():
        with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            existing = list(reader)

    fieldnames = list(row.keys())
    for old in existing:
        for k in old.keys():
            if k not in fieldnames:
                fieldnames.append(k)

    replaced = False
    for i, old in enumerate(existing):
        if old.get("run_id") == row["run_id"]:
            existing[i] = row
            replaced = True
            break
    if not replaced:
        existing.append(row)

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = csv_path.with_suffix(".csv.tmp")
    with tmp_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(existing)
    os.replace(tmp_path, csv_path)


def select_best_hyperparam_config(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Select the highest-quality hyperparameter configuration from an algorithm's ablation rows.

    Input:
        rows (Sequence[dict[str, Any]]): Summary rows from hyperparameter ablation for one algorithm.

    Output:
        dict[str, Any]: The winning summary row (contains ``hyperparams_json`` / ``config_name``).

    Logic:
        Score each candidate by ``intra_cos + 0.5 * silhouette + 0.05 * log1p(n_ge5)``,
        applying heavy penalties when degenerate mega-cluster chaining occurs (``top1_pct > 35``)
        or when fewer than 2 non-trivial clusters exist; return the highest-scoring row.
    """
    if not rows:
        raise ValueError("Cannot select best hyperparameter config from an empty sequence.")

    def _score(r: dict[str, Any]) -> float:
        intra = float(r.get("intra_cos", 0.0))
        sil = float(r.get("silhouette", 0.0))
        if math.isnan(intra):
            intra = 0.0
        if math.isnan(sil):
            sil = -1.0
        n_ge5 = int(r.get("n_ge5", 0))
        n_ge2 = int(r.get("n_ge2", 0))
        top1 = float(r.get("top1_pct", 0.0))
        noise = float(r.get("noise_pct", 0.0))

        s = intra + 0.5 * sil + 0.05 * math.log1p(max(n_ge5, 0))
        if n_ge2 < 2:
            s -= 5.0
        if top1 > 35.0:
            s -= 2.0 + (top1 - 35.0) * 0.05
        if noise > 95.0:
            s -= 1.0
        return s

    return max(rows, key=_score)


def _execute_one_algorithm(
    dataset: PostCommentDataset,
    algo: str,
    cfg: dict[str, Any],
    *,
    n_posts: int,
    window_minutes: float,
    dedup_index: Optional[PostDedupIndex],
    batch_size: int,
    ipca_cache: dict[int, IncrementalPCA],
    base_labels_cache: dict[float, np.ndarray],
    seed: int,
    show_progress: bool,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Execute one algorithm configuration on ``n_posts`` posts and return labels + phase stats.

    Input:
        dataset (PostCommentDataset): Open lazy dataset.
        algo (str): Canonical algorithm name.
        cfg (dict[str, Any]): Hyperparameter dictionary.
        n_posts (int): Leading post count to cluster.
        window_minutes (float): Phase-1 time chunk width in minutes.
        dedup_index (Optional[PostDedupIndex]): Optional event-hotness dedup index.
        batch_size (int): Disk-read batch size.
        ipca_cache (dict[int, IncrementalPCA]): Shared PCA cache keyed by ``pca_dim`` for IGMM.
        base_labels_cache (dict[float, np.ndarray]): Shared base labels keyed by ``window_minutes``
            for ``gaussian_lda``.
        seed (int): Random seed.
        show_progress (bool): Display tqdm bar over windows.

    Output:
        tuple[np.ndarray, dict[str, Any]]: ``(labels_int32, phase_stats)``.

    Logic:
        Dispatch ``ogmc``, ``dbstream``, ``igmm``, ``sdedpmm`` through
        ``run_windowed_hierarchical_clustering`` with weighted deduplication; dispatch
        ``gaussian_lda`` through ``_run_gaussian_lda_from_base`` using a cached DBSTREAM base pass
        at the same ``window_minutes``.
    """
    key = algo.lower().strip()
    if key == "gaussian_lda":
        base_lbl = base_labels_cache.get(float(window_minutes))
        if base_lbl is None:
            base_cfg = {"r": 0.88, "w_min": 2.0, "alpha": 0.30, "decay_lambda": 0.0005}
            base_res = run_windowed_hierarchical_clustering(
                dataset,
                make_window_cluster_fn("dbstream", base_cfg, batch_size=batch_size, seed=seed),
                n_posts=n_posts,
                window_minutes=window_minutes,
                min_local_size=2,
                global_merge_method="dbstream",
                global_merge_params={"r": base_cfg["r"], "alpha": base_cfg["alpha"]},
                orphan_assign_radius=base_cfg["r"],
                keep_singletons=False,
                dedup_index=dedup_index,
                local_fn_accepts_indices=True,
                batch_size=batch_size,
                show_progress=show_progress,
            )
            base_lbl = base_res.labels
            base_labels_cache[float(window_minutes)] = base_lbl
        return _run_gaussian_lda_from_base(
            dataset, base_lbl, cfg, dedup_index=dedup_index, seed=seed
        )

    ipca_model: Optional[IncrementalPCA] = None
    if key == "igmm":
        pca_dim = int(cfg.get("pca_dim", 24))
        ipca_model = ipca_cache.get(pca_dim)
        if ipca_model is None:
            ipca_model = fit_local_ipca(
                dataset,
                n_components=pca_dim,
                warmup_posts=min(4_000, n_posts),
                dedup_index=dedup_index,
                batch_size=batch_size,
            )
            ipca_cache[pca_dim] = ipca_model

    win_fn = make_window_cluster_fn(key, cfg, batch_size=batch_size, ipca=ipca_model, seed=seed)

    if key == "ogmc":
        res = run_windowed_hierarchical_clustering(
            dataset,
            win_fn,
            n_posts=n_posts,
            window_minutes=window_minutes,
            min_local_size=2,
            global_merge_method="ogmc",
            global_merge_params={
                "thr_f": float(cfg.get("thr_f", 0.90)),
                "thr_sc": float(cfg.get("thr_sc", 0.98)),
                "thr_wc": float(cfg.get("thr_wc", 1.06)),
            },
            orphan_assign_radius=float(cfg.get("thr_wc", 1.06)),
            keep_singletons=True,
            dedup_index=dedup_index,
            local_fn_accepts_indices=True,
            batch_size=batch_size,
            show_progress=show_progress,
        )
    elif key == "dbstream":
        r_val = float(cfg.get("r", 0.88))
        res = run_windowed_hierarchical_clustering(
            dataset,
            win_fn,
            n_posts=n_posts,
            window_minutes=window_minutes,
            min_local_size=2,
            global_merge_method="dbstream",
            global_merge_params={"r": r_val, "alpha": float(cfg.get("alpha", 0.30))},
            orphan_assign_radius=r_val,
            keep_singletons=False,
            dedup_index=dedup_index,
            local_fn_accepts_indices=True,
            batch_size=batch_size,
            show_progress=show_progress,
        )
    elif key == "igmm":
        res = run_windowed_hierarchical_clustering(
            dataset,
            win_fn,
            n_posts=n_posts,
            window_minutes=window_minutes,
            min_local_size=3,
            global_merge_method="ogmc",
            global_merge_params={"thr_f": 0.90, "thr_sc": 0.98, "thr_wc": 1.06},
            orphan_assign_radius=1.06,
            keep_singletons=False,
            dedup_index=dedup_index,
            local_fn_accepts_indices=True,
            batch_size=batch_size,
            show_progress=show_progress,
        )
    elif key == "sdedpmm":
        res = run_windowed_hierarchical_clustering(
            dataset,
            win_fn,
            n_posts=n_posts,
            window_minutes=window_minutes,
            min_local_size=2,
            global_merge_method="ogmc",
            global_merge_params={"thr_f": 0.92, "thr_sc": 1.00, "thr_wc": 1.08},
            orphan_assign_radius=1.06,
            keep_singletons=True,
            dedup_index=dedup_index,
            local_fn_accepts_indices=True,
            batch_size=batch_size,
            show_progress=show_progress,
        )
    else:
        raise ValueError(f"Unsupported algorithm {algo!r}. Choose from {ALL_ALGORITHMS}.")

    phase_stats = {
        "n_windows": len(res.window_history),
        "n_local_prototypes": res.n_total_local_prototypes,
        "n_global_core_clusters": res.n_global_core_clusters,
        "n_absorbed_orphans": res.n_absorbed_orphans,
        "n_remaining_singletons": res.n_remaining_singletons,
    }
    return res.labels, phase_stats


def _load_existing_run_row(output_dir: Path, run_id: str) -> Optional[dict[str, Any]]:
    """Reload a previously completed run's summary row if both ``.npy`` and ``.meta.json`` exist.

    Input:
        output_dir (Path): Directory holding saved runs.
        run_id (str): Sanitized run identifier.

    Output:
        Optional[dict[str, Any]]: Existing summary row dict, or None if not yet completed.

    Logic:
        Check existence of both ``<run_id>.npy`` and ``<run_id>.meta.json``; parse JSON and
        reconstruct the flat CSV row.
    """
    safe_id = _sanitize_tag(run_id)
    npy_p = output_dir / f"{safe_id}.npy"
    meta_p = output_dir / f"{safe_id}.meta.json"
    if not (npy_p.exists() and meta_p.exists()):
        return None
    with meta_p.open("r", encoding="utf-8") as f:
        meta = json.load(f)
    metrics = dict(meta.get("metrics") or {})
    metrics["hyperparams_json"] = json.dumps(
        meta.get("hyperparams") or {}, ensure_ascii=False, sort_keys=True
    )
    return metrics


def _print_row_line(row: dict[str, Any], prefix: str = "") -> None:
    """Print a compact single-line telemetry summary for one completed run.

    Input:
        row (dict[str, Any]): Flat run summary dictionary.
        prefix (str): Optional status prefix (e.g. ``'[RESUMED] '`` or ``'[DONE] '``).

    Output:
        None.

    Logic:
        Format key metrics (clusters, ``>=5``, ``exp_H``, ``intra_cos``, ``silhouette``, time, RSS)
        to stdout with immediate flush.
    """
    print(
        f"{prefix}{row['run_id']} | K={row['n_clusters']:,} (>=5:{row['n_ge5']:,}) | "
        f"expH={row['exp_H']} | noise={row['noise_pct']}% | bp={row['boilerplate_pct']}% | "
        f"top1={row['top1_pct']}% | cos={row['intra_cos']} | sil={row['silhouette']} | "
        f"{row['elapsed_sec']}s | peakRAM={row['peak_rss_mb']}MB",
        flush=True,
    )


def run_single_experiment(
    dataset_dir: str | Path,
    output_dir: str | Path,
    *,
    algorithm: str,
    hyperparams: Optional[dict[str, Any]] = None,
    window_minutes: float = 30.0,
    n_posts: Optional[int] = None,
    tag: Optional[str] = None,
    use_dedup: bool = True,
    min_meaningful_words: int = 4,
    batch_size: int = 512,
    overwrite: bool = True,
    seed: int = 42,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Run one specified algorithm configuration and persist its labels + metadata to disk.

    Input:
        dataset_dir (str | Path): Directory containing prepared Parquet & ``post_embeddings.npy``.
        output_dir (str | Path): Directory where ``<run_id>.npy``, ``.meta.json``, and CSV are saved.
        algorithm (str): One of ``ogmc``, ``dbstream``, ``igmm``, ``sdedpmm``, ``gaussian_lda``.
        hyperparams (Optional[dict[str, Any]]): Parameter overrides (defaults to first grid entry).
        window_minutes (float): Phase-1 time window width in minutes (default 30.0).
        n_posts (Optional[int]): Leading posts to cluster (None = all embedded posts).
        tag (Optional[str]): Custom run identifier filename stem.
        use_dedup (bool): Enable event-hotness boilerplate & repost deduplication (default True).
        min_meaningful_words (int): Boilerplate word threshold (default 4).
        batch_size (int): Disk-read batch size (default 512).
        overwrite (bool): Overwrite existing ``<run_id>.npy`` if present (default True).
        seed (int): Random seed (default 42).
        show_progress (bool): Show tqdm progress bar over windows (default True).

    Output:
        dict[str, Any]: Summary row dictionary for the completed run.

    Logic:
        Open dataset with ``lazy=True, stream_embeddings=True``, build optional ``PostDedupIndex``,
        execute the chosen algorithm, save ``.npy`` + ``.meta.json`` + update ``ablation_summary.csv``.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    key = algorithm.lower().strip()
    if key not in ALL_ALGORITHMS:
        raise ValueError(f"Unsupported algorithm {algorithm!r}. Choose from {ALL_ALGORITHMS}.")

    cfg = dict(default_hyperparam_grids()[key][0])
    if hyperparams:
        cfg.update(hyperparams)

    with PostCommentDataset.load(dataset_dir, lazy=True, stream_embeddings=True) as ds:
        max_avail = min(ds.num_posts, int(ds.manifest.posts_cursor))
        total_n = max_avail if n_posts is None or n_posts <= 0 else min(int(n_posts), max_avail)
        win_tag = f"{int(window_minutes)}m" if float(window_minutes).is_integer() else f"{window_minutes:g}m"
        run_id = _sanitize_tag(tag or f"{key}__single_{cfg.get('config_name', 'custom')}__win{win_tag}__n{total_n}")

        if not overwrite:
            existing = _load_existing_run_row(out_dir, run_id)
            if existing is not None:
                _print_row_line(existing, prefix="[RESUMED] ")
                return existing

        dedup_idx = (
            build_post_dedup_index(ds, n_posts=total_n, min_meaningful_words=min_meaningful_words)
            if use_dedup
            else None
        )
        t0 = time.perf_counter()
        labels, phase_stats = _execute_one_algorithm(
            ds,
            key,
            cfg,
            n_posts=total_n,
            window_minutes=window_minutes,
            dedup_index=dedup_idx,
            batch_size=batch_size,
            ipca_cache={},
            base_labels_cache={},
            seed=seed,
            show_progress=show_progress,
        )
        elapsed = time.perf_counter() - t0
        row = evaluate_and_persist_run(
            ds,
            labels=labels,
            run_id=run_id,
            algorithm=key,
            run_type="single_run",
            window_minutes=window_minutes,
            hyperparams=cfg,
            elapsed_sec=elapsed,
            output_dir=out_dir,
            phase_stats=phase_stats,
            dedup_index=dedup_idx,
        )
        _upsert_summary_csv(out_dir / SUMMARY_CSV_FILENAME, row)
        _print_row_line(row, prefix="[DONE] ")
        del labels
        gc.collect()
        return row


def run_ablation_suite(
    dataset_dir: str | Path,
    output_dir: str | Path,
    *,
    algorithms: Sequence[str] = ALL_ALGORITHMS,
    mode: Literal["both", "hyperparams", "windows"] = "both",
    window_grid_minutes: Sequence[float] = (15.0, 30.0, 60.0, 120.0),
    default_window_minutes: float = 30.0,
    n_posts: Optional[int] = None,
    custom_grids: Optional[dict[str, list[dict[str, Any]]]] = None,
    use_dedup: bool = True,
    min_meaningful_words: int = 4,
    batch_size: int = 512,
    overwrite: bool = False,
    seed: int = 42,
    show_progress: bool = False,
) -> list[dict[str, Any]]:
    """Run hyperparameter + time-window-size ablation across algorithms and persist every label file.

    Input:
        dataset_dir (str | Path): Prepared dataset directory containing Parquet & ``post_embeddings.npy``.
        output_dir (str | Path): Directory where all ``<run_id>.npy``, ``.meta.json``, and
            ``ablation_summary.csv`` files are saved.
        algorithms (Sequence[str]): Subset of ``('ogmc', 'dbstream', 'igmm', 'sdedpmm', 'gaussian_lda')``.
        mode (Literal['both', 'hyperparams', 'windows']): Which ablation axes to run (default ``'both'``).
        window_grid_minutes (Sequence[float]): Time-chunk widths in minutes for window ablation
            (default ``(15.0, 30.0, 60.0, 120.0)``).
        default_window_minutes (float): Fixed window width used during hyperparameter ablation (default 30.0).
        n_posts (Optional[int]): Leading posts to evaluate (None or <= 0 = all embedded posts).
        custom_grids (Optional[dict[str, list[dict[str, Any]]]]): Optional custom hyperparameter grids.
        use_dedup (bool): Enable event-hotness boilerplate & exact-repost dedup (default True).
        min_meaningful_words (int): Boilerplate filter threshold (default 4).
        batch_size (int): Streaming read batch size (default 512).
        overwrite (bool): Re-run configs whose ``.npy`` + ``.meta.json`` already exist (default False).
        seed (int): Random seed (default 42).
        show_progress (bool): Display per-window tqdm progress bars (default False).

    Output:
        list[dict[str, Any]]: All summary rows produced or resumed across every algorithm & axis.

    Logic:
        1. Open ``PostCommentDataset`` in lazy streaming mode and build ``PostDedupIndex`` once.
        2. For each requested algorithm:
           a. Stage A (``mode in ('both', 'hyperparams')``): evaluate every config in the algorithm's
              grid at ``default_window_minutes``, saving ``.npy`` + ``.meta.json`` + updating CSV
              after each run (resuming automatically when files already exist and ``overwrite=False``).
           b. Select the best hyperparameter config via ``select_best_hyperparam_config`` (or the
              default balanced config when ``mode == 'windows'``).
           c. Stage B (``mode in ('both', 'windows')``): fix the winning hyperparameters and sweep
              every ``w_min`` in ``window_grid_minutes``, saving each run's ``.npy`` + ``.meta.json``
              and updating ``ablation_summary.csv``.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_csv = out_dir / SUMMARY_CSV_FILENAME
    grids = custom_grids if custom_grids is not None else default_hyperparam_grids()

    norm_algos = [a.lower().strip() for a in algorithms]
    for a in norm_algos:
        if a not in ALL_ALGORITHMS:
            raise ValueError(f"Unsupported algorithm {a!r}. Choose from {ALL_ALGORITHMS}.")

    all_rows: list[dict[str, Any]] = []
    with PostCommentDataset.load(dataset_dir, lazy=True, stream_embeddings=True) as ds:
        max_avail = min(ds.num_posts, int(ds.manifest.posts_cursor))
        total_n = max_avail if (n_posts is None or n_posts <= 0) else min(int(n_posts), max_avail)

        dedup_idx: Optional[PostDedupIndex] = None
        if use_dedup:
            t_d = time.perf_counter()
            dedup_idx = build_post_dedup_index(
                ds, n_posts=total_n, min_meaningful_words=min_meaningful_words
            )
            d_sum = dedup_idx.summary_dict()
            print(
                f"[Dedup Index] {d_sum['n_posts']:,} posts -> valid={d_sum['n_valid']:,} "
                f"(unique={d_sum['n_unique_valid']:,}, reposts={d_sum['n_exact_reposts']:,} "
                f"[{d_sum['repost_pct']}%], boilerplate(-2)={d_sum['n_boilerplate']:,} "
                f"[{d_sum['boilerplate_pct']}%]) in {time.perf_counter() - t_d:.2f}s",
                flush=True,
            )

        ipca_cache: dict[int, IncrementalPCA] = {}
        base_labels_cache: dict[float, np.ndarray] = {}
        def_win_tag = (
            f"{int(default_window_minutes)}m"
            if float(default_window_minutes).is_integer()
            else f"{default_window_minutes:g}m"
        )

        for algo in norm_algos:
            algo_grid = grids.get(algo, [])
            if not algo_grid:
                continue

            hp_rows: list[dict[str, Any]] = []
            if mode in ("both", "hyperparams"):
                print(
                    f"\n=== [{algo.upper()}] Stage A: Hyperparameter Ablation "
                    f"(window={default_window_minutes:g}m, n_posts={total_n:,}) ===",
                    flush=True,
                )
                for idx, raw_cfg in enumerate(algo_grid):
                    cfg = dict(raw_cfg)
                    cfg_name = str(cfg.get("config_name", f"cfg_{idx + 1}"))
                    run_id = _sanitize_tag(f"{algo}__hp_{cfg_name}__win{def_win_tag}__n{total_n}")

                    if not overwrite:
                        resumed = _load_existing_run_row(out_dir, run_id)
                        if resumed is not None:
                            _upsert_summary_csv(summary_csv, resumed)
                            hp_rows.append(resumed)
                            all_rows.append(resumed)
                            _print_row_line(resumed, prefix="[RESUMED] ")
                            continue

                    t0 = time.perf_counter()
                    labels, phase_stats = _execute_one_algorithm(
                        ds,
                        algo,
                        cfg,
                        n_posts=total_n,
                        window_minutes=default_window_minutes,
                        dedup_index=dedup_idx,
                        batch_size=batch_size,
                        ipca_cache=ipca_cache,
                        base_labels_cache=base_labels_cache,
                        seed=seed,
                        show_progress=show_progress,
                    )
                    elapsed = time.perf_counter() - t0
                    row = evaluate_and_persist_run(
                        ds,
                        labels=labels,
                        run_id=run_id,
                        algorithm=algo,
                        run_type="hyperparam_ablation",
                        window_minutes=default_window_minutes,
                        hyperparams=cfg,
                        elapsed_sec=elapsed,
                        output_dir=out_dir,
                        phase_stats=phase_stats,
                        dedup_index=dedup_idx,
                    )
                    _upsert_summary_csv(summary_csv, row)
                    hp_rows.append(row)
                    all_rows.append(row)
                    _print_row_line(row, prefix="[DONE]    ")
                    if algo == "dbstream" and float(default_window_minutes) not in base_labels_cache:
                        base_labels_cache[float(default_window_minutes)] = labels.copy()
                    del labels
                    gc.collect()

            if mode in ("both", "windows"):
                if hp_rows:
                    winner_row = select_best_hyperparam_config(hp_rows)
                    best_cfg = json.loads(winner_row["hyperparams_json"])
                    best_name = str(best_cfg.get("config_name", winner_row["config_name"]))
                else:
                    best_cfg = dict(algo_grid[min(1, len(algo_grid) - 1)])
                    best_name = str(best_cfg.get("config_name", "default"))

                print(
                    f"\n=== [{algo.upper()}] Stage B: Time-Window Chunk Size Ablation "
                    f"(best_hp={best_name}, windows={list(window_grid_minutes)}, n_posts={total_n:,}) ===",
                    flush=True,
                )
                for w_min in window_grid_minutes:
                    w_val = float(w_min)
                    w_tag = f"{int(w_val)}m" if w_val.is_integer() else f"{w_val:g}m"
                    run_id = _sanitize_tag(f"{algo}__win_{w_tag}__{best_name}__n{total_n}")

                    if not overwrite:
                        resumed = _load_existing_run_row(out_dir, run_id)
                        if resumed is not None:
                            _upsert_summary_csv(summary_csv, resumed)
                            all_rows.append(resumed)
                            _print_row_line(resumed, prefix="[RESUMED] ")
                            continue

                    t0 = time.perf_counter()
                    labels, phase_stats = _execute_one_algorithm(
                        ds,
                        algo,
                        best_cfg,
                        n_posts=total_n,
                        window_minutes=w_val,
                        dedup_index=dedup_idx,
                        batch_size=batch_size,
                        ipca_cache=ipca_cache,
                        base_labels_cache=base_labels_cache,
                        seed=seed,
                        show_progress=show_progress,
                    )
                    elapsed = time.perf_counter() - t0
                    row = evaluate_and_persist_run(
                        ds,
                        labels=labels,
                        run_id=run_id,
                        algorithm=algo,
                        run_type="window_ablation",
                        window_minutes=w_val,
                        hyperparams=best_cfg,
                        elapsed_sec=elapsed,
                        output_dir=out_dir,
                        phase_stats=phase_stats,
                        dedup_index=dedup_idx,
                    )
                    _upsert_summary_csv(summary_csv, row)
                    all_rows.append(row)
                    _print_row_line(row, prefix="[DONE]    ")
                    del labels
                    gc.collect()

            # Free per-algorithm caches if IGMM finished
            if algo == "igmm":
                ipca_cache.clear()
                gc.collect()

        base_labels_cache.clear()
        gc.collect()

    print(f"\n[Summary saved] {summary_csv} ({len(all_rows)} runs processed)", flush=True)
    return all_rows
