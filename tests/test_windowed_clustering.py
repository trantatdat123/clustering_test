"""Unit tests for streaming NpySliceReader, Pillar B hierarchical clustering, ablation, and cluster viewer."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from clustering_test.clustering import (
    ClustererFactory,
    HierarchicalClusterResult,
    compute_sampled_cluster_cohesion,
    inspect_cluster_posts,
    run_hyperparameter_ablation,
    run_windowed_hierarchical_clustering,
)
from clustering_test.pipeline import DatasetManifest, NpySliceReader, PostCommentDataset


def _build_synthetic_windowed_dataset(
    base_dir: Path,
    dim: int = 32,
    seed: int = 123,
) -> tuple[Path, np.ndarray, dict[str, list[int]]]:
    """Create a synthetic 3-window dataset on disk for Pillar B clustering tests.

    Input:
        base_dir (Path): Directory where synthetic Parquet, NPY, and manifest files will be written.
        dim (int): Embedding dimensionality (default 32).
        seed (int): Random seed for reproducible unit-vector perturbations.

    Output:
        tuple[Path, np.ndarray, dict[str, list[int]]]:
            - ``data_dir``: Path to the written dataset directory.
            - ``embeddings``: Ground-truth ``(N, dim)`` float32 L2-normalized matrix.
            - ``topic_indices``: Dict mapping ``'topic_a'``, ``'topic_b'``, ``'topic_c'``,
              ``'outlier'`` to lists of global post indices.

    Logic:
        1. Construct 4 mutually orthogonal unit directions (Topic A, Topic B, Topic C, Outlier).
        2. Arrange 28 posts chronologically across 3 thirty-minute windows:
           - Window 0 (00:00..00:29): 5 Topic A posts + 6 Topic B posts (11 posts).
           - Window 1 (00:30..00:59): 1 lone Topic A orphan + 5 Topic B posts + 1 far outlier (7 posts).
           - Window 2 (01:00..01:29): 6 Topic A posts + 4 Topic C posts (10 posts).
        3. Persist ``posts.parquet`` (row_group_size=8), empty ``comments.parquet``,
           ``comment_offsets.npy``, ``post_embeddings.npy``, and ``manifest.json``.
    """
    data_dir = base_dir / "synthetic_ds"
    data_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    # Four mutually orthogonal unit directions in R^dim
    basis = np.zeros((4, dim), dtype=np.float32)
    basis[0, 0] = 1.0  # Topic A
    basis[1, 1] = 1.0  # Topic B
    basis[2, 2] = 1.0  # Topic C
    basis[3, 3] = 1.0  # Outlier

    def _noisy_unit(center: np.ndarray, scale: float = 0.04) -> np.ndarray:
        vec = center + rng.normal(0.0, scale, size=dim).astype(np.float32)
        return vec / max(float(np.linalg.norm(vec)), 1e-12)

    base_ts = 1_792_000_000_000  # arbitrary epoch ms
    win_ms = 30 * 60 * 1000

    specs: list[tuple[int, int, str, np.ndarray]] = []
    # Window 0: 5 Topic A + 6 Topic B
    for i in range(5):
        specs.append((base_ts + i * 60_000, 0, f"Topic A early post {i}", _noisy_unit(basis[0])))
    for i in range(6):
        specs.append((base_ts + (10 + i) * 60_000, 1, f"Topic B early post {i}", _noisy_unit(basis[1])))

    # Window 1: 1 lone Topic A orphan + 5 Topic B + 1 far outlier
    specs.append((base_ts + win_ms + 60_000, 0, "Topic A lone orphan post", _noisy_unit(basis[0])))
    for i in range(5):
        specs.append((base_ts + win_ms + (5 + i) * 60_000, 1, f"Topic B mid post {i}", _noisy_unit(basis[1])))
    specs.append((base_ts + win_ms + 20 * 60_000, 3, "Isolated unique outlier post", _noisy_unit(basis[3])))

    # Window 2: 6 Topic A + 4 Topic C
    for i in range(6):
        specs.append((base_ts + 2 * win_ms + i * 60_000, 0, f"Topic A late post {i}", _noisy_unit(basis[0])))
    for i in range(4):
        specs.append((base_ts + 2 * win_ms + (10 + i) * 60_000, 2, f"Topic C late post {i}", _noisy_unit(basis[2])))

    # Sort chronologically just like prepare_sorted_dataset
    specs.sort(key=lambda item: item[0])

    n_posts = len(specs)
    timestamps = np.array([s[0] for s in specs], dtype=np.int64)
    embeddings = np.stack([s[3] for s in specs], axis=0).astype(np.float32)

    topic_map_names = {0: "topic_a", 1: "topic_b", 2: "topic_c", 3: "outlier"}
    topic_indices: dict[str, list[int]] = {"topic_a": [], "topic_b": [], "topic_c": [], "outlier": []}
    for idx, (_, tid, _, _) in enumerate(specs):
        topic_indices[topic_map_names[tid]].append(idx)

    posts_table = pa.table(
        {
            "post_idx": pa.array(np.arange(n_posts, dtype=np.int64), type=pa.int64()),
            "id": pa.array([f"p_{i}" for i in range(n_posts)], type=pa.string()),
            "post_id": pa.array([f"pid_{i}" for i in range(n_posts)], type=pa.string()),
            "timestamp_ms": pa.array(timestamps, type=pa.int64()),
            "published_time": pa.array(
                [f"2026/10/15 0{i // 12}:{(i % 12) * 5:02d}:00" for i in range(n_posts)],
                type=pa.string(),
            ),
            "content": pa.array([s[2] for s in specs], type=pa.string()),
            "sentiment_score": pa.array(np.linspace(-0.5, 0.5, n_posts, dtype=np.float32), type=pa.float32()),
            "domain": pa.array(["facebook.com" if i % 2 == 0 else "tiktok.com" for i in range(n_posts)], type=pa.string()),
            "num_comments": pa.array(np.zeros(n_posts, dtype=np.int32), type=pa.int32()),
        }
    )
    pq.write_table(posts_table, data_dir / "posts.parquet", row_group_size=8)

    comments_table = pa.table(
        {
            "comment_idx": pa.array([], type=pa.int64()),
            "parent_post_idx": pa.array([], type=pa.int64()),
            "id": pa.array([], type=pa.string()),
            "comment_id": pa.array([], type=pa.string()),
            "post_id": pa.array([], type=pa.string()),
            "timestamp_ms": pa.array([], type=pa.int64()),
            "published_time": pa.array([], type=pa.string()),
            "content": pa.array([], type=pa.string()),
            "sentiment_score": pa.array([], type=pa.float32()),
        }
    )
    pq.write_table(comments_table, data_dir / "comments.parquet")
    np.save(data_dir / "comment_offsets.npy", np.zeros(n_posts + 1, dtype=np.int64))
    np.save(data_dir / "post_embeddings.npy", embeddings)

    manifest = DatasetManifest(
        version=1,
        source_dir="synthetic",
        num_posts=n_posts,
        num_comments=0,
        min_timestamp_ms=int(timestamps[0]),
        max_timestamp_ms=int(timestamps[-1]),
        embedding_dim=dim,
        dtype="float32",
        normalized=True,
        posts_cursor=n_posts,
        comments_cursor=0,
        completed=True,
    )
    manifest.save(data_dir / "manifest.json")
    return data_dir, embeddings, topic_indices


def test_npy_slice_reader_slice_and_rows(tmp_path: Path) -> None:
    """Verify NpySliceReader and PostCommentDataset(stream_embeddings=True) match np.load bit-for-bit.

    Input:
        tmp_path (Path): Pytest temporary directory fixture.

    Output:
        None (assertions verify exact numerical equality and edge-case handling).

    Logic:
        1. Build synthetic dataset with known float32 embeddings.
        2. Test ``NpySliceReader.read_slice`` on interior, clamped, and empty slices.
        3. Test ``NpySliceReader.read_rows`` with unsorted, duplicate, adjacent, negative, empty,
           and out-of-bounds indices.
        4. Open ``PostCommentDataset.load(..., lazy=True, stream_embeddings=True)`` and verify
           ``post_embeddings is None``, ``_post_emb_reader is not None``, and streaming helpers
           (``read_post_embedding_slice``, ``read_post_embedding_rows``, ``iter_time_chunks``)
           match ground truth identically.
    """
    data_dir, truth, _ = _build_synthetic_windowed_dataset(tmp_path, dim=32)
    npy_path = data_dir / "post_embeddings.npy"

    with NpySliceReader(npy_path) as reader:
        assert reader.shape == truth.shape
        assert reader.dtype == np.float32

        np.testing.assert_array_equal(reader.read_slice(0, 10), truth[0:10])
        np.testing.assert_array_equal(reader.read_slice(7, 25), truth[7:25])
        np.testing.assert_array_equal(reader.read_slice(-5, 999), truth)
        assert reader.read_slice(10, 10).shape == (0, 32)
        assert reader.read_slice(15, 5).shape == (0, 32)

        req = [20, 3, 4, 5, 3, -1, 0, 14]
        expected_rows = truth[[20, 3, 4, 5, 3, len(truth) - 1, 0, 14]]
        np.testing.assert_array_equal(reader.read_rows(req), expected_rows)
        assert reader.read_rows([]).shape == (0, 32)

        with pytest.raises(IndexError):
            reader.read_rows([len(truth)])

    with PostCommentDataset.load(
        data_dir, lazy=True, stream_embeddings=True
    ) as ds:
        assert ds.post_embeddings is None
        assert ds._post_emb_reader is not None

        sl = ds.read_post_embedding_slice(4, 17, dtype=torch.float32).numpy()
        np.testing.assert_array_equal(sl, truth[4:17])

        rows = ds.read_post_embedding_rows([19, 2, 19, 0], dtype=torch.float32).numpy()
        np.testing.assert_array_equal(rows, truth[[19, 2, 19, 0]])

        chunks = list(
            ds.iter_time_chunks(
                window_minutes=30.0, batch_size=6, load_embeddings=True, dtype=torch.float32
            )
        )
        reconstructed = np.concatenate([c.embeddings.numpy() for c in chunks], axis=0)
        np.testing.assert_array_equal(reconstructed, truth)
        assert len({c.window_idx for c in chunks}) == 3


def test_windowed_hierarchical_merges_across_windows_and_absorbs_orphan(tmp_path: Path) -> None:
    """Verify Pillar B merges cross-window topics and absorbs lone window orphans for OGMC & DBSTREAM.

    Input:
        tmp_path (Path): Pytest temporary directory fixture.

    Output:
        None (assertions verify global cluster identity across all 3 windows and disk persistence).

    Logic:
        1. Create a 3-window dataset where Topic A has 5 posts in W0, 1 lone orphan in W1,
           and 6 posts in W2; Topic B spans W0+W1; Topic C is in W2; 1 far outlier sits in W1.
        2. Run ``run_windowed_hierarchical_clustering`` with local OGMC + global OGMC merge
           (``keep_singletons=True``) and verify:
           - All 12 Topic A posts (including the W1 orphan) share ONE Global Cluster ID.
           - Topic A, B, C, and the far outlier have 4 distinct non-negative IDs.
           - ``save_labels_path`` persists the exact int32 label array.
        3. Run with local DBSTREAM + global DBSTREAM merge (``keep_singletons=False``) and verify:
           - All 12 Topic A posts share ONE Global Cluster ID.
           - Topic A, B, C have 3 distinct IDs, while the far outlier remains noise (``-1``).
    """
    data_dir, _, topic_idx = _build_synthetic_windowed_dataset(tmp_path, dim=32)

    with PostCommentDataset.load(
        data_dir, lazy=True, stream_embeddings=True
    ) as ds:
        # --- 1) OGMC Pillar B ---
        def _local_ogmc(dataset: PostCommentDataset, w_start: int, w_end: int) -> np.ndarray:
            model = ClustererFactory.create(
                "ogmc",
                dim=dataset.embedding_dim,
                thr_f=0.45,
                thr_sc=0.55,
                thr_wc=0.65,
                ns_r=2,
                nc_r=2,
                normalize_inputs=True,
                store_sample_indices=False,
            )
            vecs = dataset.read_post_embedding_slice(w_start, w_end)
            model.update_batch(vecs)
            return model.predict_batch(vecs).numpy().astype(np.int32)

        ogmc_save = tmp_path / "labels_ogmc.npy"
        ogmc_res = run_windowed_hierarchical_clustering(
            ds,
            _local_ogmc,
            window_minutes=30.0,
            min_local_size=2,
            global_merge_method="ogmc",
            global_merge_params={"thr_f": 0.45, "thr_sc": 0.55, "thr_wc": 0.65},
            orphan_assign_radius=0.55,
            keep_singletons=True,
            batch_size=8,
            save_labels_path=ogmc_save,
            show_progress=False,
        )

        assert isinstance(ogmc_res, HierarchicalClusterResult)
        assert len(ogmc_res.window_history) == 3
        assert ogmc_res.n_absorbed_orphans == 1
        assert ogmc_res.n_remaining_singletons == 1
        assert ogmc_save.exists()
        np.testing.assert_array_equal(np.load(ogmc_save), ogmc_res.labels)

        lbl_a = set(ogmc_res.labels[topic_idx["topic_a"]].tolist())
        lbl_b = set(ogmc_res.labels[topic_idx["topic_b"]].tolist())
        lbl_c = set(ogmc_res.labels[topic_idx["topic_c"]].tolist())
        lbl_out = set(ogmc_res.labels[topic_idx["outlier"]].tolist())

        assert len(lbl_a) == 1 and next(iter(lbl_a)) >= 0
        assert len(lbl_b) == 1 and next(iter(lbl_b)) >= 0
        assert len(lbl_c) == 1 and next(iter(lbl_c)) >= 0
        assert len(lbl_out) == 1 and next(iter(lbl_out)) >= 0
        assert len(lbl_a | lbl_b | lbl_c | lbl_out) == 4

        # --- 2) DBSTREAM Pillar B ---
        def _local_dbs(dataset: PostCommentDataset, w_start: int, w_end: int) -> np.ndarray:
            model = ClustererFactory.create(
                "dbstream",
                r=0.50,
                decay_lambda=1e-5,
                t_gap=100,
                w_min=2.0,
                alpha=0.2,
                assign_noise=True,
                normalize_inputs=True,
            )
            vecs = dataset.read_post_embedding_slice(w_start, w_end)
            model.update_batch(vecs)
            model.recluster()
            return model.predict_batch(vecs).numpy().astype(np.int32)

        dbs_res = run_windowed_hierarchical_clustering(
            ds,
            _local_dbs,
            window_minutes=30.0,
            min_local_size=2,
            global_merge_method="dbstream",
            global_merge_params={"r": 0.50, "alpha": 0.2},
            orphan_assign_radius=0.55,
            keep_singletons=False,
            batch_size=8,
            show_progress=False,
        )

        d_a = set(dbs_res.labels[topic_idx["topic_a"]].tolist())
        d_b = set(dbs_res.labels[topic_idx["topic_b"]].tolist())
        d_c = set(dbs_res.labels[topic_idx["topic_c"]].tolist())
        d_out = set(dbs_res.labels[topic_idx["outlier"]].tolist())

        assert len(d_a) == 1 and next(iter(d_a)) >= 0
        assert len(d_b) == 1 and next(iter(d_b)) >= 0
        assert len(d_c) == 1 and next(iter(d_c)) >= 0
        assert d_out == {-1}
        assert len(d_a | d_b | d_c) == 3


def test_hyperparameter_ablation_and_inspect_cluster_posts(tmp_path: Path) -> None:
    """Verify hyperparameter ablation table generation and arbitrary cluster post viewer.

    Input:
        tmp_path (Path): Pytest temporary directory fixture.

    Output:
        None (assertions verify ablation schema/cohesion metrics and all inspect_cluster_posts modes).

    Logic:
        1. Run ``run_hyperparameter_ablation`` over 2 OGMC configs on the synthetic dataset and
           assert all expected metric columns plus high cohesion (``intra_cos > 0.8``,
           ``silhouette > 0.5``).
        2. Save labels to ``.npy`` and verify ``inspect_cluster_posts`` with:
           - Explicit ``cluster_ids=[topic_a_cid]`` + ``sample_strategy='spread'`` (7 posts).
           - Loaded from ``.npy`` path + ``select_mode='random'`` + ``sample_strategy='centroid'``.
           - ``select_mode='top'``, ``'medium'``, ``'small'`` and ``sample_strategy='head'`` / ``'random'``.
    """
    data_dir, _, topic_idx = _build_synthetic_windowed_dataset(tmp_path, dim=32)

    with PostCommentDataset.load(
        data_dir, lazy=True, stream_embeddings=True
    ) as ds:
        def _runner(dataset: PostCommentDataset, n_eval: int, cfg: dict[str, Any]) -> np.ndarray:
            def _win_fn(d: PostCommentDataset, ws: int, we: int) -> np.ndarray:
                m = ClustererFactory.create(
                    "ogmc",
                    dim=d.embedding_dim,
                    thr_f=cfg["thr_f"],
                    thr_sc=cfg["thr_sc"],
                    thr_wc=cfg["thr_wc"],
                    ns_r=2,
                    nc_r=2,
                    normalize_inputs=True,
                    store_sample_indices=False,
                )
                x = d.read_post_embedding_slice(ws, we)
                m.update_batch(x)
                return m.predict_batch(x).numpy().astype(np.int32)

            return run_windowed_hierarchical_clustering(
                dataset,
                _win_fn,
                n_posts=n_eval,
                window_minutes=30.0,
                min_local_size=2,
                global_merge_method="ogmc",
                global_merge_params=cfg,
                orphan_assign_radius=cfg["thr_sc"],
                keep_singletons=True,
                batch_size=8,
                show_progress=False,
            ).labels

        grid = [
            {"config_name": "tight", "thr_f": 0.40, "thr_sc": 0.50, "thr_wc": 0.60},
            {"config_name": "medium", "thr_f": 0.45, "thr_sc": 0.55, "thr_wc": 0.65},
        ]
        ablation_df = run_hyperparameter_ablation(
            ds,
            "OGMC",
            grid,
            _runner,
            ablation_n_posts=ds.num_posts,
            eval_cohesion=True,
            max_eval_samples=200,
            rss_fn=lambda: 123.4,
        )

        expected_cols = {
            "algorithm",
            "config",
            "n_clusters",
            "n_ge2",
            "n_ge5",
            "n_ge20",
            "exp_H",
            "noise_pct",
            "median_size",
            "max_size",
            "top1_pct",
            "intra_cos",
            "silhouette",
            "sec",
            "rss_mb",
        }
        assert expected_cols.issubset(set(ablation_df.columns))
        assert len(ablation_df) == 2
        assert float(ablation_df.loc[1, "intra_cos"]) > 0.80
        assert float(ablation_df.loc[1, "silhouette"]) > 0.50
        assert float(ablation_df.loc[1, "rss_mb"]) == pytest.approx(123.4)

        # Verify direct cohesion helper
        labels = _runner(ds, ds.num_posts, {"thr_f": 0.45, "thr_sc": 0.55, "thr_wc": 0.65})
        coh = compute_sampled_cluster_cohesion(ds, labels, max_eval_samples=100)
        assert coh["mean_intra_cosine"] > 0.80
        assert coh["sampled_silhouette"] > 0.50

        labels_path = tmp_path / "saved_labels.npy"
        np.save(labels_path, labels)
        topic_a_cid = int(labels[topic_idx["topic_a"][0]])

        # 1) Explicit cluster_ids + spread
        df_explicit = inspect_cluster_posts(
            ds,
            labels,
            cluster_ids=[topic_a_cid],
            n_posts_per_cluster=7,
            sample_strategy="spread",
            max_chars=120,
        )
        assert len(df_explicit) == 7
        assert set(df_explicit["cluster_id"].tolist()) == {topic_a_cid}
        assert set(df_explicit["cluster_size"].tolist()) == {12}
        assert (df_explicit["cosine_to_centroid"] > 0.90).all()
        assert df_explicit["post_idx"].is_monotonic_increasing

        # 2) Loaded from .npy path + random cluster selection + centroid strategy
        df_path = inspect_cluster_posts(
            ds,
            labels_path,
            select_mode="random",
            n_clusters=2,
            n_posts_per_cluster=5,
            sample_strategy="centroid",
            min_cluster_size=4,
            seed=7,
        )
        assert len(df_path) == 9 or len(df_path) == 10  # Topic C has size 4, A/B have >= 11
        assert set(df_path.columns) == {
            "cluster_id",
            "cluster_size",
            "post_idx",
            "published_time",
            "domain",
            "cosine_to_centroid",
            "sentiment_score",
            "num_comments",
            "content",
        }

        # 3) top, medium, small + head / random strategies
        df_top = inspect_cluster_posts(
            ds, labels_path, select_mode="top", n_clusters=1, n_posts_per_cluster=5, sample_strategy="head"
        )
        assert len(df_top) == 5
        assert int(df_top.iloc[0]["cluster_id"]) == topic_a_cid

        df_med = inspect_cluster_posts(
            ds, labels_path, select_mode="medium", n_clusters=2, n_posts_per_cluster=6, sample_strategy="random"
        )
        assert len(df_med) >= 6

        df_small = inspect_cluster_posts(
            ds, labels_path, select_mode="small", n_clusters=1, n_posts_per_cluster=5, min_cluster_size=5
        )
        assert len(df_small) == 4  # Topic C (size 4)
