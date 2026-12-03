"""Unit and integration tests for event-hotness dedup, CLI dual ablation, and Web UI cluster viewer."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import threading
import urllib.request

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from clustering_test.clustering import run_windowed_hierarchical_clustering
from clustering_test.experiments import (
    make_window_cluster_fn,
    run_ablation_suite,
)
from clustering_test.pipeline import (
    BOILERPLATE_LABEL,
    DatasetManifest,
    PostCommentDataset,
    build_post_dedup_index,
    is_boilerplate_post,
)
from clustering_test.viewer import ClusterViewerBackend, create_viewer_server


def _build_dedup_test_dataset(
    base_dir: Path,
    dim: int = 32,
    seed: int = 99,
) -> tuple[Path, dict[str, list[int]]]:
    """Create a synthetic dataset with boilerplate junk, exact viral reposts, paraphrases, and comments.

    Input:
        base_dir (Path): Temporary directory for Parquet, NPY, and manifest output.
        dim (int): Embedding dimensionality (default 32).
        seed (int): Random seed for unit-vector perturbations.

    Output:
        tuple[Path, dict[str, list[int]]]: ``(data_dir, group_indices)`` where ``group_indices``
        tracks ``'boilerplate'``, ``'viral_event'``, ``'topic_b'``, and ``'outlier'``.

    Logic:
        1. Create 4 orthogonal unit directions (Viral Event, Topic B, Boilerplate, Outlier).
        2. Populate 3 chronological windows (15 min apart):
           - 6 boilerplate posts (e.g. ``#kỷ niệm xưa``, ``15 tháng 10, 2026``, ``❤️``) all sharing
             identical direction — must stay ``BOILERPLATE_LABEL (-2)``.
           - Viral Event: 6 exact-repost copies in Window 0 + 2 exact copies in Window 1 +
             2 paraphrased posts in Window 2 (total hotness = 10, unique contents = 3).
           - Topic B: 4 distinct posts in Window 0 + 4 in Window 1 (total = 8, unique = 8).
           - 1 isolated outlier in Window 1.
        3. Attach comments to the first viral post to verify lazy CSR comment inspection.
    """
    data_dir = base_dir / "dedup_ds"
    data_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    basis = np.zeros((4, dim), dtype=np.float32)
    basis[0, 0] = 1.0  # Viral Event
    basis[1, 1] = 1.0  # Topic B
    basis[2, 2] = 1.0  # Boilerplate
    basis[3, 3] = 1.0  # Outlier

    def _noisy(vec: np.ndarray, scale: float = 0.03) -> np.ndarray:
        v = vec + rng.normal(0.0, scale, size=dim).astype(np.float32)
        return v / max(float(np.linalg.norm(v)), 1e-12)

    base_ts = 1_792_000_000_000
    w_ms = 20 * 60 * 1000
    viral_text = "Công an tỉnh Lạng Sơn chính thức khởi tố vụ án sản xuất thực phẩm giả cho học sinh"
    viral_vec = _noisy(basis[0], 0.01)

    specs: list[tuple[int, str, str, np.ndarray]] = []
    # Boilerplate posts repeated in Window 0 (must NOT form a cluster!)
    bp_texts = [
        "#kỷ niệm xưa",
        "#kỷ niệm xưa",
        "15 tháng 10, 2026",
        "2 năm sau 🗓⏳👣",
        "📸 Từ kho lưu trữ",
        "❤️❤️❤️",
    ]
    for i, bt in enumerate(bp_texts):
        specs.append((base_ts + i * 30_000, "boilerplate", bt, basis[2].copy()))

    # Viral Event: 6 exact reposts in W0, 2 exact reposts in W1, 2 paraphrases in W2
    for i in range(6):
        specs.append((base_ts + (4 + i) * 60_000, "viral_event", viral_text, viral_vec.copy()))
    for i in range(2):
        specs.append((base_ts + w_ms + (2 + i) * 60_000, "viral_event", viral_text, viral_vec.copy()))
    specs.append(
        (
            base_ts + 2 * w_ms + 60_000,
            "viral_event",
            "Lạng Sơn khởi tố bị can tuồn hàng nghìn gói thực phẩm giả ra cổng trường học",
            _noisy(basis[0], 0.04),
        )
    )
    specs.append(
        (
            base_ts + 2 * w_ms + 180_000,
            "viral_event",
            "Vụ việc thực phẩm giả tại Lạng Sơn khiến phụ huynh vô cùng bức xúc lo lắng",
            _noisy(basis[0], 0.04),
        )
    )

    # Topic B: 4 distinct posts in W0 + 4 distinct posts in W1
    for i in range(4):
        specs.append(
            (
                base_ts + (11 + i) * 60_000,
                "topic_b",
                f"Đội tuyển bóng đá Việt Nam chuẩn bị cho giải đấu quốc tế mùa thu lượt {i}",
                _noisy(basis[1], 0.04),
            )
        )
    for i in range(4):
        specs.append(
            (
                base_ts + w_ms + (6 + i) * 60_000,
                "topic_b",
                f"Huấn luyện viên bóng đá Việt Nam công bố danh sách cầu thủ tập trung đợt {i}",
                _noisy(basis[1], 0.04),
            )
        )

    # 1 isolated outlier in W1 (long enough not to be boilerplate, orthogonal embedding)
    specs.append(
        (
            base_ts + w_ms + 15 * 60_000,
            "outlier",
            "Bản tin thiên văn độc lập về hiện tượng nhật thực toàn phần tại Nam Mỹ hôm nay",
            _noisy(basis[3], 0.02),
        )
    )

    specs.sort(key=lambda item: item[0])
    n_posts = len(specs)
    timestamps = np.array([s[0] for s in specs], dtype=np.int64)
    embeddings = np.stack([s[3] for s in specs], axis=0).astype(np.float32)

    groups: dict[str, list[int]] = {"boilerplate": [], "viral_event": [], "topic_b": [], "outlier": []}
    for i, (_, grp, _, _) in enumerate(specs):
        groups[grp].append(i)

    first_viral = groups["viral_event"][0]
    cmt_offsets = np.zeros(n_posts + 1, dtype=np.int64)
    cmt_offsets[first_viral + 1 :] = 2
    num_cmts_col = np.zeros(n_posts, dtype=np.int32)
    num_cmts_col[first_viral] = 2

    posts_table = pa.table(
        {
            "post_idx": pa.array(np.arange(n_posts, dtype=np.int64), type=pa.int64()),
            "id": pa.array([f"p_{i}" for i in range(n_posts)], type=pa.string()),
            "post_id": pa.array([f"pid_{i}" for i in range(n_posts)], type=pa.string()),
            "timestamp_ms": pa.array(timestamps, type=pa.int64()),
            "published_time": pa.array(
                [f"2026/10/15 00:{i:02d}:00" for i in range(n_posts)], type=pa.string()
            ),
            "content": pa.array([s[2] for s in specs], type=pa.string()),
            "sentiment_score": pa.array(np.linspace(-0.4, 0.4, n_posts, dtype=np.float32), type=pa.float32()),
            "domain": pa.array(["facebook.com" if i % 2 == 0 else "vnexpress.net" for i in range(n_posts)], type=pa.string()),
            "num_comments": pa.array(num_cmts_col, type=pa.int32()),
        }
    )
    pq.write_table(posts_table, data_dir / "posts.parquet", row_group_size=8)

    comments_table = pa.table(
        {
            "comment_idx": pa.array([0, 1], type=pa.int64()),
            "parent_post_idx": pa.array([first_viral, first_viral], type=pa.int64()),
            "id": pa.array(["c0", "c1"], type=pa.string()),
            "comment_id": pa.array(["cid0", "cid1"], type=pa.string()),
            "post_id": pa.array([f"pid_{first_viral}", f"pid_{first_viral}"], type=pa.string()),
            "timestamp_ms": pa.array([timestamps[first_viral] + 10_000, timestamps[first_viral] + 20_000], type=pa.int64()),
            "published_time": pa.array(["2026/10/15 00:05:10", "2026/10/15 00:05:20"], type=pa.string()),
            "content": pa.array(["Cần xử lý nghiêm vụ thực phẩm giả!", "Rất nguy hiểm cho các cháu học sinh"], type=pa.string()),
            "sentiment_score": pa.array([-0.8, -0.7], type=pa.float32()),
        }
    )
    pq.write_table(comments_table, data_dir / "comments.parquet", row_group_size=8)
    np.save(data_dir / "comment_offsets.npy", cmt_offsets)
    np.save(data_dir / "post_embeddings.npy", embeddings)

    manifest = DatasetManifest(
        version=1,
        source_dir="synthetic_dedup",
        num_posts=n_posts,
        num_comments=2,
        min_timestamp_ms=int(timestamps[0]),
        max_timestamp_ms=int(timestamps[-1]),
        embedding_dim=dim,
        dtype="float32",
        normalized=True,
        posts_cursor=n_posts,
        comments_cursor=2,
        completed=True,
    )
    manifest.save(data_dir / "manifest.json")
    return data_dir, groups


def test_boilerplate_and_event_hotness_dedup(tmp_path: Path) -> None:
    """Verify boilerplate filtering (-2) and exact-repost multiplicity preserving event hotness.

    Input:
        tmp_path (Path): Pytest temporary directory fixture.

    Output:
        None (assertions verify boilerplate exclusion, weighted core promotion, and map-back).

    Logic:
        1. Verify ``is_boilerplate_post`` flags template/short captions while keeping long stories
           even if they contain phrases like ``kỷ niệm xưa``.
        2. Build ``PostDedupIndex`` on the synthetic dataset and run Pillar B with ``DBSTREAM``.
        3. Assert all 6 boilerplate posts remain ``-2`` (never clustered), all 10 viral event posts
           (including the 8 exact reposts + 2 paraphrases) receive ONE identical cluster ID, and
           Topic B forms a separate cluster of size 8 while the far outlier remains ``-1``.
    """
    assert is_boilerplate_post("#kỷ niệm xưa")
    assert is_boilerplate_post("15 tháng 10, 2026")
    assert is_boilerplate_post("2 năm sau 🗓⏳👣")
    assert is_boilerplate_post("📸 Từ kho lưu trữ")
    assert is_boilerplate_post("#CapCut")
    assert is_boilerplate_post("❤️❤️❤️")
    assert not is_boilerplate_post(
        "Hôm nay cả lớp đại học tổ chức họp lớp ôn lại kỷ niệm xưa sau mười năm ra trường rất vui"
    )

    data_dir, groups = _build_dedup_test_dataset(tmp_path, dim=32)
    with PostCommentDataset.load(data_dir, lazy=True, stream_embeddings=True) as ds:
        dedup_idx = build_post_dedup_index(ds)
        assert dedup_idx.n_boilerplate == 6
        assert dedup_idx.n_exact_reposts == 7  # 8 copies of viral_text -> 1 unique + 7 reposts

        cfg = {"r": 0.55, "w_min": 2.0, "alpha": 0.20, "decay_lambda": 1e-5}
        win_fn = make_window_cluster_fn("dbstream", cfg, batch_size=8)
        res = run_windowed_hierarchical_clustering(
            ds,
            win_fn,
            window_minutes=20.0,
            min_local_size=2,
            global_merge_method="dbstream",
            global_merge_params={"r": 0.55, "alpha": 0.20},
            orphan_assign_radius=0.55,
            keep_singletons=False,
            dedup_index=dedup_idx,
            local_fn_accepts_indices=True,
            batch_size=8,
            show_progress=False,
        )

        # Boilerplate stays -2
        assert set(res.labels[groups["boilerplate"]].tolist()) == {BOILERPLATE_LABEL}
        # All 10 viral event posts (8 exact reposts + 2 paraphrases) share 1 cluster ID
        viral_lbls = set(res.labels[groups["viral_event"]].tolist())
        assert len(viral_lbls) == 1 and next(iter(viral_lbls)) >= 0
        # Topic B forms a distinct cluster of 8 posts
        topic_b_lbls = set(res.labels[groups["topic_b"]].tolist())
        assert len(topic_b_lbls) == 1 and next(iter(topic_b_lbls)) >= 0
        assert viral_lbls != topic_b_lbls
        # Outlier stays noise (-1)
        assert set(res.labels[groups["outlier"]].tolist()) == {-1}


def test_cli_ablation_hyperparams_and_windows_saves_npy(tmp_path: Path) -> None:
    """Verify dual ablation (hyperparameters + time-window chunk sizes) saves .npy, .meta.json, and CSV.

    Input:
        tmp_path (Path): Pytest temporary directory fixture.

    Output:
        None (assertions verify persisted label files, metadata JSON, CSV rows, and resume).

    Logic:
        1. Run ``run_ablation_suite`` on ``('ogmc', 'dbstream')`` with ``mode='both'`` and
           ``window_grid_minutes=(15.0, 30.0)`` using compact synthetic grids.
        2. Verify every run saved a valid ``.npy`` file of shape ``(N,)`` + ``.meta.json`` and
           populated ``ablation_summary.csv`` with both ``hyperparam_ablation`` and
           ``window_ablation`` rows.
        3. Re-run with ``overwrite=False`` and confirm clean resume returning identical count.
    """
    data_dir, _ = _build_dedup_test_dataset(tmp_path, dim=32)
    runs_dir = tmp_path / "cluster_runs"

    custom_grids = {
        "ogmc": [
            {"config_name": "t0.45", "thr_f": 0.45, "thr_sc": 0.55, "thr_wc": 0.65, "ns_r": 2, "nc_r": 2},
            {"config_name": "t0.50", "thr_f": 0.50, "thr_sc": 0.60, "thr_wc": 0.70, "ns_r": 2, "nc_r": 2},
        ],
        "dbstream": [
            {"config_name": "r0.50", "r": 0.50, "w_min": 2.0, "alpha": 0.20, "decay_lambda": 1e-5},
            {"config_name": "r0.60", "r": 0.60, "w_min": 2.0, "alpha": 0.20, "decay_lambda": 1e-5},
        ],
    }

    rows = run_ablation_suite(
        data_dir,
        runs_dir,
        algorithms=("ogmc", "dbstream"),
        mode="both",
        window_grid_minutes=(15.0, 30.0),
        default_window_minutes=20.0,
        custom_grids=custom_grids,
        use_dedup=True,
        batch_size=8,
        overwrite=True,
        show_progress=False,
    )

    # 2 algos * (2 hyperparam configs + 2 window sizes) = 8 runs
    assert len(rows) == 8
    run_types = {r["run_type"] for r in rows}
    assert run_types == {"hyperparam_ablation", "window_ablation"}
    for r in rows:
        npy_p = runs_dir / r["labels_file"]
        meta_p = npy_p.with_suffix(".meta.json")
        assert npy_p.exists() and meta_p.exists()
        arr = np.load(npy_p)
        assert arr.dtype == np.int32 and len(arr) == 25
        assert int((arr == BOILERPLATE_LABEL).sum()) == 6

    csv_p = runs_dir / "ablation_summary.csv"
    assert csv_p.exists()
    with csv_p.open("r", encoding="utf-8-sig", newline="") as f:
        csv_rows = list(csv.DictReader(f))
    assert len(csv_rows) == 8

    # Resume check
    resumed = run_ablation_suite(
        data_dir,
        runs_dir,
        algorithms=("ogmc", "dbstream"),
        mode="both",
        window_grid_minutes=(15.0, 30.0),
        default_window_minutes=20.0,
        custom_grids=custom_grids,
        use_dedup=True,
        batch_size=8,
        overwrite=False,
        show_progress=False,
    )
    assert len(resumed) == 8


def test_viewer_backend_and_http_api(tmp_path: Path) -> None:
    """Verify ClusterViewerBackend and live HTTP endpoints for loading labels and inspecting cluster posts.

    Input:
        tmp_path (Path): Pytest temporary directory fixture.

    Output:
        None (assertions verify JSON API payloads for files, load, clusters, posts, and comments).

    Logic:
        1. Generate a saved ``.npy`` label file via ``run_ablation_suite``.
        2. Launch ``create_viewer_server`` on ephemeral port ``0`` in a daemon thread.
        3. Probe ``/``, ``/api/files``, ``POST /api/load``, ``/api/clusters``, ``/api/cluster/<cid>``
           (both ``dedup_view='group'`` and ``dedup_view='all'``), and ``/api/post/<idx>/comments``.
        4. Assert viral event shows ``total_posts == 10``, ``unique_posts == 3``, and grouped view
           reports ``repost_count_in_cluster == 8`` on the viral repost card alongside 2 comments.
    """
    data_dir, groups = _build_dedup_test_dataset(tmp_path, dim=32)
    runs_dir = tmp_path / "runs"

    rows = run_ablation_suite(
        data_dir,
        runs_dir,
        algorithms=("dbstream",),
        mode="hyperparams",
        default_window_minutes=20.0,
        custom_grids={
            "dbstream": [
                {"config_name": "r0.55", "r": 0.55, "w_min": 2.0, "alpha": 0.20, "decay_lambda": 1e-5}
            ]
        },
        use_dedup=True,
        batch_size=8,
        overwrite=True,
        show_progress=False,
    )
    saved_name = rows[0]["labels_file"]

    backend = ClusterViewerBackend(data_dir, runs_dir)
    server = create_viewer_server(backend, host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        base = f"http://127.0.0.1:{port}"
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

        # 1) HTML page
        with opener.open(f"{base}/") as resp:
            assert resp.status == 200
            html = resp.read().decode("utf-8")
            assert "Cluster Post Viewer" in html

        # 2) List saved files
        with opener.open(f"{base}/api/files") as resp:
            files_data = json.loads(resp.read().decode("utf-8"))
        assert len(files_data["files"]) == 1
        assert files_data["files"][0]["filename"] == saved_name

        # 3) Explicit POST /api/load
        req = urllib.request.Request(
            f"{base}/api/load",
            data=json.dumps({"path": saved_name}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(req) as resp:
            loaded = json.loads(resp.read().decode("utf-8"))
        assert loaded["loaded"] is True
        assert loaded["n_boilerplate"] == 6
        assert loaded["n_clusters"] == 2

        # 4) Query clusters sorted by hotness -> viral event (10 posts) must be #1
        with opener.open(f"{base}/api/clusters?sort_by=hotness&min_size=2") as resp:
            cl_data = json.loads(resp.read().decode("utf-8"))
        assert cl_data["total_matching"] == 2
        top_cluster = cl_data["items"][0]
        assert top_cluster["total_posts"] == 10
        assert top_cluster["unique_posts"] == 3
        assert top_cluster["total_comments"] == 2
        viral_cid = top_cluster["cluster_id"]

        # 5) Inspect cluster posts (grouped repost view vs all view)
        with opener.open(
            f"{base}/api/cluster/{viral_cid}?limit=10&strategy=spread&dedup_view=group"
        ) as resp:
            grouped = json.loads(resp.read().decode("utf-8"))
        assert grouped["total_posts"] == 10
        assert grouped["unique_posts"] == 3
        assert grouped["showing"] == 3
        assert max(p["repost_count_in_cluster"] for p in grouped["posts"]) == 8

        with opener.open(
            f"{base}/api/cluster/{viral_cid}?limit=20&strategy=head&dedup_view=all"
        ) as resp:
            expanded = json.loads(resp.read().decode("utf-8"))
        assert expanded["showing"] == 10

        # 6) Lazy comment inspection
        first_viral_idx = groups["viral_event"][0]
        with opener.open(f"{base}/api/post/{first_viral_idx}/comments") as resp:
            cmt_data = json.loads(resp.read().decode("utf-8"))
        assert len(cmt_data["comments"]) == 2
        assert "thực phẩm giả" in cmt_data["comments"][0]["content"]
    finally:
        server.shutdown()
        server.server_close()
        backend.close()
