"""Unit tests for global chronological preparation, one-time embedding, and CSR access."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import pytest
import torch

from clustering_test.clustering import ClustererFactory
from clustering_test.pipeline import (
    BaseEmbedder,
    MockHashEmbedder,
    PostCommentDataset,
    TimeChunkBatch,
    ViettelAIEmbedder,
    chunk_text_by_tokens,
    embed_comments,
    embed_posts,
    estimate_tokens,
    normalize_content,
    parse_record_timestamp_ms,
    prepare_sorted_dataset,
    rechunk_existing_parquet_files,
    run_one_time_embedding,
)


def _write_raw_csv(path: Path, rows: list[tuple[dict, list[dict]]]) -> None:
    header = ["post"] + [f"comment{i}" for i in range(1, 21)]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for post_obj, comments in rows:
            cells = [json.dumps(post_obj, ensure_ascii=False)]
            for cmt in comments[:20]:
                cells.append(json.dumps(cmt, ensure_ascii=False))
            cells.extend([""] * (20 - len(comments[:20])))
            writer.writerow(cells)


def _make_sample_csv_dir(base_dir: Path) -> Path:
    raw_dir = base_dir / "raw_csvs"
    raw_dir.mkdir(parents=True, exist_ok=True)

    # File 1: intentionally descending & overlapping with File 2, plus zero timestamp and empty comments
    _write_raw_csv(
        raw_dir / "article_261015_000001.csv",
        [
            (
                {
                    "id": "p4",
                    "post_id": "pid4",
                    "published_time": "2026/10/15 23:59:44",
                    "published_timestamp": 1792083584000,
                    "content": "Bài viết mới nhất lúc 23:59",
                    "sentiment_score": 0.2,
                    "domain": "threads.net",
                },
                [
                    {
                        "id": "c4_late",
                        "comment_id": "cid4_2",
                        "post_id": "pid4",
                        "published_time": "2026/10/16 00:05:00",
                        "published_timestamp": 1792083900000,
                        "content": "\u200bComment muộn hơn   ",
                    },
                    {
                        "id": "c4_empty",
                        "comment_id": "cid4_empty",
                        "post_id": "pid4",
                        "published_time": "2026/10/16 00:01:00",
                        "published_timestamp": 1792083660000,
                        "content": None,
                    },
                    {
                        "id": "c4_early",
                        "comment_id": "cid4_1",
                        "post_id": "pid4",
                        "published_time": "2026/10/16 00:00:10",
                        "published_timestamp": 1792083610000,
                        "content": "Cool",
                    },
                ],
            ),
            (
                {
                    "id": "p2",
                    "post_id": "pid2",
                    "published_time": "2026/10/15 11:30:15",
                    "published_timestamp": 0,  # Zero timestamp bug in real crawl!
                    "content": "Bài có published_timestamp bằng 0",
                    "sentiment_score": -0.5,
                    "domain": "youtube.com",
                },
                [],
            ),
        ],
    )

    # File 2: overlaps timestamps with File 1, includes repeated text "Cool" & title fallback
    _write_raw_csv(
        raw_dir / "article_261015_000002.csv",
        [
            (
                {
                    "id": "p3",
                    "post_id": "pid3",
                    "published_time": "2026/10/15 15:00:00",
                    "published_timestamp": 1792051200000,
                    "title": "Tiêu đề dùng làm fallback",
                    "content": "   ",
                    "domain": "facebook.com",
                },
                [
                    {
                        "id": "c3_1",
                        "comment_id": "cid3_1",
                        "post_id": "pid3",
                        "published_time": "2026/10/15 15:10:00",
                        "published_timestamp": 1792051800000,
                        "content": "Cool",  # Duplicate text across comments
                    },
                ],
            ),
            (
                {
                    "id": "p1",
                    "post_id": "pid1",
                    "published_time": "2026/10/15 08:00:00",
                    "published_timestamp": 1792026000000,
                    "content": "Bài viết cũ nhất lúc 08:00",
                    "domain": "facebook.com",
                },
                [
                    {
                        "id": "c1_1",
                        "comment_id": "cid1_1",
                        "post_id": "pid1",
                        "published_time": "2026/10/15 08:05:00",
                        "published_timestamp": 1792026300000,
                        "content": "Bình luận đầu tiên",
                    },
                    {
                        "id": "c1_2",
                        "comment_id": "cid1_2",
                        "post_id": "pid1",
                        "published_time": "2026/10/15 08:15:00",
                        "published_timestamp": 1792026900000,
                        "content": "Bình luận thứ hai",
                    },
                ],
            ),
            # Duplicate post ID should be skipped when dedup_posts=True
            (
                {
                    "id": "p1",
                    "post_id": "pid1",
                    "published_time": "2026/10/15 08:00:00",
                    "published_timestamp": 1792026000000,
                    "content": "Bài viết cũ nhất lúc 08:00",
                    "domain": "facebook.com",
                },
                [],
            ),
        ],
    )
    return raw_dir


class CountingEmbedder(BaseEmbedder):
    """Wraps MockHashEmbedder, tracks exact calls and can simulate mid-run failures."""

    def __init__(self, dim: int = 16, fail_on_call: int | None = None) -> None:
        self._inner = MockHashEmbedder(embedding_dim=dim)
        self.embedding_dim = dim
        self.fail_on_call = fail_on_call
        self.calls: list[list[str]] = []

    def embed_batch(self, texts: Sequence[str]) -> np.ndarray:
        call_num = len(self.calls) + 1
        if self.fail_on_call is not None and call_num == self.fail_on_call:
            raise ConnectionError("Simulated server disconnect")
        self.calls.append(list(texts))
        return self._inner.embed_batch(texts)


def test_normalize_and_timestamp_parsing() -> None:
    assert normalize_content("\u200b  Xin   chào\n\tthế giới  ") == "Xin chào thế giới"
    assert normalize_content(None) == ""

    ts_zero_fallback = parse_record_timestamp_ms(
        {"published_time": "2026/10/15 11:30:15", "published_timestamp": 0}
    )
    ts_later = parse_record_timestamp_ms(
        {"published_time": "2026/10/15 15:00:00", "published_timestamp": 1792051200000}
    )
    assert ts_zero_fallback > 0
    assert ts_zero_fallback < ts_later


def test_global_chronological_sort_and_csr_offsets(tmp_path: Path) -> None:
    raw_dir = _make_sample_csv_dir(tmp_path)
    out_dir = tmp_path / "embedded"

    manifest = prepare_sorted_dataset(raw_dir, out_dir, show_progress=False)
    assert manifest.num_posts == 4
    assert manifest.num_comments == 5
    assert manifest.completed is False

    with PostCommentDataset.load(out_dir, mmap=True) as ds:
        ids = [ds.get_post_record(i)["id"] for i in range(ds.num_posts)]
        assert ids == ["p1", "p2", "p3", "p4"]

        ts = ds.post_timestamps
        assert bool(np.all(np.diff(ts) >= 0))

        # p3 fell back to title
        assert ds.get_post_record(2)["content"] == "Tiêu đề dùng làm fallback"

        # p2 has 0 comments
        c_p2, _ = ds.get_post_comments(1)
        assert c_p2 == []

        # p4 has 2 valid comments sorted ascending (empty comment dropped, zero-width stripped)
        c_p4, _ = ds.get_post_comments(3)
        assert [c["id"] for c in c_p4] == ["c4_early", "c4_late"]
        assert c_p4[1]["content"] == "Comment muộn hơn"


def test_one_time_embedding_idempotency_dedup_and_resume(tmp_path: Path) -> None:
    raw_dir = _make_sample_csv_dir(tmp_path)
    out_dir = tmp_path / "embedded"
    prepare_sorted_dataset(raw_dir, out_dir, show_progress=False)

    # 1. Simulate a server failure on batch call #2 (posts batch 1 succeeds, batch 2 fails)
    failing_embedder = CountingEmbedder(dim=16, fail_on_call=2)
    with pytest.raises(ConnectionError):
        run_one_time_embedding(
            out_dir,
            failing_embedder,
            batch_size=2,
            checkpoint_every_batches=1,
            deduplicate=True,
            show_progress=False,
        )

    # 2. Resume from checkpoint -> should complete remaining posts & comments only
    resume_embedder = CountingEmbedder(dim=16)
    manifest = run_one_time_embedding(
        out_dir,
        resume_embedder,
        batch_size=2,
        checkpoint_every_batches=1,
        deduplicate=True,
        show_progress=False,
    )
    assert manifest.completed is True
    assert manifest.posts_cursor == 4
    assert manifest.comments_cursor == 5
    assert manifest.embedding_dim == 16

    # Duplicate comment text "Cool" should only have been sent to server once across both runs
    all_sent = [txt for batch in (failing_embedder.calls + resume_embedder.calls) for txt in batch]
    assert all_sent.count("Cool") == 1
    assert len(all_sent) == 8  # 4 unique posts + 4 unique comment texts (out of 5 comments)

    # 3. Calling run_one_time_embedding again must be a strict no-op (0 server calls!)
    noop_embedder = CountingEmbedder(dim=16)
    manifest2 = run_one_time_embedding(
        out_dir,
        noop_embedder,
        batch_size=2,
        show_progress=False,
    )
    assert manifest2.completed is True
    assert len(noop_embedder.calls) == 0

    # 4. Verify saved embeddings match reference MockHashEmbedder and CSR lookups align
    ref = MockHashEmbedder(embedding_dim=16)
    with PostCommentDataset.load(out_dir, mmap=True, require_embeddings=True) as ds:
        assert ds.has_embeddings
        post_vecs = ds.post_embeddings_tensor()
        assert post_vecs.shape == (4, 16)

        # Duplicate comment "Cool" in p3 (post_idx=2) and p4 (post_idx=3) must have identical vectors
        c_p3, emb_p3 = ds.get_post_comments(2)
        c_p4, emb_p4 = ds.get_post_comments(3)
        assert emb_p3 is not None and emb_p4 is not None
        assert c_p3[0]["content"] == "Cool"
        assert c_p4[0]["content"] == "Cool"
        assert torch.allclose(emb_p3[0], emb_p4[0])
        assert torch.allclose(emb_p3[0], torch.from_numpy(ref.embed_batch(["Cool"])[0]))

        # Merged cluster comments sorted chronologically across posts [3, 0]
        merged_cmts, merged_emb = ds.get_posts_comments([3, 0], sort_by_time=True)
        assert [c["id"] for c in merged_cmts] == ["c1_1", "c1_2", "c4_early", "c4_late"]
        assert merged_emb is not None and merged_emb.shape == (4, 16)


def test_two_stage_clustering_integration(tmp_path: Path) -> None:
    raw_dir = _make_sample_csv_dir(tmp_path)
    out_dir = tmp_path / "embedded"
    prepare_sorted_dataset(raw_dir, out_dir, show_progress=False)
    run_one_time_embedding(
        out_dir,
        MockHashEmbedder(embedding_dim=12),
        batch_size=4,
        normalize=True,
        show_progress=False,
    )

    with PostCommentDataset.load(out_dir, mmap=True, require_embeddings=True) as ds:
        # Stage 1: Online Post Clustering along chronological stream
        post_clusterer = ClustererFactory.create("dbstream", r=1.5, decay_lambda=0.001, t_gap=100)
        post_labels: list[int] = []
        seen_ts: list[int] = []
        for idx, vec, ts_ms in ds.iter_post_stream(batch_size=None):
            seen_ts.append(ts_ms)
            post_clusterer.update(vec)
            post_labels.append(int(post_clusterer.predict_one(vec)))

        assert len(post_labels) == ds.num_posts
        assert seen_ts == sorted(seen_ts)

        # Stage 2: Comment Clustering for a specific post with >= 2 comments (p4 -> idx 3)
        cmts, cmt_vecs = ds.get_post_comments(3, as_tensor=True)
        assert len(cmts) == 2 and cmt_vecs is not None
        cmt_clusterer = ClustererFactory.create("dbstream", r=1.5, decay_lambda=0.001, t_gap=100)
        for v in cmt_vecs:
            cmt_clusterer.update(v)
        cmt_labels = [int(cmt_clusterer.predict_one(v)) for v in cmt_vecs]
        assert len(cmt_labels) == 2


def test_viettel_ai_decode_response_offline() -> None:
    """Pure offline unit test for base64 & float response decoding (no network request)."""
    import base64
    from types import SimpleNamespace

    v0 = np.array([1.0, -2.5, 3.25], dtype=np.float32)
    v1 = np.array([0.5, 4.0, -1.0], dtype=np.float32)

    # Out-of-order base64 items
    b64_items = [
        SimpleNamespace(index=1, embedding=base64.b64encode(v1.tobytes()).decode("ascii")),
        SimpleNamespace(index=0, embedding=base64.b64encode(v0.tobytes()).decode("ascii")),
    ]
    decoded_b64 = ViettelAIEmbedder._decode_response(b64_items)
    assert decoded_b64.dtype == np.float32
    assert np.allclose(decoded_b64, np.vstack([v0, v1]))

    # Float list items
    float_items = [
        SimpleNamespace(index=0, embedding=v0.tolist()),
        SimpleNamespace(index=1, embedding=v1.tolist()),
    ]
    decoded_flt = ViettelAIEmbedder._decode_response(float_items)
    assert np.allclose(decoded_flt, np.vstack([v0, v1]))


def test_separate_embed_posts_then_embed_comments(tmp_path: Path) -> None:
    raw_dir = _make_sample_csv_dir(tmp_path)
    out_dir = tmp_path / "embedded"
    prepare_sorted_dataset(raw_dir, out_dir, show_progress=False)

    # 1. Embed posts only
    emb_p = CountingEmbedder(dim=16)
    m1 = embed_posts(out_dir, emb_p, batch_size=2, show_progress=False)
    assert m1.posts_cursor == 4
    assert m1.comments_cursor == 0
    assert m1.completed is False

    with PostCommentDataset.load(out_dir, mmap=True) as ds:
        assert ds.has_post_embeddings is True
        assert ds.has_comment_embeddings is False
        assert ds.has_embeddings is False

    # 2. Embed comments separately afterwards
    emb_c = CountingEmbedder(dim=16)
    m2 = embed_comments(out_dir, emb_c, batch_size=2, show_progress=False)
    assert m2.posts_cursor == 4
    assert m2.comments_cursor == 5
    assert m2.completed is True

    # Calling embed_comments again is a strict no-op (0 calls)
    emb_noop = CountingEmbedder(dim=16)
    embed_comments(out_dir, emb_noop, batch_size=2, show_progress=False)
    assert len(emb_noop.calls) == 0

    with PostCommentDataset.load(out_dir, mmap=True, require_embeddings=True) as ds:
        assert ds.has_post_embeddings is True
        assert ds.has_comment_embeddings is True
        assert ds.has_embeddings is True
        cmts, vecs = ds.get_post_comments(3)
        assert len(cmts) == 2 and vecs is not None and vecs.shape == (2, 16)


def test_chunk_pooling_and_adaptive_batch_resize(tmp_path: Path) -> None:
    # 1. Short text stays a single chunk; long text splits into overlapping chunks <= max_tokens
    short_txt = "Bài viết ngắn gọn bình thường."
    assert chunk_text_by_tokens(short_txt, max_tokens=64) == [(short_txt, float(estimate_tokens(short_txt)))]

    long_prose = " ".join(f"tu_{i}" for i in range(120))
    chunks = chunk_text_by_tokens(long_prose, max_tokens=45, overlap_tokens=12)
    assert len(chunks) >= 3
    assert all(estimate_tokens(c) <= 45 for c, _ in chunks)
    # Overlap check: last word of chunk 0 must appear inside chunk 1
    last_word_c0 = chunks[0][0].split()[-1]
    assert last_word_c0 in chunks[1][0].split()
    # Tail word of original text is preserved in final chunk (nothing truncated!)
    assert "tu_119" in chunks[-1][0].split()

    unbroken = "A" * 1200
    ub_chunks = chunk_text_by_tokens(unbroken, max_tokens=50, overlap_tokens=10)
    assert len(ub_chunks) >= 8
    assert all(estimate_tokens(c) <= 50 for c, _ in ub_chunks)

    # 2. Verify exact length-weighted unit-norm mean pooling math + adaptive batch/midpoint fallback
    class StrictLimitEmbedder(BaseEmbedder):
        embedding_dim = 8

        def __init__(self) -> None:
            self._inner = MockHashEmbedder(8)
            self.call_sizes: list[int] = []

        def embed_batch(self, texts: Sequence[str]) -> np.ndarray:
            self.call_sizes.append(len(texts))
            if len(texts) > 2:
                raise RuntimeError("Batch payload too large (max 2 items)")
            for t in texts:
                if len(t) > 160:
                    raise ValueError("Maximum context length exceeded: too many tokens")
            # Scale raw vectors unevenly to verify per-chunk L2 norm happens BEFORE weighted sum
            vecs = self._inner.embed_batch(texts)
            scales = np.arange(1, len(texts) + 1, dtype=np.float32)[:, None] * 5.0
            return vecs * scales

    raw_dir = tmp_path / "raw_long"
    raw_dir.mkdir(parents=True, exist_ok=True)
    p0_text = " ".join(f"doan_mot_{i}" for i in range(45))  # multi-chunk, each chunk <= 160 chars
    p1_text = " ".join(f"qua_dai_{i}" for i in range(30))   # triggers server >160-char midpoint split+pool
    _write_raw_csv(
        raw_dir / "long.csv",
        [
            ({"id": "lp0", "post_id": "lp0", "published_time": "2026/10/15 10:00:00", "content": p0_text}, []),
            ({"id": "lp1", "post_id": "lp1", "published_time": "2026/10/15 10:01:00", "content": p1_text}, []),
        ],
    )

    out_dir = tmp_path / "embedded_long"
    prepare_sorted_dataset(raw_dir, out_dir, show_progress=False)

    strict_emb = StrictLimitEmbedder()
    manifest = embed_posts(
        out_dir,
        strict_emb,
        batch_size=4,
        max_tokens=40,           # chunks p0 into <=40-token (~120-char) chunks; p1 is ~45 tokens -> 2 chunks
        chunk_overlap_tokens=9,
        max_batch_tokens=None,
        normalize=True,
        show_progress=False,
    )
    assert manifest.posts_cursor == 2

    # Manually compute expected length-weighted mean of L2-normalized chunks for p0_text
    ref = MockHashEmbedder(8)
    p0_cw = chunk_text_by_tokens(p0_text, max_tokens=40, overlap_tokens=9)
    assert len(p0_cw) >= 2
    unit_chunk_vecs = ref.embed_batch([c for c, _ in p0_cw])  # already unit-norm from MockHashEmbedder
    w = np.array([wt for _, wt in p0_cw], dtype=np.float32)[:, None]
    expected_p0 = (unit_chunk_vecs * w).sum(axis=0)
    expected_p0 = expected_p0 / np.linalg.norm(expected_p0)

    with PostCommentDataset.load(out_dir, mmap=True) as ds:
        saved = ds.post_embeddings_tensor().numpy()
        assert saved.shape == (2, 8)
        assert np.allclose(saved[0], expected_p0, atol=1e-5)
        assert np.allclose(np.linalg.norm(saved, axis=1), 1.0, atol=1e-5)


def test_lazy_time_chunk_streaming_and_parquet_rechunk(tmp_path: Path) -> None:
    """Verify lazy loading, Parquet rechunking, time-window batching, and CSR lookups.

    Input:
        tmp_path (Path): Temporary pytest directory.

    Output:
        None (validates via assertions).

    Logic:
        1. Prepare the 4-post sample dataset with a single row group, run one-time embedding,
           and call ``rechunk_existing_parquet_files(..., row_group_size=2)`` to split Parquet
           files into multiple row groups without altering embeddings.
        2. Load with ``lazy=True`` and assert ``posts_table`` / ``comments_table`` are None.
        3. Stream ``iter_time_chunks(window_minutes=240.0, batch_size=1, columns=['id', 'content'])``
           and verify exact window boundaries, ``is_window_end`` flags, and bit-exact vectors/IDs.
        4. Verify lazy ``read_post_rows([3, 0])`` and ``get_posts_comments([3, 0], sort_by_time=True)``.
    """
    raw_dir = _make_sample_csv_dir(tmp_path)
    out_dir = tmp_path / "embedded_lazy"
    prepare_sorted_dataset(
        raw_dir, out_dir, parquet_row_group_size=100, show_progress=False
    )
    run_one_time_embedding(
        out_dir,
        MockHashEmbedder(embedding_dim=12),
        batch_size=4,
        normalize=True,
        show_progress=False,
    )

    rg_counts = rechunk_existing_parquet_files(out_dir, row_group_size=2)
    assert rg_counts["posts.parquet"] == 2
    assert rg_counts["comments.parquet"] == 3

    with PostCommentDataset.load(out_dir, mmap=True, lazy=False) as eager_ds:
        ref_vecs = eager_ds.post_embeddings_tensor()
        ref_ids = [eager_ds.get_post_record(i)["id"] for i in range(eager_ds.num_posts)]

    with PostCommentDataset.load(out_dir, mmap=True, lazy=True) as lazy_ds:
        assert lazy_ds.is_lazy is True
        assert lazy_ds.posts_table is None
        assert lazy_ds.comments_table is None

        # Posts are at 08:00 (p1), 11:30 (p2), 15:00 (p3), 23:59 (p4) -> 4-hour windows:
        # Window 0: [08:00, 12:00) -> p1, p2 (2 batches of size 1, is_window_end=[False, True])
        # Window 1: [12:00, 16:00) -> p3 (1 batch, is_window_end=True)
        # Window 2: [20:00, 24:00) -> p4 (1 batch, is_window_end=True)
        batches: list[TimeChunkBatch] = list(
            lazy_ds.iter_time_chunks(
                window_minutes=240.0,
                batch_size=1,
                columns=["id", "content"],
                load_embeddings=True,
            )
        )
        assert len(batches) == 4
        assert [b.window_idx for b in batches] == [0, 0, 1, 2]
        assert [b.is_window_end for b in batches] == [False, True, True, True]

        streamed_ids = [b.columns["id"][0] for b in batches]
        streamed_vecs = torch.cat([b.embeddings for b in batches if b.embeddings is not None], dim=0)
        assert streamed_ids == ref_ids
        assert torch.allclose(streamed_vecs, ref_vecs)

        # Verify lazy random row access across multiple row groups
        picked = lazy_ds.read_post_rows([3, 0], columns=["id", "content"])
        assert [r["id"] for r in picked] == ["p4", "p1"]

        # Verify lazy Stage-2 comments retrieval with chronological sort & subset columns
        cmts, cmt_vecs = lazy_ds.get_posts_comments(
            [3, 0], columns=["id", "content"], sort_by_time=True, as_tensor=True
        )
        assert [c["id"] for c in cmts] == ["c1_1", "c1_2", "c4_early", "c4_late"]
        assert "timestamp_ms" not in cmts[0]
        assert cmt_vecs is not None and cmt_vecs.shape == (4, 12)




