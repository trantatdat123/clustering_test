"""Viettel AI embedding client and one-time checkpointed embedding runner."""

from __future__ import annotations

from abc import ABC, abstractmethod
import base64
import gc
import hashlib
from pathlib import Path
from typing import Iterator, Literal, Optional, Sequence, Union

import numpy as np
import pyarrow.parquet as pq
import torch

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

from .dataset import (
    COMMENT_EMBEDDINGS_FILENAME,
    COMMENTS_PARQUET_FILENAME,
    MANIFEST_FILENAME,
    POST_EMBEDDINGS_FILENAME,
    POSTS_PARQUET_FILENAME,
    DatasetManifest,
    _close_memmap,
)

ArrayLike2D = Union[np.ndarray, torch.Tensor]
EmbedTarget = Literal["all", "posts", "comments"]
_STORAGE_DTYPES = {"float16": np.float16, "float32": np.float32}


def estimate_tokens(text: str) -> int:
    """Fast conservative token estimate for Vietnamese & multilingual BPE models."""
    if not text:
        return 1
    return max(int(len(text.split()) * 1.5), (len(text) + 2) // 3, 1)


def chunk_text_by_tokens(
    text: str,
    max_tokens: Optional[int],
    overlap_tokens: int = 64,
) -> list[tuple[str, float]]:
    """Split long ``text`` into overlapping chunks ``(chunk_str, token_weight)``.

    Texts within ``max_tokens`` return a single 1-element list with zero copying.
    """
    if not text or max_tokens is None or max_tokens <= 0:
        return [(text, float(estimate_tokens(text)))]
    total_est = estimate_tokens(text)
    if total_est <= max_tokens:
        return [(text, float(total_est))]

    overlap_tokens = max(0, min(int(overlap_tokens), max_tokens // 2))
    max_word_chars = max(3, max_tokens * 3)
    char_step = max(1, max_word_chars - overlap_tokens * 3)

    words: list[str] = []
    for w in text.split():
        if len(w) <= max_word_chars:
            words.append(w)
        else:
            for pos in range(0, len(w), char_step):
                piece = w[pos : pos + max_word_chars]
                if piece:
                    words.append(piece)
                if pos + max_word_chars >= len(w):
                    break

    chunks: list[tuple[str, float]] = []
    n_words = len(words)
    start = 0
    while start < n_words:
        end = start
        char_len = 0
        while end < n_words:
            w_len = len(words[end])
            cand_chars = w_len if end == start else char_len + 1 + w_len
            cand_words = end - start + 1
            cand_tokens = max(int(cand_words * 1.5), (cand_chars + 2) // 3, 1)
            if end > start and cand_tokens > max_tokens:
                break
            char_len = cand_chars
            end += 1

        chunk_str = " ".join(words[start:end])
        chunks.append((chunk_str, float(estimate_tokens(chunk_str))))
        if end >= n_words:
            break

        if overlap_tokens <= 0:
            start = end
        else:
            back = end
            ov_chars = 0
            while back > start + 1:
                prev_len = len(words[back - 1])
                next_ov_chars = prev_len if back == end else ov_chars + 1 + prev_len
                next_ov_words = end - (back - 1)
                if max(int(next_ov_words * 1.5), (next_ov_chars + 2) // 3, 1) > overlap_tokens:
                    break
                ov_chars = next_ov_chars
                back -= 1
            start = max(start + 1, back)

    return chunks


def _merge_chunk_vectors(vecs: np.ndarray, weights: Sequence[float], normalize: bool) -> np.ndarray:
    """Length-weighted mean pooling over L2-normalized chunk embeddings."""
    if len(vecs) == 1:
        v = vecs[0]
        return v / max(float(np.linalg.norm(v)), 1e-12) if normalize else v

    norms = np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-12)
    unit_vecs = vecs / norms
    w = np.asarray(weights, dtype=np.float32)[:, None]
    weighted_sum = (unit_vecs * w).sum(axis=0)
    unit_merged = weighted_sum / max(float(np.linalg.norm(weighted_sum)), 1e-12)
    if normalize:
        return unit_merged
    avg_scale = float((norms[:, 0] * w[:, 0]).sum() / max(float(w.sum()), 1e-12))
    return unit_merged * avg_scale


def _iter_token_batches(
    texts: Sequence[str],
    max_batch_size: int,
    max_batch_tokens: Optional[int],
) -> Iterator[Sequence[str]]:
    """Split ``texts`` into sub-batches bounded by both item count and token budget."""
    if not texts:
        return
    if max_batch_tokens is None or max_batch_tokens <= 0:
        for i in range(0, len(texts), max_batch_size):
            yield texts[i : i + max_batch_size]
        return

    batch: list[str] = []
    tokens_in_batch = 0
    for txt in texts:
        t_cost = estimate_tokens(txt)
        if batch and (len(batch) >= max_batch_size or tokens_in_batch + t_cost > max_batch_tokens):
            yield batch
            batch = []
            tokens_in_batch = 0
        batch.append(txt)
        tokens_in_batch += t_cost
    if batch:
        yield batch


def _is_resizable_error(exc: Exception) -> bool:
    """Return True if splitting the batch or splitting text can recover from ``exc``."""
    if isinstance(exc, (ConnectionError, PermissionError)):
        return False
    cls_name = type(exc).__name__
    if cls_name in ("APIConnectionError", "AuthenticationError", "PermissionDeniedError"):
        return False
    status = getattr(exc, "status_code", None)
    if status in (400, 413, 422, 500, 502, 503, 504):
        return True
    if isinstance(exc, TimeoutError) or "Timeout" in cls_name:
        return True
    msg = str(exc).lower()
    return any(k in msg for k in ("token", "context length", "maximum context", "too large", "payload", "batch"))


def _split_text_midpoint(text: str) -> tuple[str, str]:
    mid = len(text) // 2
    split_at = text.rfind(" ", mid // 2, mid + mid // 2)
    if split_at <= 0:
        split_at = mid
    return text[:split_at].strip(), text[split_at:].strip()


class BaseEmbedder(ABC):
    embedding_dim: Optional[int] = None

    @abstractmethod
    def embed_batch(self, texts: Sequence[str]) -> ArrayLike2D:
        """Encode ``texts`` into a 2D array/tensor of shape ``(len(texts), D)``."""
        raise NotImplementedError


class ViettelAIEmbedder(BaseEmbedder):
    """OpenAI-compatible client for Viettel AI embedding service."""

    def __init__(
        self,
        api_key: str = "",
        base_url: str = "https://viettelai.vn/model-as-a-service/v1",
        model: str = "vai/VT-Embed-1B-v2",
        encoding_format: str = "base64",
        verify_tls: bool = False,
        timeout: float = 60.0,
        max_retries: int = 3,
    ) -> None:
        import httpx
        import openai

        self.model = model
        self.encoding_format = encoding_format
        self._http_client = httpx.Client(verify=verify_tls, timeout=timeout)
        self._client = openai.OpenAI(
            api_key=api_key,
            base_url=base_url,
            http_client=self._http_client,
            max_retries=max_retries,
        )

    @staticmethod
    def _decode_response(data: Sequence) -> np.ndarray:
        items = sorted(data, key=lambda d: d.index)
        if not items:
            return np.empty((0, 0), dtype=np.float32)
        if isinstance(items[0].embedding, str):
            return np.vstack(
                [np.frombuffer(base64.b64decode(d.embedding), dtype=np.float32) for d in items]
            )
        return np.asarray([d.embedding for d in items], dtype=np.float32)

    def embed_batch(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.embedding_dim or 0), dtype=np.float32)
        response = self._client.embeddings.create(
            input=list(texts),
            model=self.model,
            encoding_format=self.encoding_format,
        )
        return self._decode_response(response.data)

    def close(self) -> None:
        self._http_client.close()


class MockHashEmbedder(BaseEmbedder):
    """Deterministic offline embedder for local unit tests."""

    def __init__(self, embedding_dim: int = 64) -> None:
        self.embedding_dim = int(embedding_dim)

    def embed_batch(self, texts: Sequence[str]) -> np.ndarray:
        out = np.empty((len(texts), self.embedding_dim), dtype=np.float32)
        for i, text in enumerate(texts):
            seed = int.from_bytes(hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest(), "little")
            vec = np.random.default_rng(seed).standard_normal(self.embedding_dim).astype(np.float32)
            out[i] = vec / max(float(np.linalg.norm(vec)), 1e-12)
        return out


def _encode_call(embedder: BaseEmbedder, texts: Sequence[str]) -> np.ndarray:
    raw = embedder.embed_batch(texts)
    arr = raw.detach().cpu().to(torch.float32).numpy() if isinstance(raw, torch.Tensor) else np.asarray(raw, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] != len(texts):
        raise ValueError(f"Expected shape ({len(texts)}, D), got {tuple(arr.shape)}.")
    return arr


def _encode_chunks_resilient(
    embedder: BaseEmbedder,
    chunk_texts: Sequence[str],
    max_batch_size: int,
    max_batch_tokens: Optional[int],
    _depth: int = 0,
) -> np.ndarray:
    """Encode flat chunk strings with dynamic sub-batching, batch halving, and midpoint split+pool fallback."""
    def _run(sub: Sequence[str], depth: int) -> np.ndarray:
        try:
            return _encode_call(embedder, sub)
        except Exception as exc:
            if not _is_resizable_error(exc):
                raise
            if len(sub) > 1:
                mid = len(sub) // 2
                return np.vstack((_run(sub[:mid], depth), _run(sub[mid:], depth)))
            # Single chunk still exceeded server context -> split into 2 halves and weighted-pool them
            txt = sub[0]
            if depth >= 4 or len(txt) <= 32:
                raise
            left, right = _split_text_midpoint(txt)
            if not left or not right:
                raise
            v_lr = np.vstack((_run([left], depth + 1), _run([right], depth + 1)))
            w_lr = [float(estimate_tokens(left)), float(estimate_tokens(right))]
            return _merge_chunk_vectors(v_lr, w_lr, normalize=False)[None, :]

    parts = [_run(sub, _depth) for sub in _iter_token_batches(chunk_texts, max_batch_size, max_batch_tokens)]
    return np.vstack(parts)


def _encode_texts(
    embedder: BaseEmbedder,
    texts: Sequence[str],
    *,
    max_tokens: Optional[int],
    chunk_overlap_tokens: int,
    max_batch_size: int,
    max_batch_tokens: Optional[int],
    normalize: bool,
    np_dtype: np.dtype,
) -> np.ndarray:
    """Chunk overly long texts, batch-encode all chunks, and merge per text via weighted pooling."""
    flat_chunks: list[str] = []
    spans: list[tuple[int, int, list[float]]] = []
    for txt in texts:
        cw = chunk_text_by_tokens(txt, max_tokens, overlap_tokens=chunk_overlap_tokens)
        s = len(flat_chunks)
        flat_chunks.extend(c for c, _ in cw)
        spans.append((s, len(flat_chunks), [w for _, w in cw]))

    chunk_vecs = _encode_chunks_resilient(embedder, flat_chunks, max_batch_size, max_batch_tokens)
    dim = chunk_vecs.shape[1]
    out = np.empty((len(texts), dim), dtype=np_dtype)
    for i, (s, e, weights) in enumerate(spans):
        merged = _merge_chunk_vectors(chunk_vecs[s:e], weights, normalize=normalize)
        out[i] = merged.astype(np_dtype, copy=False)
    return out


def _open_memmap(path: Path, shape: tuple[int, int], dtype: np.dtype) -> np.memmap:
    if path.exists():
        mm = np.lib.format.open_memmap(path, mode="r+")
        if tuple(mm.shape) != shape or mm.dtype != dtype:
            _close_memmap(mm)
            raise ValueError(f"{path} has shape={mm.shape}, dtype={mm.dtype}; pass force_recompute=True.")
        return mm
    return np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape)


def run_one_time_embedding(
    dataset_dir: str | Path,
    embedder: BaseEmbedder,
    *,
    target: EmbedTarget = "all",
    batch_size: int = 128,
    max_tokens: Optional[int] = 1024,
    chunk_overlap_tokens: int = 64,
    max_batch_tokens: Optional[int] = 16384,
    dtype: str = "float32",
    normalize: bool = False,
    deduplicate: bool = True,
    checkpoint_every_batches: int = 20,
    force_recompute: bool = False,
    show_progress: bool = True,
) -> DatasetManifest:
    """Embed ``posts``, ``comments``, or ``all`` once and persist to ``.npy`` memmaps."""
    if target not in ("all", "posts", "comments"):
        raise ValueError(f"Unsupported target {target!r}. Use 'all', 'posts', or 'comments'.")
    if batch_size <= 0 or checkpoint_every_batches <= 0 or dtype not in _STORAGE_DTYPES:
        raise ValueError("Invalid batch_size, checkpoint_every_batches, or dtype.")

    do_posts = target in ("all", "posts")
    do_comments = target in ("all", "comments")

    root = Path(dataset_dir)
    manifest_path = root / MANIFEST_FILENAME
    manifest = DatasetManifest.load(manifest_path)
    post_path, cmt_path = root / POST_EMBEDDINGS_FILENAME, root / COMMENT_EMBEDDINGS_FILENAME

    posts_done = manifest.posts_cursor == manifest.num_posts and post_path.exists()
    cmts_done = manifest.comments_cursor == manifest.num_comments and cmt_path.exists()
    if not force_recompute and (not do_posts or posts_done) and (not do_comments or cmts_done):
        if posts_done and cmts_done and not manifest.completed:
            manifest.completed = True
            manifest.save(manifest_path)
        return manifest

    if force_recompute:
        if do_posts:
            post_path.unlink(missing_ok=True)
            manifest.posts_cursor = 0
        if do_comments:
            cmt_path.unlink(missing_ok=True)
            manifest.comments_cursor = 0
        if manifest.posts_cursor == 0 and manifest.comments_cursor == 0:
            manifest.embedding_dim = None
        manifest.completed = False
    else:
        if do_posts and manifest.posts_cursor > 0 and not post_path.exists():
            manifest.posts_cursor = 0
            manifest.completed = False
        if do_comments and manifest.comments_cursor > 0 and not cmt_path.exists():
            manifest.comments_cursor = 0
            manifest.completed = False

    if manifest.posts_cursor > 0 or manifest.comments_cursor > 0:
        if manifest.dtype != dtype or manifest.normalized != normalize:
            raise ValueError("Checkpoint dtype/normalize mismatch; pass force_recompute=True.")
    else:
        manifest.dtype, manifest.normalized = dtype, bool(normalize)

    np_dtype = np.dtype(_STORAGE_DTYPES[manifest.dtype])
    post_texts = pq.read_table(root / POSTS_PARQUET_FILENAME, columns=["content"])["content"].to_pylist()
    cmt_texts = pq.read_table(root / COMMENTS_PARQUET_FILENAME, columns=["content"])["content"].to_pylist()

    def _run_batch(batch_txts: Sequence[str]) -> np.ndarray:
        return _encode_texts(
            embedder,
            batch_txts,
            max_tokens=max_tokens,
            chunk_overlap_tokens=chunk_overlap_tokens,
            max_batch_size=batch_size,
            max_batch_tokens=max_batch_tokens,
            normalize=manifest.normalized,
            np_dtype=np_dtype,
        )

    dim = manifest.embedding_dim or embedder.embedding_dim
    probed: Optional[tuple[int, np.ndarray]] = None
    if dim is None:
        if do_posts and post_texts:
            vec = _run_batch(post_texts[:1])
            dim, probed = int(vec.shape[1]), (0, vec[0])
        elif do_comments and cmt_texts:
            vec = _run_batch(cmt_texts[:1])
            dim, probed = int(vec.shape[1]), (1, vec[0])
        else:
            dim = 0
    manifest.embedding_dim = int(dim)

    post_mm: Optional[np.memmap] = None
    cmt_mm: Optional[np.memmap] = None
    try:
        if do_posts or (deduplicate and manifest.posts_cursor > 0 and post_path.exists()):
            post_mm = _open_memmap(post_path, (len(post_texts), dim), np_dtype)
        if do_comments or (deduplicate and manifest.comments_cursor > 0 and cmt_path.exists()):
            cmt_mm = _open_memmap(cmt_path, (len(cmt_texts), dim), np_dtype)
        mms = (post_mm, cmt_mm)

        cache: dict[str, tuple[int, int]] = {}
        if deduplicate:
            if post_mm is not None:
                for i in range(manifest.posts_cursor):
                    cache.setdefault(post_texts[i], (0, i))
            if cmt_mm is not None:
                for i in range(manifest.comments_cursor):
                    cache.setdefault(cmt_texts[i], (1, i))

        if probed is not None:
            k, v = probed
            if (k == 0 and manifest.posts_cursor == 0) or (k == 1 and manifest.comments_cursor == 0):
                mms[k][0] = v
                if deduplicate:
                    cache[(post_texts if k == 0 else cmt_texts)[0]] = (k, 0)
                if k == 0:
                    manifest.posts_cursor = 1
                else:
                    manifest.comments_cursor = 1

        sections: list[tuple[int, str, list[str]]] = []
        if do_posts:
            sections.append((0, "posts", post_texts))
        if do_comments:
            sections.append((1, "comments", cmt_texts))

        for kind, name, texts in sections:
            mm = mms[kind]
            assert mm is not None
            cursor = manifest.posts_cursor if kind == 0 else manifest.comments_cursor
            if cursor >= len(texts):
                continue

            pbar = tqdm(total=len(texts), initial=cursor, desc=f"Embedding {name}", unit="text") if (show_progress and tqdm) else None
            since_flush = 0
            try:
                for start in range(cursor, len(texts), batch_size):
                    end = min(start + batch_size, len(texts))
                    if deduplicate:
                        unseen: list[str] = []
                        unseen_idx: dict[str, int] = {}
                        sources: list[tuple[int, int]] = []
                        for idx in range(start, end):
                            txt = texts[idx]
                            if txt in cache:
                                sources.append(cache[txt])
                            else:
                                pos = unseen_idx.setdefault(txt, len(unseen))
                                if pos == len(unseen):
                                    unseen.append(txt)
                                sources.append((2, pos))

                        vecs = _run_batch(unseen) if unseen else np.empty((0, dim), dtype=np_dtype)
                        for offset, (src_k, src_i) in enumerate(sources):
                            row = start + offset
                            if src_k < 2:
                                mm[row] = mms[src_k][src_i]
                            else:
                                mm[row] = vecs[src_i]
                                cache.setdefault(texts[row], (kind, row))
                    else:
                        mm[start:end] = _run_batch(texts[start:end])

                    if kind == 0:
                        manifest.posts_cursor = end
                    else:
                        manifest.comments_cursor = end

                    since_flush += 1
                    if since_flush >= checkpoint_every_batches:
                        mm.flush()
                        manifest.save(manifest_path)
                        since_flush = 0
                    if pbar is not None:
                        pbar.update(end - start)
            finally:
                mm.flush()
                manifest.save(manifest_path)
                if pbar is not None:
                    pbar.close()

        manifest.completed = (
            manifest.posts_cursor == len(post_texts)
            and manifest.comments_cursor == len(cmt_texts)
            and post_path.exists()
            and cmt_path.exists()
        )
        manifest.save(manifest_path)
        return manifest
    finally:
        _close_memmap(post_mm)
        _close_memmap(cmt_mm)
        del post_mm, cmt_mm
        gc.collect()


def embed_posts(dataset_dir: str | Path, embedder: BaseEmbedder, **kwargs) -> DatasetManifest:
    """Embed only ``posts.parquet`` -> ``post_embeddings.npy`` (idempotent & resumable)."""
    return run_one_time_embedding(dataset_dir, embedder, target="posts", **kwargs)


def embed_comments(dataset_dir: str | Path, embedder: BaseEmbedder, **kwargs) -> DatasetManifest:
    """Embed only ``comments.parquet`` -> ``comment_embeddings.npy`` (idempotent & resumable)."""
    return run_one_time_embedding(dataset_dir, embedder, target="comments", **kwargs)
