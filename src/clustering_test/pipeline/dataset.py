"""Storage schema, manifest, and lazy time-chunk streaming loader for two-stage clustering.

Provides :class:`DatasetManifest`, :class:`TimeChunkBatch`, and
:class:`PostCommentDataset` to read globally time-sorted posts, child comments
(indexed via CSR offsets), and precomputed dense embeddings persisted in
``data/`` with minimal RAM allocation.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
from typing import Any, Iterator, Optional, Sequence, Tuple, Union

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

MANIFEST_FILENAME = "manifest.json"
POSTS_PARQUET_FILENAME = "posts.parquet"
COMMENTS_PARQUET_FILENAME = "comments.parquet"
COMMENT_OFFSETS_FILENAME = "comment_offsets.npy"
POST_EMBEDDINGS_FILENAME = "post_embeddings.npy"
COMMENT_EMBEDDINGS_FILENAME = "comment_embeddings.npy"

_TORCH_TO_NUMPY_DTYPE = {
    torch.float16: np.float16,
    torch.float32: np.float32,
    torch.float64: np.float64,
}


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, path)


@dataclass
class DatasetManifest:
    """Metadata and one-time embedding progress stored in ``manifest.json``."""

    version: int = 1
    source_dir: str = ""
    num_posts: int = 0
    num_comments: int = 0
    min_timestamp_ms: int = 0
    max_timestamp_ms: int = 0
    embedding_dim: Optional[int] = None
    dtype: str = "float32"
    normalized: bool = False
    posts_cursor: int = 0
    comments_cursor: int = 0
    completed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DatasetManifest":
        return cls(
            version=int(data.get("version", 1)),
            source_dir=str(data.get("source_dir", "")),
            num_posts=int(data.get("num_posts", 0)),
            num_comments=int(data.get("num_comments", 0)),
            min_timestamp_ms=int(data.get("min_timestamp_ms", 0)),
            max_timestamp_ms=int(data.get("max_timestamp_ms", 0)),
            embedding_dim=(
                int(data["embedding_dim"])
                if data.get("embedding_dim") is not None
                else None
            ),
            dtype=str(data.get("dtype", "float32")),
            normalized=bool(data.get("normalized", False)),
            posts_cursor=int(data.get("posts_cursor", 0)),
            comments_cursor=int(data.get("comments_cursor", 0)),
            completed=bool(data.get("completed", False)),
        )

    def save(self, path: str | Path) -> None:
        _atomic_write_json(Path(path), self.to_dict())

    @classmethod
    def load(cls, path: str | Path) -> "DatasetManifest":
        manifest_path = Path(path)
        with manifest_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data)


@dataclass(slots=True)
class TimeChunkBatch:
    """One bounded-memory batch belonging to a chronological time window.

    Attributes:
        window_idx (int): Zero-based sequential index of the non-empty time window.
        window_start_ms (int): Inclusive start timestamp of the time window (epoch ms).
        window_end_ms (int): Exclusive end timestamp of the time window (epoch ms).
        start_idx (int): Inclusive starting post index of this sub-batch.
        end_idx (int): Exclusive ending post index of this sub-batch.
        is_window_end (bool): True if this sub-batch completes the current time window.
        embeddings (Optional[torch.Tensor]): Tensor of shape ``(end_idx - start_idx, D)``,
            or None when ``load_embeddings=False``.
        columns (dict[str, list[Any]]): Requested metadata columns for ``[start_idx, end_idx)``.
    """

    window_idx: int
    window_start_ms: int
    window_end_ms: int
    start_idx: int
    end_idx: int
    is_window_end: bool
    embeddings: Optional[torch.Tensor]
    columns: dict[str, list[Any]]

    def __len__(self) -> int:
        return self.end_idx - self.start_idx


def _to_torch_tensor(array: np.ndarray, dtype: torch.dtype) -> torch.Tensor:
    np_dtype = _TORCH_TO_NUMPY_DTYPE.get(dtype)
    if np_dtype is not None:
        return torch.from_numpy(np.array(array, dtype=np_dtype, copy=True))
    return torch.tensor(np.array(array, copy=True), dtype=dtype)


def _close_memmap(arr: Optional[np.ndarray]) -> None:
    if isinstance(arr, np.memmap) and getattr(arr, "_mmap", None) is not None:
        arr._mmap.close()


class NpySliceReader:
    """Seek-based binary reader for 2D C-contiguous ``.npy`` files without mmap Working Set bloat.

    On Windows, scanning a multi-GB ``np.memmap`` pins pages into the process Working Set.
    ``NpySliceReader`` seeks directly to the requested byte offset and reads only the
    requested rows via ``np.fromfile``.
    """

    def __init__(self, path: str | Path) -> None:
        """Open a 2D C-contiguous ``.npy`` file and parse its binary header.

        Input:
            path (str | Path): Path to an existing 2D C-contiguous ``.npy`` file.

        Output:
            None (initializes ``path``, ``shape``, ``dtype``, ``_data_offset``, ``_row_bytes``, ``_file``).

        Logic:
            1. Open ``path`` in binary read mode and parse the ``.npy`` magic version
               and header via ``np.lib.format``.
            2. Validate that the array is 2D and C-contiguous (``fortran_order == False``).
            3. Record ``_data_offset = f.tell()`` and ``_row_bytes = shape[1] * dtype.itemsize``.
        """
        self.path = Path(path)
        self._file = self.path.open("rb")
        try:
            major, minor = np.lib.format.read_magic(self._file)
            if (major, minor) == (1, 0):
                shape, fortran_order, dtype = np.lib.format.read_array_header_1_0(self._file)
            elif (major, minor) == (2, 0):
                shape, fortran_order, dtype = np.lib.format.read_array_header_2_0(self._file)
            else:
                shape, fortran_order, dtype = np.lib.format._read_array_header(
                    self._file, version=(major, minor)
                )
            if fortran_order or len(shape) != 2:
                raise ValueError(
                    f"NpySliceReader requires a 2D C-contiguous .npy array, "
                    f"got shape={shape}, fortran_order={fortran_order}."
                )
            self.shape: Tuple[int, int] = (int(shape[0]), int(shape[1]))
            self.dtype: np.dtype = np.dtype(dtype)
            self._data_offset: int = int(self._file.tell())
            self._row_bytes: int = int(self.shape[1] * self.dtype.itemsize)
        except Exception:
            self._file.close()
            raise

    def read_slice(self, start: int, end: int) -> np.ndarray:
        """Read contiguous rows ``[start, end)`` directly from disk via ``seek`` + ``fromfile``.

        Input:
            start (int): Inclusive start row index.
            end (int): Exclusive end row index.

        Output:
            np.ndarray: Newly allocated 2D array of shape ``(end - start, shape[1])``.

        Logic:
            1. Clamp ``[start, end)`` into ``[0, shape[0]]``; return empty ``(0, D)`` if ``e <= s``.
            2. Seek to ``_data_offset + s * _row_bytes`` and read ``(e - s) * D`` scalars.
        """
        s = max(0, int(start))
        e = min(self.shape[0], int(end))
        if e <= s:
            return np.empty((0, self.shape[1]), dtype=self.dtype)
        self._file.seek(self._data_offset + s * self._row_bytes)
        count = (e - s) * self.shape[1]
        return np.fromfile(self._file, dtype=self.dtype, count=count).reshape(e - s, self.shape[1])

    def read_rows(self, row_indices: Sequence[int]) -> np.ndarray:
        """Read arbitrary (possibly unsorted) row indices using forward-ordered disk seeks.

        Input:
            row_indices (Sequence[int]): Row positions in ``[0, shape[0])``.

        Output:
            np.ndarray: 2D array of shape ``(len(row_indices), shape[1])`` matching ``row_indices`` order.

        Logic:
            1. Validate bounds and handle empty ``row_indices``.
            2. Sort requested positions by ascending row index to perform forward-only seeks,
               reading contiguous runs in single ``fromfile`` calls when adjacent rows occur.
            3. Scatter each read row back into its original output position.
        """
        n_req = len(row_indices)
        if n_req == 0:
            return np.empty((0, self.shape[1]), dtype=self.dtype)

        norm_idx = np.empty(n_req, dtype=np.int64)
        for pos, raw_i in enumerate(row_indices):
            idx = int(raw_i)
            if idx < 0:
                idx += self.shape[0]
            if idx < 0 or idx >= self.shape[0]:
                raise IndexError(f"Row index {raw_i} out of bounds for shape {self.shape}.")
            norm_idx[pos] = idx

        order = np.argsort(norm_idx, kind="mergesort")
        out = np.empty((n_req, self.shape[1]), dtype=self.dtype)
        i = 0
        while i < n_req:
            run_start_row = int(norm_idx[order[i]])
            j = i + 1
            while j < n_req and int(norm_idx[order[j]]) <= int(norm_idx[order[j - 1]]) + 1:
                j += 1
            run_end_row = int(norm_idx[order[j - 1]]) + 1
            block = self.read_slice(run_start_row, run_end_row)
            for k in range(i, j):
                orig_pos = int(order[k])
                out[orig_pos] = block[int(norm_idx[orig_pos]) - run_start_row]
            i = j
        return out

    def close(self) -> None:
        """Close the underlying binary file handle.

        Input:
            None.
        Output:
            None.
        Logic:
            Close ``self._file`` if it is still open.
        """
        if getattr(self, "_file", None) is not None and not self._file.closed:
            self._file.close()

    def __enter__(self) -> "NpySliceReader":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def _empty_table_for_columns(
    schema: pa.Schema, columns: Optional[Sequence[str]]
) -> pa.Table:
    if columns is None:
        sub_schema = schema
    else:
        sub_schema = pa.schema([schema.field(col) for col in columns])
    return sub_schema.empty_table()


def _read_parquet_slice(
    pf: pq.ParquetFile,
    start: int,
    end: int,
    columns: Optional[Sequence[str]] = None,
) -> pa.Table:
    """Read a contiguous row slice ``[start, end)`` from ``pf`` using minimal row groups.

    Input:
        pf (pq.ParquetFile): Open ParquetFile handle.
        start (int): Inclusive start row index (``0 <= start <= end``).
        end (int): Exclusive end row index (``start <= end <= pf.metadata.num_rows``).
        columns (Optional[Sequence[str]]): Subset of column names to read (None = all columns).

    Output:
        pa.Table: Arrow table with exactly ``end - start`` rows covering ``[start, end)``.

    Logic:
        1. Return an empty table with matching schema when ``end <= start``.
        2. Scan row-group metadata lengths to find only row-group indices overlapping
           ``[start, end)`` and record the starting global row offset ``base_row`` of the
           first overlapping row group.
        3. Call ``pf.read_row_groups(rg_indices, columns=...)`` so unrelated row groups are
           never decompressed, then slice ``table.slice(start - base_row, end - start)``.
    """
    col_list = list(columns) if columns is not None else None
    if end <= start:
        return _empty_table_for_columns(pf.schema_arrow, col_list)

    meta = pf.metadata
    rg_indices: list[int] = []
    base_row = 0
    cursor = 0
    for rg_id in range(meta.num_row_groups):
        rg_rows = meta.row_group(rg_id).num_rows
        rg_end = cursor + rg_rows
        if rg_end > start and cursor < end:
            if not rg_indices:
                base_row = cursor
            rg_indices.append(rg_id)
        cursor = rg_end
        if cursor >= end:
            break

    if not rg_indices:
        return _empty_table_for_columns(pf.schema_arrow, col_list)

    table = pf.read_row_groups(rg_indices, columns=col_list)
    return table.slice(start - base_row, end - start)


def _read_parquet_indices(
    pf: pq.ParquetFile,
    indices: np.ndarray,
    columns: Optional[Sequence[str]] = None,
) -> pa.Table:
    """Read arbitrary (possibly unsorted) row indices from ``pf`` using minimal row groups.

    Input:
        pf (pq.ParquetFile): Open ParquetFile handle.
        indices (np.ndarray): 1D int64 array of row positions in ``[0, pf.metadata.num_rows)``.
        columns (Optional[Sequence[str]]): Subset of column names to read (None = all columns).

    Output:
        pa.Table: Arrow table containing ``len(indices)`` rows in the exact order of ``indices``.

    Logic:
        1. Return an empty table with matching schema when ``len(indices) == 0``.
        2. Compute cumulative row-group boundaries ``rg_starts`` and map each index via
           ``np.searchsorted`` to ``(rg_id, local_offset)``.
        3. Read each referenced row group exactly once via ``pf.read_row_group``, gather its
           local offsets via ``.take(...)``, concatenate the partial tables, and permute back
           to the exact original order of ``indices``.
    """
    col_list = list(columns) if columns is not None else None
    idx_arr = np.asarray(indices, dtype=np.int64)
    if len(idx_arr) == 0:
        return _empty_table_for_columns(pf.schema_arrow, col_list)

    meta = pf.metadata
    num_rgs = meta.num_row_groups
    rg_starts = np.empty(num_rgs + 1, dtype=np.int64)
    rg_starts[0] = 0
    for rg_id in range(num_rgs):
        rg_starts[rg_id + 1] = rg_starts[rg_id] + meta.row_group(rg_id).num_rows

    rg_ids = np.searchsorted(rg_starts, idx_arr, side="right") - 1
    rg_groups: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for orig_pos, (rg_id, global_row) in enumerate(zip(rg_ids.tolist(), idx_arr.tolist())):
        rg_groups[rg_id].append((orig_pos, global_row - int(rg_starts[rg_id])))

    parts: list[pa.Table] = []
    orig_positions: list[int] = []
    for rg_id in sorted(rg_groups.keys()):
        pairs = rg_groups[rg_id]
        local_offsets = [off for _, off in pairs]
        orig_positions.extend(pos for pos, _ in pairs)
        rg_tbl = pf.read_row_group(rg_id, columns=col_list)
        parts.append(rg_tbl.take(pa.array(local_offsets, type=pa.int64())))

    combined = pa.concat_tables(parts) if len(parts) > 1 else parts[0]
    inv_order = np.argsort(np.asarray(orig_positions, dtype=np.int64))
    return combined.take(pa.array(inv_order, type=pa.int64()))


class PostCommentDataset:
    """Reader for globally time-sorted posts, comments, and saved embeddings.

    Supports both eager mode (``lazy=False``) and low-RAM streaming mode
    (``lazy=True``), where Parquet files are read only per requested row-group
    slice and embeddings stay memory-mapped on disk.
    """

    def __init__(
        self,
        dataset_dir: Path,
        manifest: DatasetManifest,
        comment_offsets: np.ndarray,
        posts_table: Optional[pa.Table] = None,
        comments_table: Optional[pa.Table] = None,
        post_embeddings: Optional[np.ndarray] = None,
        comment_embeddings: Optional[np.ndarray] = None,
        *,
        posts_pf: Optional[pq.ParquetFile] = None,
        comments_pf: Optional[pq.ParquetFile] = None,
        post_timestamps: Optional[np.ndarray] = None,
        post_emb_reader: Optional[NpySliceReader] = None,
    ) -> None:
        self.dataset_dir = Path(dataset_dir)
        self.manifest = manifest
        self.comment_offsets = comment_offsets
        self.posts_table = posts_table
        self.comments_table = comments_table
        self.post_embeddings = post_embeddings
        self.comment_embeddings = comment_embeddings
        self._posts_pf = posts_pf
        self._comments_pf = comments_pf
        self._post_emb_reader = post_emb_reader

        if post_timestamps is not None:
            self._post_timestamps: Optional[np.ndarray] = np.asarray(
                post_timestamps, dtype=np.int64
            )
        elif self.posts_table is not None and "timestamp_ms" in self.posts_table.column_names:
            self._post_timestamps = (
                self.posts_table["timestamp_ms"]
                .to_numpy(zero_copy_only=False)
                .astype(np.int64, copy=False)
            )
        else:
            self._post_timestamps = None

        self._comment_timestamps: Optional[np.ndarray] = (
            self.comments_table["timestamp_ms"]
            .to_numpy(zero_copy_only=False)
            .astype(np.int64, copy=False)
            if self.comments_table is not None and "timestamp_ms" in self.comments_table.column_names
            else None
        )

    @classmethod
    def load(
        cls,
        dataset_dir: str | Path,
        *,
        mmap: bool = True,
        lazy: bool = False,
        stream_embeddings: bool = False,
        load_text: bool = True,
        require_embeddings: bool = False,
    ) -> "PostCommentDataset":
        """Load a prepared (and optionally embedded) dataset from ``dataset_dir``.

        Input:
            dataset_dir (str | Path): Directory containing ``manifest.json``, Parquet files,
                CSR offsets, and optional ``.npy`` embeddings.
            mmap (bool): Open ``.npy`` arrays using read-only OS memory mapping (default True).
            lazy (bool): When True, do not load ``posts.parquet`` or ``comments.parquet`` into
                RAM; keep lightweight ``ParquetFile`` handles and load only the compact
                ``timestamp_ms`` column (~2.3 MB for 300k posts) for time-window indexing.
            stream_embeddings (bool): When True, open ``post_embeddings.npy`` via
                ``NpySliceReader`` (seek + fromfile) instead of ``np.memmap`` to prevent
                Windows OS Working Set bloat across multi-GB sequential scans.
            load_text (bool): Applies only when ``lazy=False``; include ``content`` column when True.
            require_embeddings (bool): Raise ``RuntimeError`` if embeddings are missing/incomplete.

        Output:
            PostCommentDataset: Initialized dataset reader.

        Logic:
            1. Validate and load ``manifest.json`` and ``comment_offsets.npy`` (mmap if ``mmap=True``).
            2. If ``lazy=True``, open ``ParquetFile`` handles for ``posts.parquet`` / ``comments.parquet``
               without materializing tables, and read only ``timestamp_ms`` from ``posts.parquet``.
            3. If ``lazy=False``, eagerly read ``posts.parquet`` and ``comments.parquet`` tables
               for backward compatibility.
            4. Open ``post_embeddings.npy`` via ``NpySliceReader`` (when ``stream_embeddings=True``)
               or ``np.load(..., mmap_mode=...)``, open ``comment_embeddings.npy``, and enforce
               ``require_embeddings`` if requested.
        """
        root = Path(dataset_dir)
        manifest_path = root / MANIFEST_FILENAME
        if not manifest_path.exists():
            raise FileNotFoundError(
                f"Manifest not found at {manifest_path}. Run prepare_sorted_dataset() first."
            )

        manifest = DatasetManifest.load(manifest_path)
        offsets_path = root / COMMENT_OFFSETS_FILENAME
        if not offsets_path.exists():
            raise FileNotFoundError(f"CSR comment_offsets not found at {offsets_path}.")

        mmap_mode = "r" if mmap else None
        comment_offsets = np.load(offsets_path, mmap_mode=mmap_mode)

        posts_path = root / POSTS_PARQUET_FILENAME
        comments_path = root / COMMENTS_PARQUET_FILENAME

        posts_table: Optional[pa.Table] = None
        comments_table: Optional[pa.Table] = None
        posts_pf: Optional[pq.ParquetFile] = None
        comments_pf: Optional[pq.ParquetFile] = None
        post_timestamps: Optional[np.ndarray] = None

        if lazy:
            if posts_path.exists():
                posts_pf = pq.ParquetFile(posts_path)
                post_timestamps = (
                    posts_pf.read(columns=["timestamp_ms"])["timestamp_ms"]
                    .to_numpy(zero_copy_only=False)
                    .astype(np.int64, copy=False)
                )
            if comments_path.exists():
                comments_pf = pq.ParquetFile(comments_path)
        else:
            post_cols = None if load_text else [
                "post_idx",
                "id",
                "post_id",
                "timestamp_ms",
                "published_time",
                "sentiment_score",
                "domain",
                "num_comments",
            ]
            comment_cols = None if load_text else [
                "comment_idx",
                "parent_post_idx",
                "id",
                "comment_id",
                "post_id",
                "timestamp_ms",
                "published_time",
                "sentiment_score",
            ]
            posts_table = pq.read_table(posts_path, columns=post_cols) if posts_path.exists() else None
            comments_table = pq.read_table(comments_path, columns=comment_cols) if comments_path.exists() else None

        post_emb_path = root / POST_EMBEDDINGS_FILENAME
        cmt_emb_path = root / COMMENT_EMBEDDINGS_FILENAME

        post_embeddings: Optional[np.ndarray] = None
        comment_embeddings: Optional[np.ndarray] = None
        post_emb_reader: Optional[NpySliceReader] = None

        if post_emb_path.exists():
            if stream_embeddings:
                post_emb_reader = NpySliceReader(post_emb_path)
            else:
                post_embeddings = np.load(post_emb_path, mmap_mode=mmap_mode)
        if cmt_emb_path.exists():
            comment_embeddings = np.load(cmt_emb_path, mmap_mode=mmap_mode)

        has_post_source = post_embeddings is not None or post_emb_reader is not None
        if require_embeddings and (not has_post_source or not manifest.completed):
            _close_memmap(post_embeddings)
            _close_memmap(comment_embeddings)
            _close_memmap(comment_offsets)
            if post_emb_reader is not None:
                post_emb_reader.close()
            raise RuntimeError(
                f"Embeddings in {root} are missing or incomplete "
                f"(completed={manifest.completed}, posts={manifest.posts_cursor}/{manifest.num_posts}, "
                f"comments={manifest.comments_cursor}/{manifest.num_comments}). "
                "Run run_one_time_embedding() first."
            )

        return cls(
            dataset_dir=root,
            manifest=manifest,
            comment_offsets=comment_offsets,
            posts_table=posts_table,
            comments_table=comments_table,
            post_embeddings=post_embeddings,
            comment_embeddings=comment_embeddings,
            posts_pf=posts_pf,
            comments_pf=comments_pf,
            post_timestamps=post_timestamps,
            post_emb_reader=post_emb_reader,
        )

    def close(self) -> None:
        """Close all underlying memory-mapped files, binary readers, and Parquet handles.

        Input:
            None.
        Output:
            None.
        Logic:
            Close OS mmap handles for ``post_embeddings``, ``comment_embeddings``, and
            ``comment_offsets``, close ``_post_emb_reader`` if open, then release references
            to ``ParquetFile`` handles so file descriptors are freed cleanly on Windows.
        """
        _close_memmap(self.post_embeddings)
        _close_memmap(self.comment_embeddings)
        _close_memmap(self.comment_offsets)
        if self._post_emb_reader is not None:
            self._post_emb_reader.close()
        self.post_embeddings = None
        self.comment_embeddings = None
        self._post_emb_reader = None
        self._posts_pf = None
        self._comments_pf = None

    def __enter__(self) -> "PostCommentDataset":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    @property
    def is_lazy(self) -> bool:
        return self.posts_table is None and self._posts_pf is not None

    @property
    def num_posts(self) -> int:
        return self.manifest.num_posts

    @property
    def num_comments(self) -> int:
        return self.manifest.num_comments

    @property
    def embedding_dim(self) -> Optional[int]:
        if self._post_emb_reader is not None:
            return int(self._post_emb_reader.shape[1])
        if self.post_embeddings is not None:
            return int(self.post_embeddings.shape[1])
        return self.manifest.embedding_dim

    @property
    def has_post_embeddings(self) -> bool:
        return (
            self.manifest.posts_cursor == self.manifest.num_posts
            and (self.post_embeddings is not None or self._post_emb_reader is not None)
        )

    @property
    def has_comment_embeddings(self) -> bool:
        return (
            self.manifest.comments_cursor == self.manifest.num_comments
            and self.comment_embeddings is not None
        )

    @property
    def has_embeddings(self) -> bool:
        return (
            self.manifest.completed
            and self.has_post_embeddings
            and self.has_comment_embeddings
        )

    @property
    def post_timestamps(self) -> np.ndarray:
        if self._post_timestamps is None:
            raise RuntimeError("Post timestamps are not available.")
        return self._post_timestamps

    @property
    def comment_timestamps(self) -> np.ndarray:
        if self._comment_timestamps is None:
            if self._comments_pf is None:
                raise RuntimeError("comments_table is not loaded.")
            self._comment_timestamps = (
                self._comments_pf.read(columns=["timestamp_ms"])["timestamp_ms"]
                .to_numpy(zero_copy_only=False)
                .astype(np.int64, copy=False)
            )
        return self._comment_timestamps

    def post_embeddings_tensor(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """Return all post embeddings as a contiguous torch.Tensor of shape (N_posts, D)."""
        return self.read_post_embedding_slice(0, self.num_posts, dtype=dtype)

    def read_post_embedding_slice(
        self,
        start: int,
        end: int,
        *,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Read a contiguous slice ``[start, end)`` of post embeddings as a CPU ``torch.Tensor``.

        Input:
            start (int): Inclusive start post index.
            end (int): Exclusive end post index.
            dtype (torch.dtype): Output tensor floating-point dtype (default ``torch.float32``).

        Output:
            torch.Tensor: Contiguous 2D tensor of shape ``(end - start, D)``.

        Logic:
            1. If ``_post_emb_reader`` is active (``stream_embeddings=True``), read directly via
               ``NpySliceReader.read_slice`` without polluting OS mmap Working Set.
            2. Otherwise slice ``self.post_embeddings[start:end]`` and convert to ``torch.Tensor``.
        """
        if self._post_emb_reader is not None:
            arr = self._post_emb_reader.read_slice(start, end)
            return _to_torch_tensor(arr, dtype=dtype)
        if self.post_embeddings is not None:
            s = max(0, int(start))
            e = min(int(self.post_embeddings.shape[0]), int(end))
            return _to_torch_tensor(self.post_embeddings[s:e], dtype=dtype)
        raise RuntimeError("Post embeddings have not been computed yet.")

    def read_post_embedding_rows(
        self,
        row_indices: Sequence[int],
        *,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Read arbitrary (possibly non-contiguous) post embedding rows as a CPU ``torch.Tensor``.

        Input:
            row_indices (Sequence[int]): Sequence of post indices to load.
            dtype (torch.dtype): Output tensor dtype (default ``torch.float32``).

        Output:
            torch.Tensor: Contiguous 2D tensor of shape ``(len(row_indices), D)``.

        Logic:
            1. Delegate to ``NpySliceReader.read_rows`` when ``stream_embeddings=True``.
            2. Otherwise index ``self.post_embeddings`` via an int64 array and convert to tensor.
        """
        if self._post_emb_reader is not None:
            arr = self._post_emb_reader.read_rows(row_indices)
            return _to_torch_tensor(arr, dtype=dtype)
        if self.post_embeddings is not None:
            if len(row_indices) == 0:
                empty = np.empty((0, self.post_embeddings.shape[1]), dtype=self.post_embeddings.dtype)
                return _to_torch_tensor(empty, dtype=dtype)
            idx_arr = np.asarray(row_indices, dtype=np.int64)
            return _to_torch_tensor(self.post_embeddings[idx_arr], dtype=dtype)
        raise RuntimeError("Post embeddings have not been computed yet.")

    def comment_range(self, post_idx: int) -> Tuple[int, int]:
        """Return contiguous ``(start, end)`` slice bounds in comments for ``post_idx``."""
        if post_idx < 0:
            post_idx += self.num_posts
        if post_idx < 0 or post_idx >= self.num_posts:
            raise IndexError(f"post_idx {post_idx} out of bounds for {self.num_posts} posts.")
        return int(self.comment_offsets[post_idx]), int(self.comment_offsets[post_idx + 1])

    def num_comments_for_post(self, post_idx: int) -> int:
        start, end = self.comment_range(post_idx)
        return end - start

    def read_post_slice(
        self,
        start: int,
        end: int,
        columns: Optional[Sequence[str]] = None,
    ) -> dict[str, list[Any]]:
        """Read a contiguous slice ``[start, end)`` of post columns in column-dict form.

        Input:
            start (int): Inclusive start post index.
            end (int): Exclusive end post index.
            columns (Optional[Sequence[str]]): Specific columns to load (None = all columns).

        Output:
            dict[str, list[Any]]: Mapping ``{column_name: list_of_values}`` of length ``end - start``.

        Logic:
            1. Clamp ``[start, end)`` into ``[0, num_posts]``.
            2. If ``posts_table`` is resident in RAM, slice it directly; otherwise read only
               the overlapping Parquet row groups via ``_read_parquet_slice``.
            3. Convert the resulting small Arrow slice to a Python column dict.
        """
        s = max(0, int(start))
        e = min(self.num_posts, int(end))
        if self.posts_table is not None:
            tbl = self.posts_table.slice(s, max(0, e - s))
            if columns is not None:
                tbl = tbl.select(list(columns))
            return tbl.to_pydict()
        if self._posts_pf is None:
            raise RuntimeError("posts.parquet is not available.")
        return _read_parquet_slice(self._posts_pf, s, e, columns=columns).to_pydict()

    def read_post_rows(
        self,
        row_indices: Sequence[int],
        columns: Optional[Sequence[str]] = None,
    ) -> list[dict[str, Any]]:
        """Read specific (possibly non-contiguous) post rows without loading the full table.

        Input:
            row_indices (Sequence[int]): Post indices to retrieve (negative indices supported).
            columns (Optional[Sequence[str]]): Specific columns to load (None = all columns).

        Output:
            list[dict[str, Any]]: List of post record dicts ordered to match ``row_indices``.

        Logic:
            1. Normalize negative indices and validate bounds in ``[0, num_posts)``.
            2. If ``posts_table`` is resident in RAM, use ``table.take(...)``; otherwise call
               ``_read_parquet_indices`` on ``_posts_pf`` to decompress only row groups holding
               the requested indices.
        """
        if len(row_indices) == 0:
            return []
        norm_idx: list[int] = []
        for raw_i in row_indices:
            idx = int(raw_i)
            if idx < 0:
                idx += self.num_posts
            if idx < 0 or idx >= self.num_posts:
                raise IndexError(f"post_idx {raw_i} out of bounds for {self.num_posts} posts.")
            norm_idx.append(idx)

        idx_arr = np.asarray(norm_idx, dtype=np.int64)
        if self.posts_table is not None:
            tbl = self.posts_table.take(pa.array(idx_arr, type=pa.int64()))
            if columns is not None:
                tbl = tbl.select(list(columns))
            return tbl.to_pylist()
        if self._posts_pf is None:
            raise RuntimeError("posts.parquet is not available.")
        return _read_parquet_indices(self._posts_pf, idx_arr, columns=columns).to_pylist()

    def get_post_record(
        self,
        post_idx: int,
        columns: Optional[Sequence[str]] = None,
    ) -> dict[str, Any]:
        """Return metadata & content dict for a single post by chronological index.

        Input:
            post_idx (int): Chronological index of the post (supports negative indexing).
            columns (Optional[Sequence[str]]): Optional column subset to read.

        Output:
            dict[str, Any]: Post record dictionary.

        Logic:
            Delegate directly to ``read_post_rows([post_idx], columns=columns)[0]`` so both
            eager and lazy modes share one consistent bounds-checked implementation.
        """
        return self.read_post_rows([post_idx], columns=columns)[0]

    def iter_post_stream(
        self,
        batch_size: Optional[int] = None,
        *,
        start: int = 0,
        end: Optional[int] = None,
        dtype: torch.dtype = torch.float32,
    ) -> Iterator[Any]:
        """Yield post embeddings in ascending global chronological order for Stage-1 clustering.

        - When ``batch_size is None``: yields ``(post_idx, emb_1d_tensor, timestamp_ms)``.
        - When ``batch_size >= 1``: yields ``(chunk_start, chunk_end, emb_2d_tensor, timestamps_np)``.
        """
        if self.post_embeddings is None and self._post_emb_reader is None:
            raise RuntimeError("Post embeddings have not been computed yet.")

        n = self.num_posts
        s = max(0, int(start))
        e = n if end is None else min(n, int(end))
        ts = self._post_timestamps

        if batch_size is None:
            for idx in range(s, e):
                vec = self.read_post_embedding_slice(idx, idx + 1, dtype=dtype)[0]
                t_val = int(ts[idx]) if ts is not None else 0
                yield idx, vec, t_val
            return

        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}.")

        for chunk_start in range(s, e, batch_size):
            chunk_end = min(chunk_start + batch_size, e)
            vecs = self.read_post_embedding_slice(chunk_start, chunk_end, dtype=dtype)
            chunk_ts = (
                ts[chunk_start:chunk_end]
                if ts is not None
                else np.zeros(chunk_end - chunk_start, dtype=np.int64)
            )
            yield chunk_start, chunk_end, vecs, chunk_ts

    def iter_time_chunks(
        self,
        window_minutes: float = 15.0,
        *,
        batch_size: Optional[int] = 512,
        start: int = 0,
        end: Optional[int] = None,
        columns: Optional[Sequence[str]] = None,
        load_embeddings: bool = True,
        dtype: torch.dtype = torch.float32,
    ) -> Iterator[TimeChunkBatch]:
        """Stream posts partitioned by chronological time windows and bounded sub-batches.

        Input:
            window_minutes (float): Width of each time chunk in minutes (must be > 0).
            batch_size (Optional[int]): Maximum posts per yielded sub-batch to cap RAM allocation
                (``>= 1``, or ``None`` to yield each entire time window as one batch).
            start (int): Inclusive start post index (default 0).
            end (Optional[int]): Exclusive end post index (None = up to available posts).
            columns (Optional[Sequence[str]]): Post metadata columns to read per batch
                (None = skip Parquet reads completely).
            load_embeddings (bool): Slice embeddings from memory-mapped ``post_embeddings.npy``
                when True; set False for text-only clusterers like ``SDEDPMM``.
            dtype (torch.dtype): Output tensor dtype when ``load_embeddings=True``.

        Output:
            Iterator[TimeChunkBatch]: Chronological stream of ``TimeChunkBatch`` instances,
            with ``is_window_end=True`` on the final sub-batch of every non-empty time window.

        Logic:
            1. Validate ``window_minutes > 0`` and ``batch_size``; when ``load_embeddings=True``,
               clamp ``end`` to ``manifest.posts_cursor`` so unembedded rows are never read.
            2. Compute ``step_ms = max(1, int(round(window_minutes * 60_000)))`` and walk the
               globally sorted ``post_timestamps[s:e]`` using ``np.searchsorted`` to find exact
               row bounds ``[w_s, w_e)`` for each non-empty time window ``[win_start, win_end)``.
            3. Partition ``[w_s, w_e)`` into sub-batches ``[b_s, b_e)`` of size at most
               ``batch_size``, loading only that slice's embeddings and requested Parquet columns
               on demand before yielding.
        """
        if window_minutes <= 0.0:
            raise ValueError(f"window_minutes must be > 0, got {window_minutes}.")
        if batch_size is not None and batch_size <= 0:
            raise ValueError(f"batch_size must be positive or None, got {batch_size}.")
        if load_embeddings and self.post_embeddings is None and self._post_emb_reader is None:
            raise RuntimeError("Post embeddings have not been computed yet.")

        s = max(0, int(start))
        max_end = self.num_posts
        if load_embeddings:
            max_end = min(max_end, int(self.manifest.posts_cursor))
        e = max_end if end is None else min(max_end, int(end))
        if s >= e:
            return

        ts = self.post_timestamps
        step_ms = max(1, int(round(float(window_minutes) * 60_000.0)))
        col_list = list(columns) if columns else None

        window_idx = 0
        cur_row = s
        win_start_ms = int(ts[cur_row])

        while cur_row < e:
            cur_ts = int(ts[cur_row])
            if cur_ts >= win_start_ms + step_ms:
                # Jump directly over empty time gaps in O(1)
                steps_skipped = (cur_ts - win_start_ms) // step_ms
                win_start_ms += steps_skipped * step_ms

            win_end_ms = win_start_ms + step_ms
            w_end = int(np.searchsorted(ts, win_end_ms, side="left"))
            if w_end > e:
                w_end = e
            if w_end <= cur_row:
                w_end = cur_row + 1

            sub_step = (w_end - cur_row) if batch_size is None else int(batch_size)
            for b_start in range(cur_row, w_end, sub_step):
                b_end = min(b_start + sub_step, w_end)
                emb_t = (
                    self.read_post_embedding_slice(b_start, b_end, dtype=dtype)
                    if load_embeddings
                    else None
                )
                col_dict = (
                    self.read_post_slice(b_start, b_end, columns=col_list)
                    if col_list is not None
                    else {}
                )
                yield TimeChunkBatch(
                    window_idx=window_idx,
                    window_start_ms=win_start_ms,
                    window_end_ms=win_end_ms,
                    start_idx=b_start,
                    end_idx=b_end,
                    is_window_end=(b_end == w_end),
                    embeddings=emb_t,
                    columns=col_dict,
                )

            window_idx += 1
            cur_row = w_end
            win_start_ms = win_end_ms

    def get_post_comments(
        self,
        post_idx: int,
        *,
        columns: Optional[Sequence[str]] = None,
        as_tensor: bool = True,
        dtype: torch.dtype = torch.float32,
    ) -> Tuple[list[dict[str, Any]], Optional[Union[torch.Tensor, np.ndarray]]]:
        """O(1) retrieval of all valid comments and embeddings belonging to ``post_idx``.

        Input:
            post_idx (int): Chronological post index.
            columns (Optional[Sequence[str]]): Subset of comment columns to read (None = all).
            as_tensor (bool): Convert embeddings to ``torch.Tensor`` when True, else NumPy array.
            dtype (torch.dtype): Tensor dtype when ``as_tensor=True``.

        Output:
            Tuple[list[dict[str, Any]], Optional[torch.Tensor | np.ndarray]]: Comment records
            and matching embeddings slice (or None if comments are not yet embedded up to ``end``).

        Logic:
            1. Lookup contiguous bounds ``(start, end)`` via CSR ``comment_offsets``.
            2. Read comment metadata from ``comments_table`` (eager) or minimal row groups via
               ``_read_parquet_slice`` (lazy).
            3. Slice ``comment_embeddings[start:end]`` only when embeddings cover ``end``.
        """
        start, end = self.comment_range(post_idx)
        length = end - start

        if length == 0:
            records: list[dict[str, Any]] = []
        elif self.comments_table is not None:
            tbl = self.comments_table.slice(start, length)
            if columns is not None:
                tbl = tbl.select(list(columns))
            records = tbl.to_pylist()
        elif self._comments_pf is not None:
            records = _read_parquet_slice(
                self._comments_pf, start, end, columns=columns
            ).to_pylist()
        else:
            records = []

        if self.comment_embeddings is None or end > self.manifest.comments_cursor:
            return records, None

        emb_slice = self.comment_embeddings[start:end]
        if as_tensor:
            return records, _to_torch_tensor(emb_slice, dtype=dtype)
        return records, np.array(emb_slice, copy=False)

    def get_posts_comments(
        self,
        post_indices: Sequence[int],
        *,
        columns: Optional[Sequence[str]] = None,
        sort_by_time: bool = True,
        as_tensor: bool = True,
        dtype: torch.dtype = torch.float32,
    ) -> Tuple[list[dict[str, Any]], Optional[Union[torch.Tensor, np.ndarray]]]:
        """Gather all comments belonging to a group/cluster of posts for Stage-2 clustering.

        Input:
            post_indices (Sequence[int]): Chronological indices of member posts in a cluster.
            columns (Optional[Sequence[str]]): Optional subset of comment columns to read.
            sort_by_time (bool): Re-sort gathered comments ascending by ``timestamp_ms`` (default True).
            as_tensor (bool): Return embeddings as ``torch.Tensor`` when True, else NumPy array.
            dtype (torch.dtype): Output tensor dtype when ``as_tensor=True``.

        Output:
            Tuple[list[dict[str, Any]], Optional[torch.Tensor | np.ndarray]]: Gathered comment
            records and aligned embeddings matrix (or None if embeddings do not cover all rows).

        Logic:
            1. Concatenate contiguous CSR ranges ``[start, end)`` for all ``post_indices``.
            2. In eager mode, sort ``indices`` via cached ``_comment_timestamps`` and ``.take()``
               from ``comments_table``.
            3. In lazy mode, read only row groups containing ``indices`` via ``_read_parquet_indices``
               (including ``timestamp_ms`` temporarily if ``sort_by_time=True``), sort both the
               Arrow table and ``indices`` identically, then drop temporary columns if needed.
            4. Slice ``comment_embeddings[indices]`` when ``max(indices) < manifest.comments_cursor``.
        """
        index_chunks: list[np.ndarray] = []
        for raw_idx in post_indices:
            start, end = self.comment_range(int(raw_idx))
            if end > start:
                index_chunks.append(np.arange(start, end, dtype=np.int64))

        if not index_chunks:
            if self.comment_embeddings is None or self.manifest.comments_cursor == 0:
                return [], None
            dim = int(self.comment_embeddings.shape[1])
            empty = np.empty((0, dim), dtype=self.comment_embeddings.dtype)
            return [], (_to_torch_tensor(empty, dtype=dtype) if as_tensor else empty)

        indices = np.concatenate(index_chunks)

        if self.comments_table is not None:
            if sort_by_time and self._comment_timestamps is not None and len(indices) > 1:
                cmt_ts = self._comment_timestamps[indices]
                order = np.lexsort((indices, cmt_ts))
                indices = indices[order]
            tbl = self.comments_table.take(pa.array(indices, type=pa.int64()))
            if columns is not None:
                tbl = tbl.select(list(columns))
            records = tbl.to_pylist()
        elif self._comments_pf is not None:
            need_temp_ts = bool(
                sort_by_time and columns is not None and "timestamp_ms" not in columns
            )
            read_cols = (
                list(columns) + ["timestamp_ms"]
                if need_temp_ts
                else (list(columns) if columns is not None else None)
            )
            tbl = _read_parquet_indices(self._comments_pf, indices, columns=read_cols)
            if sort_by_time and len(indices) > 1 and "timestamp_ms" in tbl.column_names:
                cmt_ts = tbl["timestamp_ms"].to_numpy(zero_copy_only=False)
                order = np.lexsort((indices, cmt_ts))
                indices = indices[order]
                tbl = tbl.take(pa.array(order, type=pa.int64()))
            if need_temp_ts and columns is not None:
                tbl = tbl.select(list(columns))
            records = tbl.to_pylist()
        else:
            records = []

        if (
            self.comment_embeddings is None
            or int(indices.max()) >= self.manifest.comments_cursor
        ):
            return records, None

        emb = self.comment_embeddings[indices]
        if as_tensor:
            return records, _to_torch_tensor(emb, dtype=dtype)
        return records, np.array(emb, copy=False)
