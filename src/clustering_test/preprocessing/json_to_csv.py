import argparse
import csv
import json
import sqlite3
import tempfile
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any, Literal

DedupBackend = Literal["memory", "sqlite"]
DEFAULT_COLUMNS: tuple[str, ...] = ("id", "content")


def parse_raw_json_objects(raw_text: str) -> list[dict[str, Any]]:
    raw_text = raw_text.strip()
    if not raw_text:
        return []

    try:
        parsed = json.loads(raw_text)
        if isinstance(parsed, list):
            return [item for item in parsed if isinstance(item, dict)]
        if isinstance(parsed, dict):
            return [parsed]
    except json.JSONDecodeError:
        pass

    decoder = json.JSONDecoder()
    records: list[dict[str, Any]] = []
    idx = 0
    length = len(raw_text)

    while idx < length:
        while idx < length and raw_text[idx] in " \t\r\n,[]":
            idx += 1
        if idx >= length:
            break
        try:
            obj, next_idx = decoder.raw_decode(raw_text, idx)
            if isinstance(obj, dict):
                records.append(obj)
            idx = next_idx
        except json.JSONDecodeError:
            next_brace = raw_text.find("{", idx + 1)
            if next_brace == -1:
                break
            idx = next_brace

    return records


def iter_json_objects_from_file(
    input_path: Path,
    chunk_size: int = 1024 * 1024,
) -> Iterator[dict[str, Any]]:
    """Stream JSON objects from a file in fixed-size chunks with O(1) RAM."""
    decoder = json.JSONDecoder()
    buffer = ""
    pos = 0
    eof = False

    with input_path.open("r", encoding="utf-8") as f:
        while True:
            while True:
                buf_len = len(buffer)
                while pos < buf_len and buffer[pos] in " \t\r\n,[]":
                    pos += 1
                if pos < buf_len:
                    break
                if eof:
                    return
                chunk = f.read(chunk_size)
                if not chunk:
                    eof = True
                    return
                buffer = chunk
                pos = 0

            try:
                obj, next_pos = decoder.raw_decode(buffer, pos)
                pos = next_pos
                if isinstance(obj, dict):
                    yield obj
                if pos >= chunk_size:
                    buffer = buffer[pos:]
                    pos = 0
            except json.JSONDecodeError:
                if not eof:
                    if pos > 0:
                        buffer = buffer[pos:]
                        pos = 0
                    chunk = f.read(chunk_size)
                    if not chunk:
                        eof = True
                    else:
                        buffer += chunk
                else:
                    next_brace = buffer.find("{", pos + 1)
                    if next_brace == -1:
                        return
                    pos = next_brace


def flatten_record(record: dict[str, Any], parent_key: str = "", sep: str = ".") -> dict[str, Any]:
    flattened: dict[str, Any] = {}
    for key, value in record.items():
        full_key = f"{parent_key}{sep}{key}" if parent_key else key
        if isinstance(value, dict):
            if value:
                flattened.update(flatten_record(value, full_key, sep=sep))
            else:
                flattened[full_key] = ""
        elif isinstance(value, list):
            if all(not isinstance(item, (dict, list)) for item in value):
                flattened[full_key] = ";".join(str(item) for item in value)
            else:
                flattened[full_key] = json.dumps(value, ensure_ascii=False)
        elif value is None:
            flattened[full_key] = ""
        else:
            flattened[full_key] = value
    return flattened


class SeenIDStore:
    """Track seen record IDs in memory or in a temporary SQLite DB for low RAM."""

    def __init__(self, backend: DedupBackend = "memory") -> None:
        self.backend = backend
        self._mem_seen: set[str] | None = set() if backend == "memory" else None
        self._tmp_dir: tempfile.TemporaryDirectory[str] | None = None
        self._conn: sqlite3.Connection | None = None
        self._pending = 0

        if backend == "sqlite":
            self._tmp_dir = tempfile.TemporaryDirectory(prefix="preprocess_dedup_")
            db_path = Path(self._tmp_dir.name) / "seen_ids.sqlite"
            self._conn = sqlite3.connect(str(db_path))
            self._conn.execute("PRAGMA journal_mode=OFF")
            self._conn.execute("PRAGMA synchronous=OFF")
            self._conn.execute("PRAGMA temp_store=FILE")
            self._conn.execute("PRAGMA cache_size=-16000")
            self._conn.execute("CREATE TABLE seen (id TEXT PRIMARY KEY)")
            self._conn.commit()

    def add_if_new(self, record_id: Any) -> bool:
        if record_id is None or record_id == "":
            return True
        id_str = str(record_id)

        if self._mem_seen is not None:
            if id_str in self._mem_seen:
                return False
            self._mem_seen.add(id_str)
            return True

        assert self._conn is not None
        cur = self._conn.execute("INSERT OR IGNORE INTO seen (id) VALUES (?)", (id_str,))
        self._pending += 1
        if self._pending >= 10_000:
            self._conn.commit()
            self._pending = 0
        return cur.rowcount == 1

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None
        if self._tmp_dir is not None:
            self._tmp_dir.cleanup()
            self._tmp_dir = None
        if self._mem_seen is not None:
            self._mem_seen.clear()

    def __enter__(self) -> "SeenIDStore":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


class _NullSeenStore:
    def add_if_new(self, record_id: Any) -> bool:
        return True

    def __enter__(self) -> "_NullSeenStore":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        return None


def deduplicate_records(records: list[dict[str, Any]], key_field: str = "id") -> list[dict[str, Any]]:
    seen: set[str] = set()
    unique_records: list[dict[str, Any]] = []
    for record in records:
        record_id = record.get(key_field)
        if record_id is None or record_id == "":
            unique_records.append(record)
            continue
        id_str = str(record_id)
        if id_str not in seen:
            seen.add(id_str)
            unique_records.append(record)
    return unique_records


def collect_fieldnames(records: Iterable[dict[str, Any]]) -> list[str]:
    fieldnames: list[str] = []
    seen: set[str] = set()
    for record in records:
        for key in record.keys():
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    return fieldnames


def _format_cell_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False) if value else ""
    if isinstance(value, list):
        if all(not isinstance(item, (dict, list)) for item in value):
            return ";".join(str(item) for item in value)
        return json.dumps(value, ensure_ascii=False)
    return value


def _extract_row(record: dict[str, Any], fieldnames: list[str]) -> dict[str, Any]:
    """Extract only requested columns without flattening ~100 unused fields."""
    row: dict[str, Any] = {}
    for col in fieldnames:
        if col in record:
            row[col] = _format_cell_value(record[col])
        elif "." in col:
            cur: Any = record
            for part in col.split("."):
                if isinstance(cur, dict) and part in cur:
                    cur = cur[part]
                else:
                    cur = ""
                    break
            row[col] = _format_cell_value(cur)
        else:
            row[col] = ""
    return row


def write_records_to_csv(
    records: Iterable[dict[str, Any]],
    output_path: Path,
    keep_columns: Iterable[str] = DEFAULT_COLUMNS,
) -> tuple[int, int]:
    fieldnames = list(keep_columns)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    row_count = 0
    with output_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore", restval="")
        writer.writeheader()
        for rec in records:
            writer.writerow(_extract_row(rec, fieldnames))
            row_count += 1
    return row_count, len(fieldnames)


def stream_json_files_to_csv(
    json_files: list[Path],
    output_path: Path,
    base_folder: Path | None = None,
    deduplicate: bool = True,
    id_field: str = "id",
    include_source_file: bool = False,
    keep_columns: Iterable[str] = DEFAULT_COLUMNS,
    dedup_backend: DedupBackend = "memory",
    chunk_size: int = 1024 * 1024,
    on_file_done: Callable[[Path], None] | None = None,
) -> tuple[int, int]:
    """Single-pass streaming JSON-to-CSV saving only selected columns (default: id, content)."""
    if not json_files:
        return 0, 0

    fieldnames = list(keep_columns)
    if include_source_file and "source_file" not in fieldnames:
        fieldnames.append("source_file")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    row_count = 0

    with (
        SeenIDStore(backend=dedup_backend) if deduplicate else _NullSeenStore() as seen_store,
        output_path.open("w", encoding="utf-8-sig", newline="") as f,
    ):
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore", restval="")
        writer.writeheader()

        for json_file in json_files:
            rel_name = (
                str(json_file.relative_to(base_folder))
                if base_folder is not None
                else json_file.name
            )
            for rec in iter_json_objects_from_file(json_file, chunk_size=chunk_size):
                if deduplicate and not seen_store.add_if_new(rec.get(id_field)):
                    continue
                row = _extract_row(rec, fieldnames)
                if include_source_file:
                    row["source_file"] = rel_name
                writer.writerow(row)
                row_count += 1
            if on_file_done is not None:
                on_file_done(json_file)

    return row_count, len(fieldnames)


def iter_json_files(
    folder_path: Path,
    recursive: bool = False,
    extensions: tuple[str, ...] = (".json", ".jsonl"),
) -> list[Path]:
    pattern = "**/*" if recursive else "*"
    ext_set = {ext.lower() for ext in extensions}
    return sorted(
        path
        for path in folder_path.glob(pattern)
        if path.is_file() and path.suffix.lower() in ext_set
    )


def convert_json_to_csv(
    input_path: Path,
    output_path: Path,
    deduplicate: bool = True,
    id_field: str = "id",
    keep_columns: Iterable[str] = DEFAULT_COLUMNS,
    chunk_size: int = 1024 * 1024,
) -> tuple[int, int]:
    return stream_json_files_to_csv(
        json_files=[input_path],
        output_path=output_path,
        base_folder=input_path.parent,
        deduplicate=deduplicate,
        id_field=id_field,
        include_source_file=False,
        keep_columns=keep_columns,
        dedup_backend="memory",
        chunk_size=chunk_size,
    )


def convert_folder_to_csv(
    folder_path: Path,
    output_path: Path,
    recursive: bool = False,
    per_file: bool = False,
    deduplicate: bool = True,
    id_field: str = "id",
    include_source_file: bool = False,
    keep_columns: Iterable[str] = DEFAULT_COLUMNS,
    skip_existing: bool = False,
    max_files: int | None = None,
    dedup_backend: DedupBackend | Literal["auto"] = "auto",
    chunk_size: int = 1024 * 1024,
    on_file_done: Callable[[Path], None] | None = None,
) -> list[tuple[Path, int, int]]:
    json_files = iter_json_files(folder_path, recursive=recursive)
    if max_files is not None:
        json_files = json_files[:max_files]
    if not json_files:
        return []

    results: list[tuple[Path, int, int]] = []

    if per_file:
        resolved_backend: DedupBackend = "memory" if dedup_backend == "auto" else dedup_backend
        for json_file in json_files:
            rel_path = json_file.relative_to(folder_path).with_suffix(".csv")
            target_csv = output_path / rel_path
            if skip_existing and target_csv.exists():
                if on_file_done is not None:
                    on_file_done(json_file)
                results.append((target_csv, -1, -1))
                continue
            row_count, col_count = stream_json_files_to_csv(
                json_files=[json_file],
                output_path=target_csv,
                base_folder=folder_path,
                deduplicate=deduplicate,
                id_field=id_field,
                include_source_file=include_source_file,
                keep_columns=keep_columns,
                dedup_backend=resolved_backend,
                chunk_size=chunk_size,
                on_file_done=on_file_done,
            )
            results.append((target_csv, row_count, col_count))
        return results

    resolved_backend = (
        ("sqlite" if len(json_files) > 10 else "memory")
        if dedup_backend == "auto"
        else dedup_backend
    )
    row_count, col_count = stream_json_files_to_csv(
        json_files=json_files,
        output_path=output_path,
        base_folder=folder_path,
        deduplicate=deduplicate,
        id_field=id_field,
        include_source_file=include_source_file,
        keep_columns=keep_columns,
        dedup_backend=resolved_backend,
        chunk_size=chunk_size,
        on_file_done=on_file_done,
    )
    results.append((output_path, row_count, col_count))
    return results


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Low-RAM streaming JSON-to-CSV preprocessor."
    )
    parser.add_argument("-i", "--input", type=Path, required=True, help="Input JSON file or folder.")
    parser.add_argument("-o", "--output", type=Path, required=True, help="Output CSV file or folder.")
    parser.add_argument("--per-file", action="store_true", help="Convert each JSON file to its own CSV.")
    parser.add_argument("--recursive", action="store_true", help="Scan folder recursively.")
    parser.add_argument("--no-deduplicate", action="store_true", help="Disable ID deduplication.")
    parser.add_argument("--id-field", type=str, default="id", help="ID field for deduplication.")
    parser.add_argument("--include-source-file", action="store_true", help="Add source_file column.")
    parser.add_argument(
        "--keep-columns",
        type=str,
        default="id,content",
        help="Comma-separated columns to keep (default: id,content).",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip already converted CSVs in --per-file mode.",
    )
    parser.add_argument("--max-files", type=int, default=None, help="Limit number of JSON files to process.")
    parser.add_argument(
        "--dedup-backend",
        type=str,
        choices=["auto", "memory", "sqlite"],
        default="auto",
        help="Deduplication store backend (default: auto; uses SQLite for large merges).",
    )
    parser.add_argument(
        "--chunk-size-mb",
        type=int,
        default=1,
        help="File read chunk size in MB (default: 1).",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    keep_cols = [c.strip() for c in args.keep_columns.split(",") if c.strip()] or list(DEFAULT_COLUMNS)
    chunk_size = max(1, args.chunk_size_mb) * 1024 * 1024

    if args.input.is_file():
        rows, cols = convert_json_to_csv(
            input_path=args.input,
            output_path=args.output,
            deduplicate=not args.no_deduplicate,
            id_field=args.id_field,
            keep_columns=keep_cols,
            chunk_size=chunk_size,
        )
        print(f"[Done] {args.input} -> {args.output} | rows={rows:,}, cols={cols}")
        return

    results = convert_folder_to_csv(
        folder_path=args.input,
        output_path=args.output,
        recursive=args.recursive,
        per_file=args.per_file,
        deduplicate=not args.no_deduplicate,
        id_field=args.id_field,
        include_source_file=args.include_source_file,
        keep_columns=keep_cols,
        skip_existing=args.skip_existing,
        max_files=args.max_files,
        dedup_backend=args.dedup_backend,
        chunk_size=chunk_size,
    )
    total_rows = sum(r for _, r, _ in results if r >= 0)
    skipped = sum(1 for _, r, _ in results if r < 0)
    print(f"[Done] outputs={len(results)}, skipped={skipped}, total_rows={total_rows:,}")


if __name__ == "__main__":
    main()
