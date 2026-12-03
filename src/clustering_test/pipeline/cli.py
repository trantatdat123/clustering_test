"""Command-line entry point for preparing and embedding the post-comment dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

from .dataset import PostCommentDataset
from .embedder import MockHashEmbedder, ViettelAIEmbedder, run_one_time_embedding
from .prepare import prepare_sorted_dataset


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ct-data",
        description="Global chronological preparation and one-time embedding for post/comment CSV datasets.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_prep = sub.add_parser(
        "prepare",
        help="Parse all raw CSVs, sort globally by time (oldest -> newest), and save Parquet + CSR offsets.",
    )
    p_prep.add_argument(
        "-i",
        "--input",
        type=Path,
        required=True,
        help="Path to raw CSV file or folder containing article_*.csv files.",
    )
    p_prep.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("data/post_comments_embedded"),
        help="Output dataset directory under data/ (default: data/post_comments_embedded).",
    )
    p_prep.add_argument("--overwrite", action="store_true", help="Re-prepare even if output exists.")
    p_prep.add_argument("--no-dedup", action="store_true", help="Disable post ID deduplication.")
    p_prep.add_argument("--no-progress", action="store_true", help="Disable progress bar.")

    p_emb = sub.add_parser(
        "embed",
        help="Run one-time content embedding and persist post_embeddings.npy & comment_embeddings.npy.",
    )
    p_emb.add_argument(
        "-d",
        "--dataset-dir",
        type=Path,
        default=Path("data/post_comments_embedded"),
        help="Prepared dataset directory (default: data/post_comments_embedded).",
    )
    p_emb.add_argument(
        "--base-url",
        type=str,
        default="https://viettelai.vn/model-as-a-service/v1",
        help="Base URL of the Viettel AI embedding service.",
    )
    p_emb.add_argument("--api-key", type=str, default="", help="API key for the embedding service.")
    p_emb.add_argument("--model", type=str, default="vai/VT-Embed-1B-v2", help="Embedding model name.")
    p_emb.add_argument(
        "--encoding-format",
        choices=["base64", "float"],
        default="base64",
        help="Response encoding format (default: base64).",
    )
    p_emb.add_argument(
        "--mock-dim",
        type=int,
        default=None,
        help="Use deterministic MockHashEmbedder of this dimension (for local dry-run testing).",
    )
    p_emb.add_argument(
        "--target",
        choices=["all", "posts", "comments"],
        default="all",
        help="Which section to embed: all, posts, or comments (default: all).",
    )
    p_emb.add_argument("--batch-size", type=int, default=128, help="Max items per request batch.")
    p_emb.add_argument(
        "--max-tokens",
        type=int,
        default=1024,
        help="Split texts exceeding this token limit into overlapping chunks & weighted-pool (0 to disable).",
    )
    p_emb.add_argument(
        "--chunk-overlap",
        type=int,
        default=64,
        help="Overlap tokens between adjacent chunks of a long text (default: 64).",
    )
    p_emb.add_argument(
        "--max-batch-tokens",
        type=int,
        default=16384,
        help="Auto-resize sub-batches to stay under this total token budget (0 to disable, default: 16384).",
    )
    p_emb.add_argument(
        "--dtype",
        choices=["float32", "float16"],
        default="float32",
        help="Storage dtype for saved .npy embeddings (default: float32).",
    )
    p_emb.add_argument("--normalize", action="store_true", help="L2-normalize output embeddings.")
    p_emb.add_argument(
        "--no-dedup",
        action="store_true",
        help="Disable deduplication cache for identical texts.",
    )
    p_emb.add_argument(
        "--checkpoint-every",
        type=int,
        default=20,
        help="Flush memmap & save manifest every N batches (default: 20).",
    )
    p_emb.add_argument(
        "--force-recompute",
        action="store_true",
        help="Force re-embedding even if manifest.completed is True.",
    )
    p_emb.add_argument("--no-progress", action="store_true", help="Disable progress bar.")

    p_info = sub.add_parser("inspect", help="Print summary and verify chronological ordering of a dataset.")
    p_info.add_argument(
        "-d",
        "--dataset-dir",
        type=Path,
        default=Path("data/post_comments_embedded"),
        help="Dataset directory to inspect.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)

    if args.command == "prepare":
        manifest = prepare_sorted_dataset(
            args.input,
            args.output,
            overwrite=args.overwrite,
            dedup_posts=not args.no_dedup,
            show_progress=not args.no_progress,
        )
        print(
            f"[Prepared] {args.output} | posts={manifest.num_posts:,}, "
            f"comments={manifest.num_comments:,}, "
            f"ts_range=[{manifest.min_timestamp_ms} .. {manifest.max_timestamp_ms}]"
        )
        return

    if args.command == "embed":
        embedder = None
        try:
            if args.mock_dim is not None:
                embedder = MockHashEmbedder(embedding_dim=args.mock_dim)
            else:
                embedder = ViettelAIEmbedder(
                    api_key=args.api_key,
                    base_url=args.base_url,
                    model=args.model,
                    encoding_format=args.encoding_format,
                )

            manifest = run_one_time_embedding(
                args.dataset_dir,
                embedder,
                target=args.target,
                batch_size=args.batch_size,
                max_tokens=args.max_tokens or None,
                chunk_overlap_tokens=args.chunk_overlap,
                max_batch_tokens=args.max_batch_tokens or None,
                dtype=args.dtype,
                normalize=args.normalize,
                deduplicate=not args.no_dedup,
                checkpoint_every_batches=args.checkpoint_every,
                force_recompute=args.force_recompute,
                show_progress=not args.no_progress,
            )
        finally:
            if isinstance(embedder, ViettelAIEmbedder):
                embedder.close()
        print(
            f"[Embedded] {args.dataset_dir} | completed={manifest.completed}, "
            f"dim={manifest.embedding_dim}, dtype={manifest.dtype}, "
            f"posts={manifest.posts_cursor:,}/{manifest.num_posts:,}, "
            f"comments={manifest.comments_cursor:,}/{manifest.num_comments:,}"
        )
        return

    if args.command == "inspect":
        with PostCommentDataset.load(args.dataset_dir, mmap=True, load_text=False) as ds:
            import numpy as np

            ts = ds.post_timestamps
            is_sorted = bool(np.all(np.diff(ts) >= 0)) if len(ts) > 1 else True
            print(
                f"[Dataset] {args.dataset_dir}\n"
                f"  posts       : {ds.num_posts:,} (chronological_ok={is_sorted})\n"
                f"  comments    : {ds.num_comments:,}\n"
                f"  embeddings  : completed={ds.manifest.completed}, dim={ds.embedding_dim}, "
                f"dtype={ds.manifest.dtype}\n"
                f"  first_post  : {ds.get_post_record(0)['published_time']} (ts={ts[0]})\n"
                f"  last_post   : {ds.get_post_record(ds.num_posts - 1)['published_time']} (ts={ts[-1]})"
            )


if __name__ == "__main__":
    main()
