"""Command-line entry point ``ct-cluster`` for ablation runs, single runs, and Web UI cluster viewer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

from .runner import ALL_ALGORITHMS, run_ablation_suite, run_single_experiment


def build_cluster_parser() -> argparse.ArgumentParser:
    """Build the argument parser for the ``ct-cluster`` CLI.

    Input:
        None.

    Output:
        argparse.ArgumentParser: Configured parser with ``ablation``, ``run``, and ``viewer`` subcommands.

    Logic:
        Define subparsers for dual-axis ablation (hyperparameters + time-window chunk sizes),
        single-config clustering runs, and launching the lightweight Web UI cluster inspector.
    """
    parser = argparse.ArgumentParser(
        prog="ct-cluster",
        description="Low-RAM CLI clustering ablation runner and Web UI cluster post viewer (no notebooks).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # --- Subcommand 1: ablation ---
    p_abl = sub.add_parser(
        "ablation",
        help="Run hyperparameter and/or time-window chunk-size ablation and save every label .npy file.",
    )
    p_abl.add_argument(
        "-d",
        "--dataset-dir",
        type=Path,
        default=Path("data/post_comments_embedded"),
        help="Prepared embedded dataset directory (default: data/post_comments_embedded).",
    )
    p_abl.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=Path("data/post_comments_embedded/cluster_runs"),
        help="Directory for saved .npy labels, .meta.json files, and ablation_summary.csv.",
    )
    p_abl.add_argument(
        "--algos",
        nargs="+",
        default=["all"],
        help="Algorithms to evaluate: 'all' or subset of ogmc dbstream igmm sdedpmm gaussian_lda.",
    )
    p_abl.add_argument(
        "--mode",
        choices=["both", "hyperparams", "windows"],
        default="both",
        help="Ablation axis: 'hyperparams', 'windows', or 'both' (default: both).",
    )
    p_abl.add_argument(
        "--windows",
        nargs="+",
        type=float,
        default=[15.0, 30.0, 60.0, 120.0],
        help="Time-chunk widths in minutes for window ablation (default: 15 30 60 120).",
    )
    p_abl.add_argument(
        "--default-window",
        type=float,
        default=30.0,
        help="Fixed time-window width in minutes during hyperparameter ablation (default: 30.0).",
    )
    p_abl.add_argument(
        "--n-posts",
        type=int,
        default=0,
        help="Number of leading posts to cluster (0 = all 304,539 embedded posts).",
    )
    p_abl.add_argument(
        "--min-words",
        type=int,
        default=4,
        help="Minimum meaningful words to avoid boilerplate (-2) filtering (default: 4).",
    )
    p_abl.add_argument(
        "--no-dedup",
        action="store_true",
        help="Disable event-hotness boilerplate & repost deduplication.",
    )
    p_abl.add_argument(
        "--batch-size",
        type=int,
        default=512,
        help="Disk-read batch size in rows (default: 512).",
    )
    p_abl.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-run configs even if their .npy and .meta.json already exist.",
    )
    p_abl.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    p_abl.add_argument(
        "--progress",
        action="store_true",
        help="Display per-window tqdm progress bars.",
    )

    # --- Subcommand 2: run ---
    p_run = sub.add_parser(
        "run",
        help="Run a single clustering configuration and persist its .npy label file + metadata.",
    )
    p_run.add_argument(
        "-d",
        "--dataset-dir",
        type=Path,
        default=Path("data/post_comments_embedded"),
        help="Prepared embedded dataset directory.",
    )
    p_run.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=Path("data/post_comments_embedded/cluster_runs"),
        help="Output directory for saved .npy and .meta.json.",
    )
    p_run.add_argument(
        "--algo",
        choices=list(ALL_ALGORITHMS),
        required=True,
        help="Algorithm to run.",
    )
    p_run.add_argument(
        "--window-minutes",
        type=float,
        default=30.0,
        help="Time-chunk window width in minutes (default: 30.0).",
    )
    p_run.add_argument(
        "--params",
        type=str,
        default="{}",
        help="JSON dictionary of hyperparameter overrides.",
    )
    p_run.add_argument(
        "--set",
        dest="param_pairs",
        action="append",
        default=[],
        help="Repeatable key=value hyperparameter override (PowerShell-friendly), e.g. --set r=0.82 --set alpha=0.30.",
    )
    p_run.add_argument(
        "--n-posts",
        type=int,
        default=0,
        help="Leading posts to cluster (0 = all embedded posts).",
    )
    p_run.add_argument("--tag", type=str, default=None, help="Custom output filename stem.")
    p_run.add_argument("--min-words", type=int, default=4, help="Boilerplate word threshold (default: 4).")
    p_run.add_argument("--no-dedup", action="store_true", help="Disable event-hotness dedup.")
    p_run.add_argument("--batch-size", type=int, default=512, help="Batch size (default: 512).")
    p_run.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    p_run.add_argument("--no-progress", action="store_true", help="Disable tqdm progress bar.")

    # --- Subcommand 3: viewer ---
    p_view = sub.add_parser(
        "viewer",
        help="Launch the lightweight Web UI to load any saved .npy label file and inspect cluster posts.",
    )
    p_view.add_argument(
        "-d",
        "--dataset-dir",
        type=Path,
        default=Path("data/post_comments_embedded"),
        help="Prepared embedded dataset directory.",
    )
    p_view.add_argument(
        "-r",
        "--runs-dir",
        type=Path,
        default=Path("data/post_comments_embedded/cluster_runs"),
        help="Directory containing saved .npy label files.",
    )
    p_view.add_argument(
        "--file",
        type=Path,
        default=None,
        help="Optional specific .npy label file to preload on startup.",
    )
    p_view.add_argument("--host", type=str, default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    p_view.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765).")
    p_view.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not automatically open the system web browser.",
    )

    return parser


def main(argv: Optional[list[str]] = None) -> None:
    """Execute the ``ct-cluster`` CLI command.

    Input:
        argv (Optional[list[str]]): Optional CLI argument list (None reads ``sys.argv[1:]``).

    Output:
        None.

    Logic:
        Parse arguments via :func:`build_cluster_parser` and dispatch to ``run_ablation_suite``,
        ``run_single_experiment``, or ``run_viewer_server``.
    """
    args = build_cluster_parser().parse_args(argv)

    if args.command == "ablation":
        algos = list(ALL_ALGORITHMS) if ("all" in [a.lower() for a in args.algos]) else args.algos
        run_ablation_suite(
            args.dataset_dir,
            args.output_dir,
            algorithms=algos,
            mode=args.mode,
            window_grid_minutes=args.windows,
            default_window_minutes=args.default_window,
            n_posts=args.n_posts if args.n_posts > 0 else None,
            use_dedup=not args.no_dedup,
            min_meaningful_words=args.min_words,
            batch_size=args.batch_size,
            overwrite=args.overwrite,
            seed=args.seed,
            show_progress=args.progress,
        )
        return

    if args.command == "run":
        params = json.loads(args.params)
        if not isinstance(params, dict):
            raise ValueError("--params must parse to a JSON object/dictionary.")
        for pair in args.param_pairs:
            if "=" not in pair:
                raise ValueError(f"--set expects key=value, got {pair!r}")
            k, raw_v = pair.split("=", 1)
            k = k.strip()
            raw_v = raw_v.strip()
            try:
                v = json.loads(raw_v)
            except json.JSONDecodeError:
                v = raw_v
            params[k] = v
        run_single_experiment(
            args.dataset_dir,
            args.output_dir,
            algorithm=args.algo,
            hyperparams=params,
            window_minutes=args.window_minutes,
            n_posts=args.n_posts if args.n_posts > 0 else None,
            tag=args.tag,
            use_dedup=not args.no_dedup,
            min_meaningful_words=args.min_words,
            batch_size=args.batch_size,
            seed=args.seed,
            show_progress=not args.no_progress,
        )
        return

    if args.command == "viewer":
        from ..viewer.server import run_viewer_server

        run_viewer_server(
            args.dataset_dir,
            args.runs_dir,
            host=args.host,
            port=args.port,
            preload_file=args.file,
            open_browser=not args.no_browser,
        )
        return


if __name__ == "__main__":
    main()
