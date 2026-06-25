"""Command-line entry point: analyze one REMD log and render diffusion plots."""

from __future__ import annotations

import argparse
from pathlib import Path

from .parsing import parse_log
from .plotting import (
    DEFAULT_PLOTS,
    plot_conditioned_comparison,
    plot_lag_conditioned_comparison,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Analyze walker diffusion in a single REMD exchange log."
    )
    parser.add_argument(
        "log", type=Path, help="path to a remlog (.log or .log.tar.zst)"
    )
    parser.add_argument(
        "-o", "--outdir", type=Path, default=Path.cwd(),
        help="directory for output PNGs (default: current directory)",
    )
    parser.add_argument(
        "-p", "--prefix", default="walker",
        help="filename prefix for outputs (default: walker)",
    )
    parser.add_argument(
        "-l", "--label", default="",
        help="title label, e.g. the system or leg name",
    )
    parser.add_argument(
        "--start-window", type=int, default=1,
        help="start window for conditioned-occupancy plots (default: 1)",
    )
    parser.add_argument(
        "--target-window", type=int, default=6,
        help="target window for conditioned-occupancy plots (default: 6)",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.outdir.mkdir(parents=True, exist_ok=True)

    traj = parse_log(args.log)
    print(f"parsed {traj.shape[0] - 1} exchanges over {traj.shape[1]} windows")

    conditioned = {plot_conditioned_comparison, plot_lag_conditioned_comparison}
    for plot in DEFAULT_PLOTS:
        kwargs = dict(prefix=args.prefix, label=args.label)
        if plot in conditioned:
            kwargs.update(
                start_window=args.start_window, target_window=args.target_window
            )
        path = plot(traj, args.outdir, **kwargs)
        print("WROTE", path)


if __name__ == "__main__":
    main()
