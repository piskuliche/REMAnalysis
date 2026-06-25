"""Command-line entry point: animate a diffusion plot filling in over time."""

from __future__ import annotations

import argparse
from pathlib import Path

from .animation import ANIMATIONS
from .parsing import parse_log


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render a movie of a REMD diffusion plot filling in over time."
    )
    parser.add_argument(
        "log", type=Path, help="path to a remlog (.log or .log.tar.zst)"
    )
    parser.add_argument(
        "-o", "--out", type=Path, default=Path("walker_movie.mp4"),
        help="output movie path; suffix selects format (.mp4/.gif)",
    )
    parser.add_argument(
        "--plot", choices=sorted(ANIMATIONS), default="heatmap",
        help="which plot to animate (default: heatmap)",
    )
    parser.add_argument(
        "-l", "--label", default="", help="title label, e.g. the system name"
    )
    parser.add_argument(
        "--frames", type=int, default=200,
        help="max number of frames; the trajectory is subsampled to fit",
    )
    parser.add_argument("--fps", type=int, default=20, help="frames per second")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)

    traj = parse_log(args.log)
    print(f"parsed {traj.shape[0] - 1} exchanges over {traj.shape[1]} windows")

    path = ANIMATIONS[args.plot](
        traj, args.out, label=args.label, frames=args.frames, fps=args.fps
    )
    print("WROTE", path)


if __name__ == "__main__":
    main()
