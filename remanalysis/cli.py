"""Command-line entry point: analyze one REMD log and render diffusion plots."""

from __future__ import annotations

import argparse
from pathlib import Path

from .parsing import parse_log_with_acceptance
from .plotting import (
    DEFAULT_PLOTS,
    plot_conditioned_comparison,
    plot_convergence,
    plot_exchange_flux,
    plot_exchange_probability_by_walker,
    plot_lag_conditioned_comparison,
    plot_replica_flow,
    plot_roundtrip_time_distribution,
    plot_walker_net_drift,
)
from .report import write_summary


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
    parser.add_argument(
        "--min-attempts", type=int, default=10,
        help="min attempts before a (walker, window) acceptance cell is shown "
        "(default: 10)",
    )
    parser.add_argument(
        "--exchange-interval", type=float, default=1.0,
        help="time between exchange attempts; rate constants are reported per "
        "this unit (default: 1.0, i.e. per attempt)",
    )
    parser.add_argument(
        "--time-unit", default="attempt",
        help="label for the exchange interval, e.g. ps (default: attempt)",
    )
    parser.add_argument(
        "--blocks", type=int, default=2,
        help="number of blocks for the convergence check (default: 2)",
    )
    parser.add_argument(
        "--min-residence", type=int, default=10,
        help="min residence before a (walker, window) net-drift cell is shown "
        "(default: 10)",
    )
    parser.add_argument(
        "--drift-gamma", type=float, default=2.5,
        help="net-drift color sensitivity; >1 widens the white center so only "
        "strong drifts show color (default: 2.5)",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.outdir.mkdir(parents=True, exist_ok=True)

    traj, accept = parse_log_with_acceptance(args.log)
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

    path = plot_exchange_probability_by_walker(
        traj, accept, args.outdir, prefix=args.prefix, label=args.label,
        min_attempts=args.min_attempts,
    )
    print("WROTE", path)

    path = plot_exchange_flux(
        traj, args.outdir, prefix=args.prefix, label=args.label,
        exchange_interval=args.exchange_interval, time_unit=args.time_unit,
    )
    print("WROTE", path)

    path = plot_replica_flow(
        traj, args.outdir, prefix=args.prefix, label=args.label,
        exchange_interval=args.exchange_interval, time_unit=args.time_unit,
    )
    print("WROTE", path)

    path = plot_convergence(
        traj, args.outdir, prefix=args.prefix, label=args.label,
        n_blocks=args.blocks, exchange_interval=args.exchange_interval,
        time_unit=args.time_unit,
    )
    print("WROTE", path)

    path = plot_roundtrip_time_distribution(
        traj, args.outdir, prefix=args.prefix, label=args.label,
        exchange_interval=args.exchange_interval, time_unit=args.time_unit,
    )
    print("WROTE", path)

    path = plot_walker_net_drift(
        traj, args.outdir, prefix=args.prefix, label=args.label,
        min_residence=args.min_residence, gamma=args.drift_gamma,
        exchange_interval=args.exchange_interval, time_unit=args.time_unit,
    )
    print("WROTE", path)

    json_path, csv_path = write_summary(
        traj, accept, args.outdir, prefix=args.prefix,
        exchange_interval=args.exchange_interval,
    )
    print("WROTE", json_path)
    print("WROTE", csv_path)


if __name__ == "__main__":
    main()
