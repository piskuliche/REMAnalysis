"""Machine-readable summaries of a REMD walker analysis."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

from . import analysis


def _clean(value):
    """Make a value JSON-safe: numpy -> python, NaN/inf -> None."""
    if isinstance(value, (np.floating, float)):
        value = float(value)
        return None if math.isnan(value) or math.isinf(value) else value
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, np.ndarray):
        return [_clean(v) for v in value.tolist()]
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    return value


def build_summary(
    traj: np.ndarray, accept: np.ndarray, exchange_interval: float = 1.0
) -> dict:
    """Collect the headline metrics of an analysis into a nested dict."""
    nw = analysis.n_windows(traj)
    _, _, marginal = analysis.exchange_probability_by_walker(traj, accept)
    flux = analysis.exchange_flux(traj, exchange_interval=exchange_interval)
    rf = analysis.replica_flow(traj, exchange_interval=exchange_interval)
    durations = analysis.traversal_times(traj)
    bottleneck = int(rf.boundaries[np.argmax(rf.f_drop)])

    summary = {
        "n_windows": nw,
        "n_exchanges": int(traj.shape[0] - 1),
        "exchange_interval": exchange_interval,
        "acceptance": {
            "mean": float(np.nanmean(accept)),
            "per_window_marginal": marginal,
        },
        "round_trips": rf.round_trips,
        "round_trip_rate": rf.round_trip_rate,
        "traversal_time": {
            "count": int(len(durations)),
            "mean": float(np.mean(durations)) if len(durations) else None,
            "median": float(np.median(durations)) if len(durations) else None,
        },
        "replica_flow": {
            "labeled_fraction": rf.labeled_fraction,
            "mean_up_current": rf.mean_current,
            "bottleneck_boundary": [bottleneck, bottleneck + 1],
            "f_up": rf.f_up,
            "optimal_density": rf.optimal_density,
        },
        "rate_constants": {"k_up": flux.k_up, "k_down": flux.k_down},
    }
    return _clean(summary)


def write_summary(
    traj: np.ndarray,
    accept: np.ndarray,
    outdir: Path,
    prefix: str = "walker",
    exchange_interval: float = 1.0,
) -> tuple[Path, Path]:
    """Write ``<prefix>_summary.json`` and a per-window CSV; return both paths."""
    summary = build_summary(traj, accept, exchange_interval=exchange_interval)
    nw = summary["n_windows"]

    json_path = outdir / f"{prefix}_summary.json"
    json_path.write_text(json.dumps(summary, indent=2))

    # Per-window table; boundary-indexed quantities are stored at their lower
    # window and left blank for the top window.
    rc = summary["rate_constants"]
    rf = summary["replica_flow"]
    csv_path = outdir / f"{prefix}_per_window.csv"
    with csv_path.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            ["window", "marginal_acceptance", "k_up", "k_down", "f_up", "optimal_density"]
        )
        density = rf["optimal_density"]
        for i in range(nw):
            writer.writerow([
                i + 1,
                summary["acceptance"]["per_window_marginal"][i],
                rc["k_up"][i],
                rc["k_down"][i],
                rf["f_up"][i],
                density[i] if i < len(density) else "",
            ])
    return json_path, csv_path
