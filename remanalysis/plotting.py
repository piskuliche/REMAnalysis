"""Plots describing walker diffusion in a single REMD run.

Each function takes one trajectory and writes a single PNG, returning its path.
Figures use Matplotlib's non-interactive ``Agg`` backend so they render without
a display.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import colors as mcolors  # noqa: E402

from . import analysis  # noqa: E402


def _title(label: str, text: str) -> str:
    return f"{label}: {text}" if label else text


def _symmetric_gamma_norm(vabs: float, gamma: float) -> mcolors.Normalize:
    """Diverging norm on ``[-vabs, vabs]`` that widens the white center.

    ``gamma == 1`` is the usual linear symmetric scale; ``gamma > 1`` compresses
    small magnitudes toward the center (a bigger neutral band), leaving the
    extremes saturated.
    """
    if gamma == 1.0:
        return mcolors.Normalize(vmin=-vabs, vmax=vabs)

    def forward(x):
        t = np.clip(np.asarray(x, dtype=float) / vabs, -1.0, 1.0)
        return 0.5 + 0.5 * np.sign(t) * np.abs(t) ** gamma

    def inverse(y):
        s = np.asarray(y, dtype=float) - 0.5
        return vabs * np.sign(s) * np.abs(2.0 * s) ** (1.0 / gamma)

    return mcolors.FuncNorm((forward, inverse), vmin=-vabs, vmax=vabs)


def plot_msd_curves(
    traj: np.ndarray, outdir: Path, prefix: str = "walker", label: str = ""
) -> Path:
    nw = analysis.n_windows(traj)
    n_steps = traj.shape[0] - 1
    times = np.arange(n_steps + 1)
    msd = analysis.msd(traj)
    windows = analysis.sample_windows(traj)

    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    cmap = plt.get_cmap("viridis", len(windows))
    for idx, window in enumerate(windows):
        ax.plot(times, msd[window - 1], color=cmap(idx), label=f"w{window}")
    ax.plot(times, msd.mean(axis=0), color="black", lw=2, label="mean")
    ax.set_title(_title(label, "Walker MSD"))
    ax.set_xlabel("Exchange Attempt")
    ax.set_ylabel("MSD (window$^2$)")
    ax.legend(frameon=False, ncol=2)
    ax.grid(alpha=0.2)

    path = outdir / f"{prefix}_msd_curves.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def plot_heatmap(
    traj: np.ndarray, outdir: Path, prefix: str = "walker", label: str = ""
) -> Path:
    fig, ax = plt.subplots(figsize=(8, 6), constrained_layout=True)
    im = ax.imshow(
        traj.T, aspect="auto", origin="lower", interpolation="nearest", cmap="magma"
    )
    ax.set_title(_title(label, "Walker Position"))
    ax.set_xlabel("Exchange Attempt")
    ax.set_ylabel("Starting Window")
    ax.set_yticks(np.arange(0, traj.shape[1], 2))
    ax.set_yticklabels(np.arange(1, traj.shape[1] + 1, 2))
    ax.set_xticks(np.linspace(0, traj.shape[0] - 1, 6, dtype=int))
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Current Window")

    path = outdir / f"{prefix}_position_heatmap.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def plot_traces(
    traj: np.ndarray, outdir: Path, prefix: str = "walker", label: str = ""
) -> Path:
    windows = analysis.sample_windows(traj, n=3)
    colors = ["tab:blue", "tab:orange", "tab:green"]
    times = np.arange(traj.shape[0])

    fig, axes = plt.subplots(
        1, len(windows), figsize=(5 * len(windows), 4),
        sharex=True, sharey=True, constrained_layout=True,
    )
    axes = np.atleast_1d(axes)
    for ax, window, color in zip(axes, windows, colors):
        ax.plot(times, traj[:, window - 1], color=color, lw=1.0)
        ax.set_title(_title(label, f"walker from w{window}"))
        ax.set_xlabel("Exchange Attempt")
        ax.set_ylabel("Current Window")
        ax.set_ylim(1, traj.shape[1])
        ax.grid(alpha=0.2)

    path = outdir / f"{prefix}_trace_examples.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def plot_roundtrips(
    traj: np.ndarray, outdir: Path, prefix: str = "walker", label: str = ""
) -> Path:
    nw = analysis.n_windows(traj)
    rt = analysis.roundtrips_by_window(traj)

    fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
    ax.bar(np.arange(1, nw + 1), rt, color="tab:blue", alpha=0.8)
    ax.set_title(_title(label, "End-to-End Round Trips per Starting Window"))
    ax.set_xlabel("Starting Window")
    ax.set_ylabel("Round Trips")
    ax.grid(axis="y", alpha=0.2)

    path = outdir / f"{prefix}_roundtrips_by_window.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def plot_occupancy_profiles(
    traj: np.ndarray, outdir: Path, prefix: str = "walker", label: str = ""
) -> Path:
    nw = analysis.n_windows(traj)
    probs = analysis.occupancy_probabilities(traj)
    windows = analysis.sample_windows(traj)
    x = np.arange(1, nw + 1)

    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    cmap = plt.get_cmap("viridis", len(windows))
    for idx, window in enumerate(windows):
        ax.plot(x, probs[window - 1], lw=2, color=cmap(idx), label=f"start w{window}")
    ax.set_title(_title(label, "Walker Occupancy Profiles"))
    ax.set_xlabel("Current Window")
    ax.set_ylabel("Occupancy Probability")
    ax.set_xticks(np.arange(1, nw + 1, 2))
    ax.grid(alpha=0.2)
    ax.legend(frameon=False, fontsize=9)

    path = outdir / f"{prefix}_occupancy_profiles.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def plot_occupancy_ridgelines(
    traj: np.ndarray, outdir: Path, prefix: str = "walker", label: str = ""
) -> Path:
    nw = analysis.n_windows(traj)
    probs = analysis.occupancy_probabilities(traj)
    x = np.arange(1, nw + 1)
    scale = 18.0

    fig, ax = plt.subplots(figsize=(8, 10), constrained_layout=True)
    cmap = plt.get_cmap("plasma", probs.shape[0])
    for i in range(probs.shape[0]):
        baseline = i + 1
        y = baseline + probs[i] * scale
        ax.fill_between(x, baseline, y, color=cmap(i), alpha=0.45, linewidth=0)
        ax.plot(x, y, color=cmap(i), lw=1)
    ax.set_title(_title(label, "Occupancy Ridgelines"))
    ax.set_xlabel("Current Window")
    ax.set_ylabel("Starting Window")
    ax.set_xticks(np.arange(1, nw + 1, 2))
    ax.set_yticks(np.arange(1, nw + 1, 2))
    ax.set_ylim(0.5, probs.shape[0] + 1 + probs.max() * scale)
    ax.grid(alpha=0.15, axis="x")

    path = outdir / f"{prefix}_occupancy_ridgelines.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def plot_conditioned_comparison(
    traj: np.ndarray,
    outdir: Path,
    prefix: str = "walker",
    label: str = "",
    start_window: int = 1,
    target_window: int = 6,
) -> Path:
    nw = analysis.n_windows(traj)
    x = np.arange(1, nw + 1)
    cond, hit_time = analysis.conditioned_profile_after_hit(
        traj, start_window=start_window, target_window=target_window
    )
    native = analysis.native_profile(traj, start_window=target_window)

    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    ax.plot(x, native, lw=2.5, color="tab:blue", label=f"native start w{target_window}")
    ax.plot(
        x, cond, lw=2.5, color="tab:red",
        label=f"start w{start_window}, after first hit to w{target_window}",
    )
    ax.axvline(target_window, color="black", lw=1, alpha=0.35)
    ax.set_title(_title(label, "Conditioned Occupancy Comparison"))
    ax.set_xlabel("Current Window")
    ax.set_ylabel("Occupancy Probability")
    ax.set_xticks(np.arange(1, nw + 1, 2))
    ax.grid(alpha=0.2)
    ax.legend(frameon=False, fontsize=9)

    path = outdir / f"{prefix}_conditioned_w{start_window}_to_w{target_window}.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    hit = "never" if hit_time is None else f"exchange {hit_time}"
    print(f"first hit w{start_window}->w{target_window}: {hit}")
    return path


def plot_lag_conditioned_comparison(
    traj: np.ndarray,
    outdir: Path,
    prefix: str = "walker",
    label: str = "",
    start_window: int = 1,
    target_window: int = 6,
    lags: tuple[int, ...] = (0, 50, 100, 500, 1000),
) -> Path:
    nw = analysis.n_windows(traj)
    x = np.arange(1, nw + 1)
    native = analysis.native_profile(traj, start_window=target_window)

    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    ax.plot(x, native, lw=3, color="black", label=f"native start w{target_window}")
    cmap = plt.get_cmap("plasma", len(lags))
    for idx, lag in enumerate(lags):
        cond, _ = analysis.conditioned_profile_after_hit(
            traj, start_window=start_window, target_window=target_window, lag=lag
        )
        ax.plot(
            x, cond, lw=2, color=cmap(idx),
            label=f"w{start_window} after first hit to w{target_window} +{lag}",
        )
    ax.axvline(target_window, color="gray", lw=1, alpha=0.4)
    ax.set_title(_title(label, "Lag-Conditioned Comparison"))
    ax.set_xlabel("Current Window")
    ax.set_ylabel("Occupancy Probability")
    ax.set_xticks(np.arange(1, nw + 1, 2))
    ax.grid(alpha=0.2)
    ax.legend(frameon=False, fontsize=8)

    path = outdir / f"{prefix}_lag_conditioned_w{start_window}_to_w{target_window}.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def plot_exchange_probability_by_walker(
    traj: np.ndarray,
    accept: np.ndarray,
    outdir: Path,
    prefix: str = "walker",
    label: str = "",
    min_attempts: int = 10,
) -> Path:
    """Heatmap of P(accept | walker, window), with a marginal/spread panel.

    Cells with fewer than ``min_attempts`` attempts are greyed out as
    under-sampled. Vertical stripes mean acceptance depends only on the window
    (the stationary case); horizontal structure means walker identity matters.
    """
    prob, attempts, marginal = analysis.exchange_probability_by_walker(traj, accept)
    nw = analysis.n_windows(traj)

    display = np.where(attempts >= min_attempts, prob, np.nan)
    undersampled = int(np.sum((attempts > 0) & (attempts < min_attempts)))
    with np.errstate(invalid="ignore"):
        spread = np.nanstd(display, axis=0)

    fig, (ax, ax_m) = plt.subplots(
        2, 1, figsize=(9, 9), height_ratios=[4, 1],
        sharex=True, constrained_layout=True,
    )

    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("0.8")
    im = ax.imshow(
        display, aspect="auto", origin="lower", interpolation="nearest",
        cmap=cmap, vmin=0, vmax=1,
        extent=(0.5, nw + 0.5, 0.5, nw + 0.5),
    )
    ax.set_title(_title(label, "Exchange Acceptance by Walker and Window"))
    ax.set_ylabel("Walker (starting window)")
    ax.set_yticks(np.arange(1, nw + 1, 2))
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("P(accept | walker, window)")

    x = np.arange(1, nw + 1)
    ax_m.plot(x, marginal, color="black", lw=2, label="P(accept | window)")
    ax_m.set_ylim(0, 1)
    ax_m.set_ylabel("P(accept | window)")
    ax_m.set_xlabel("Lambda Window")
    ax_m.set_xticks(np.arange(1, nw + 1, 2))
    ax_m.grid(alpha=0.2)

    ax_s = ax_m.twinx()
    ax_s.plot(x, spread, color="tab:red", lw=1.5, ls="--", label="std across walkers")
    ax_s.set_ylabel("std across walkers", color="tab:red")
    ax_s.tick_params(axis="y", labelcolor="tab:red")
    ax_s.set_ylim(bottom=0)

    lines = ax_m.get_lines() + ax_s.get_lines()
    ax_m.legend(lines, [ln.get_label() for ln in lines], frameon=False, fontsize=9)

    path = outdir / f"{prefix}_exchange_probability_by_walker.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    if undersampled:
        print(f"greyed {undersampled} cells with <{min_attempts} attempts")
    return path


def plot_exchange_flux(
    traj: np.ndarray,
    outdir: Path,
    prefix: str = "walker",
    label: str = "",
    exchange_interval: float = 1.0,
    time_unit: str = "attempt",
) -> Path:
    """Per-window exchange rate constants and gross crossing flux.

    Top panel: first-order rate constants ``k_up``/``k_down`` for leaving each
    window. Bottom panel: gross walker-crossing flux at each boundary, which
    dips at diffusion bottlenecks. Net flux is omitted because walker
    conservation forces it to zero at every boundary.
    """
    fr = analysis.exchange_flux(traj, exchange_interval=exchange_interval)
    nw = analysis.n_windows(traj)
    windows = np.arange(1, nw + 1)
    rate_unit = "attempt" if exchange_interval == 1.0 else time_unit

    fig, (ax_k, ax_j) = plt.subplots(
        2, 1, figsize=(9, 8), sharex=True, constrained_layout=True
    )

    ax_k.plot(windows, fr.k_up, "o-", color="tab:blue", lw=1.5, ms=4, label="$k_{up}$ (i→i+1)")
    ax_k.plot(windows, fr.k_down, "s-", color="tab:red", lw=1.5, ms=4, label="$k_{down}$ (i→i-1)")
    ax_k.set_title(_title(label, "Exchange Rate Constants and Flux"))
    ax_k.set_ylabel(f"rate constant (1/{rate_unit})")
    ax_k.set_ylim(bottom=0)
    ax_k.grid(alpha=0.2)
    ax_k.legend(frameon=False, fontsize=9)

    ax_j.bar(fr.boundaries + 0.5, fr.gross_flux, width=0.9, color="tab:purple", alpha=0.8)
    ax_j.set_ylabel(f"gross crossings / {rate_unit}")
    ax_j.set_xlabel("Lambda Window")
    ax_j.set_xticks(np.arange(1, nw + 1, 2))
    ax_j.grid(axis="y", alpha=0.2)

    path = outdir / f"{prefix}_exchange_flux.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    bottleneck = int(fr.boundaries[np.argmin(fr.gross_flux)])
    print(
        f"flux bottleneck at boundary {bottleneck}-{bottleneck + 1} "
        f"(gross {fr.gross_flux.min():.4f}/{rate_unit}); "
        f"net |flux| max {np.abs(fr.net_flux).max():.2e}"
    )
    return path


def plot_replica_flow(
    traj: np.ndarray,
    outdir: Path,
    prefix: str = "walker",
    label: str = "",
    exchange_interval: float = 1.0,
    time_unit: str = "attempt",
) -> Path:
    """Trebst-Troyer replica flow: up-fraction f(λ) and optimal window density.

    Top panel: steady-state fraction of up-moving walkers per window against the
    ideal linear profile; the largest gap to linearity is the bottleneck.
    Bottom panel: the suggested relative window density (``~ sqrt`` of the local
    f drop) — peaks mark where windows should be added.
    """
    rf = analysis.replica_flow(traj, exchange_interval=exchange_interval)
    nw = analysis.n_windows(traj)
    windows = np.arange(1, nw + 1)
    rate_unit = "attempt" if exchange_interval == 1.0 else time_unit

    fig, (ax_f, ax_d) = plt.subplots(
        2, 1, figsize=(9, 8), sharex=True, constrained_layout=True
    )

    ax_f.plot([1, nw], [1, 0], color="gray", ls="--", lw=1, label="ideal (linear)")
    ax_f.plot(windows, rf.f_up, "o-", color="tab:green", lw=1.5, ms=4, label="f(λ)")
    ax_f.set_title(
        _title(
            label,
            f"Replica Flow — {rf.round_trips} round trips "
            f"({rf.round_trip_rate:.2e}/{rate_unit})",
        )
    )
    ax_f.set_ylabel("fraction moving up  f(λ)")
    ax_f.set_ylim(-0.02, 1.02)
    ax_f.grid(alpha=0.2)
    ax_f.legend(frameon=False, fontsize=9)

    ax_d.bar(rf.boundaries + 0.5, rf.optimal_density, width=0.9, color="tab:orange", alpha=0.8)
    ax_d.axhline(1.0, color="gray", ls="--", lw=1, label="uniform")
    ax_d.set_ylabel("suggested relative\nwindow density")
    ax_d.set_xlabel("Lambda Window")
    ax_d.set_xticks(np.arange(1, nw + 1, 2))
    ax_d.grid(axis="y", alpha=0.2)
    ax_d.legend(frameon=False, fontsize=9)

    path = outdir / f"{prefix}_replica_flow.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    bottleneck = int(rf.boundaries[np.argmax(rf.f_drop)])
    print(
        f"replica-flow bottleneck at boundary {bottleneck}-{bottleneck + 1} "
        f"(f drop {rf.f_drop.max():.3f}); labeled fraction {rf.labeled_fraction:.2f}; "
        f"mean up-current {rf.mean_current:.2e}/{rate_unit}"
    )
    return path


def plot_convergence(
    traj: np.ndarray,
    outdir: Path,
    prefix: str = "walker",
    label: str = "",
    n_blocks: int = 2,
    exchange_interval: float = 1.0,
    time_unit: str = "attempt",
) -> Path:
    """Stationarity check: per-block f(λ) overlay and cumulative round trips.

    If the per-block ``f(λ)`` curves overlap and the cumulative round-trip count
    grows at a constant slope, the run is converged.
    """
    blocks = analysis.block_replica_flow(
        traj, n_blocks=n_blocks, exchange_interval=exchange_interval
    )
    nw = analysis.n_windows(traj)
    windows = np.arange(1, nw + 1)
    rate_unit = "attempt" if exchange_interval == 1.0 else time_unit

    fig, (ax_f, ax_c) = plt.subplots(
        2, 1, figsize=(9, 8), constrained_layout=True
    )

    cmap = plt.get_cmap("viridis", n_blocks)
    for i, bf in enumerate(blocks):
        ax_f.plot(
            windows, bf.f_up, "o-", ms=3, lw=1.4, color=cmap(i),
            label=f"block {i + 1} ({bf.round_trip_rate:.1e}/{rate_unit})",
        )
    ax_f.plot([1, nw], [1, 0], color="gray", ls="--", lw=1, label="ideal")
    ax_f.set_title(_title(label, f"Convergence ({n_blocks} blocks)"))
    ax_f.set_xlabel("Lambda Window")
    ax_f.set_ylabel("fraction moving up  f(λ)")
    ax_f.set_ylim(-0.02, 1.02)
    ax_f.set_xticks(np.arange(1, nw + 1, 2))
    ax_f.grid(alpha=0.2)
    ax_f.legend(frameon=False, fontsize=8)

    events = analysis.cumulative_round_trips(traj)
    n_steps = traj.shape[0] - 1
    if len(events):
        times = np.concatenate(([0], events, [n_steps])) * exchange_interval
        counts = np.concatenate(([0], np.arange(1, len(events) + 1), [len(events)]))
        ax_c.step(times, counts, where="post", color="tab:blue", lw=1.5)
    ideal = (np.array([0, n_steps]) * exchange_interval, [0, len(events)])
    ax_c.plot(*ideal, color="gray", ls="--", lw=1, label="constant rate")
    ax_c.set_xlabel(f"Exchange Attempt ({rate_unit})" if exchange_interval != 1.0 else "Exchange Attempt")
    ax_c.set_ylabel("cumulative traversals\n(all walkers)")
    ax_c.grid(alpha=0.2)
    ax_c.legend(frameon=False, fontsize=9)

    path = outdir / f"{prefix}_convergence.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    rates = [b.round_trip_rate for b in blocks]
    print(
        f"per-block round-trip rate ({rate_unit}): "
        + ", ".join(f"{r:.2e}" for r in rates)
    )
    return path


def plot_roundtrip_time_distribution(
    traj: np.ndarray,
    outdir: Path,
    prefix: str = "walker",
    label: str = "",
    exchange_interval: float = 1.0,
    time_unit: str = "attempt",
) -> Path:
    """Distribution of endpoint-to-endpoint traversal times."""
    durations = analysis.traversal_times(traj) * exchange_interval
    rate_unit = "attempt" if exchange_interval == 1.0 else time_unit

    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    if len(durations):
        ax.hist(durations, bins=min(40, max(5, len(durations))), color="teal", alpha=0.8)
        mean, median = float(np.mean(durations)), float(np.median(durations))
        ax.axvline(mean, color="tab:red", lw=2, label=f"mean {mean:.0f}")
        ax.axvline(median, color="black", lw=1.5, ls="--", label=f"median {median:.0f}")
        ax.legend(frameon=False, fontsize=9)
    else:
        ax.text(0.5, 0.5, "no completed traversals", ha="center", va="center",
                transform=ax.transAxes)
    ax.set_title(_title(label, f"Traversal Time Distribution (n={len(durations)})"))
    ax.set_xlabel(f"traversal time ({rate_unit}s)")
    ax.set_ylabel("count")
    ax.grid(alpha=0.2)

    path = outdir / f"{prefix}_roundtrip_time_distribution.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def plot_walker_net_drift(
    traj: np.ndarray,
    outdir: Path,
    prefix: str = "walker",
    label: str = "",
    min_residence: int = 10,
    gamma: float = 2.5,
    exchange_interval: float = 1.0,
    time_unit: str = "attempt",
) -> Path:
    """Heatmap of per-walker net drift ``k_up - k_down`` by window.

    Positive (blue) means the walker tends to climb out of that window, negative
    (red) that it tends to fall. The color scale is set from the interior
    windows so the reflecting endpoints (window 1 can only go up, the top only
    down) do not dominate. Cells below ``min_residence`` are greyed out.
    ``gamma`` controls the width of the neutral white band (1 = linear, larger =
    wider white center, so only strong drifts show color).
    """
    drift, _, _, residence = analysis.walker_rate_constants(
        traj, exchange_interval=exchange_interval
    )
    nw = analysis.n_windows(traj)
    rate_unit = "attempt" if exchange_interval == 1.0 else time_unit

    display = np.where(residence >= min_residence, drift, np.nan)
    undersampled = int(np.sum((residence > 0) & (residence < min_residence)))
    interior = display[:, 1:-1] if nw > 2 else display
    vabs = np.nanmax(np.abs(interior)) if np.any(np.isfinite(interior)) else 1.0
    vabs = float(vabs) or 1.0

    fig, ax = plt.subplots(figsize=(9, 7), constrained_layout=True)
    cmap = plt.get_cmap("RdBu").copy()
    cmap.set_bad("0.8")
    im = ax.imshow(
        display, aspect="auto", origin="lower", interpolation="nearest",
        cmap=cmap, norm=_symmetric_gamma_norm(vabs, gamma),
        extent=(0.5, nw + 0.5, 0.5, nw + 0.5),
    )
    ax.set_title(_title(label, "Per-Walker Net Drift  $k_{up}-k_{down}$"))
    ax.set_xlabel("Lambda Window")
    ax.set_ylabel("Walker (starting window)")
    ax.set_xticks(np.arange(1, nw + 1, 2))
    ax.set_yticks(np.arange(1, nw + 1, 2))
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, extend="both")
    cbar.set_label(f"net drift $k_{{up}}-k_{{down}}$ (1/{rate_unit})\n(blue=climbs, red=falls)")

    path = outdir / f"{prefix}_walker_net_drift.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    if undersampled:
        print(f"greyed {undersampled} cells with <{min_residence} residence")
    return path


#: Plot functions that take only the standard ``(traj, outdir, prefix, label)``
#: signature, used by the CLI to render the full default set.
DEFAULT_PLOTS = (
    plot_msd_curves,
    plot_heatmap,
    plot_traces,
    plot_roundtrips,
    plot_occupancy_profiles,
    plot_occupancy_ridgelines,
    plot_conditioned_comparison,
    plot_lag_conditioned_comparison,
)
