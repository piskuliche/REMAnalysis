"""Animate a diffusion plot filling in over exchange attempts.

Renders a movie where the chosen plot is progressively revealed as more of the
trajectory is consumed. Output format is chosen from the file suffix: ``.mp4``
(requires ffmpeg) or ``.gif`` (uses Matplotlib's bundled Pillow writer).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import animation  # noqa: E402

from . import analysis  # noqa: E402


def _frame_times(n_steps: int, frames: int) -> list[int]:
    """Pick up to ``frames`` revealed-time cutoffs spanning ``[1, n_steps]``."""
    if frames >= n_steps:
        return list(range(1, n_steps + 1))
    return sorted({int(t) for t in np.linspace(1, n_steps, frames)})


def _writer(path: Path, fps: int):
    """Pick an animation writer from the output suffix, falling back to gif."""
    if path.suffix == ".gif":
        return animation.PillowWriter(fps=fps), path
    if animation.FFMpegWriter.isAvailable():
        return animation.FFMpegWriter(fps=fps, bitrate=2400), path
    print("ffmpeg not found; writing a .gif instead")
    return animation.PillowWriter(fps=fps), path.with_suffix(".gif")


def animate_heatmap(
    traj: np.ndarray,
    outpath: Path,
    label: str = "",
    frames: int = 200,
    fps: int = 20,
) -> Path:
    """Reveal the walker-position heatmap column by column over time."""
    n_steps = traj.shape[0] - 1
    nw = traj.shape[1]
    times = _frame_times(n_steps, frames)

    canvas = np.full(traj.T.shape, np.nan)
    fig, ax = plt.subplots(figsize=(8, 6), constrained_layout=True)
    cmap = plt.get_cmap("magma").copy()
    cmap.set_bad(cmap(0.0))
    im = ax.imshow(
        canvas, aspect="auto", origin="lower", interpolation="nearest",
        cmap=cmap, vmin=1, vmax=nw,
    )
    ax.set_xlabel("Exchange Attempt")
    ax.set_ylabel("Starting Window")
    ax.set_yticks(np.arange(0, nw, 2))
    ax.set_yticklabels(np.arange(1, nw + 1, 2))
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Current Window")
    title = ax.set_title("")

    base = f"{label}: " if label else ""

    def update(t: int):
        canvas[:, :t] = traj.T[:, :t]
        im.set_data(canvas)
        title.set_text(f"{base}Walker Position (exchange {t}/{n_steps})")
        return im, title

    outpath = _save(fig, update, times, outpath, fps)
    plt.close(fig)
    return outpath


def animate_occupancy(
    traj: np.ndarray,
    outpath: Path,
    label: str = "",
    frames: int = 200,
    fps: int = 20,
) -> Path:
    """Show occupancy profiles accumulating as more exchanges are seen."""
    n_steps = traj.shape[0] - 1
    nw = traj.shape[1]
    times = _frame_times(n_steps, frames)
    windows = analysis.sample_windows(traj)
    x = np.arange(1, nw + 1)

    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    cmap = plt.get_cmap("viridis", len(windows))
    lines = [
        ax.plot([], [], lw=2, color=cmap(i), label=f"start w{w}")[0]
        for i, w in enumerate(windows)
    ]
    ax.set_xlim(1, nw)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Current Window")
    ax.set_ylabel("Occupancy Probability")
    ax.set_xticks(np.arange(1, nw + 1, 2))
    ax.grid(alpha=0.2)
    ax.legend(frameon=False, fontsize=9)
    title = ax.set_title("")
    base = f"{label}: " if label else ""

    def update(t: int):
        probs = analysis.occupancy_probabilities(traj[: t + 1])
        ymax = 0.0
        for line, w in zip(lines, windows):
            prof = probs[w - 1]
            line.set_data(x, prof)
            ymax = max(ymax, prof.max())
        ax.set_ylim(0, max(0.1, ymax * 1.1))
        title.set_text(f"{base}Occupancy Profiles (exchange {t}/{n_steps})")
        return (*lines, title)

    outpath = _save(fig, update, times, outpath, fps)
    plt.close(fig)
    return outpath


def _save(fig, update, times, outpath: Path, fps: int) -> Path:
    writer, outpath = _writer(Path(outpath), fps)
    outpath.parent.mkdir(parents=True, exist_ok=True)
    anim = animation.FuncAnimation(fig, update, frames=times, blit=False)
    anim.save(str(outpath), writer=writer)
    return outpath


#: Available animations, keyed by the CLI ``--plot`` choice.
ANIMATIONS = {
    "heatmap": animate_heatmap,
    "occupancy": animate_occupancy,
}
