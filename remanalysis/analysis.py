"""Diffusion analyses over a single walker-position trajectory.

Every function takes a trajectory of shape ``(n_steps + 1, n_windows)`` as
produced by :func:`remanalysis.parsing.parse_log`, where column ``w`` tracks
the walker that started in window ``w + 1``.
"""

from __future__ import annotations

import numpy as np


def n_windows(traj: np.ndarray) -> int:
    return traj.shape[1]


def sample_windows(traj: np.ndarray, n: int = 5) -> list[int]:
    """Pick up to ``n`` representative starting windows spanning the range."""
    nw = n_windows(traj)
    if nw <= n:
        return list(range(1, nw + 1))
    return sorted({int(w) for w in np.linspace(1, nw, n)})


def msd(traj: np.ndarray) -> np.ndarray:
    """Squared displacement from the starting window, per window over time.

    Returns an ``(n_windows, n_steps + 1)`` array.
    """
    starts = np.arange(1, n_windows(traj) + 1)[None, :]
    disp = traj - starts
    return (disp.T) ** 2


def roundtrip_count(pos: np.ndarray, total_windows: int) -> int:
    """Count end-to-end round trips (window 1 <-> last window) for one walker."""
    state = "mid"
    count = 0
    for p in pos:
        if state in ("mid", "high") and p == 1:
            if state == "high":
                count += 1
            state = "low"
        elif state in ("mid", "low") and p == total_windows:
            if state == "low":
                count += 1
            state = "high"
    return count


def roundtrips_by_window(traj: np.ndarray) -> np.ndarray:
    """Round-trip count for each starting window."""
    nw = n_windows(traj)
    return np.array([roundtrip_count(traj[:, w], nw) for w in range(nw)])


def occupancy_probabilities(traj: np.ndarray) -> np.ndarray:
    """Window-occupancy distribution for each starting window.

    Returns an ``(n_windows, n_windows)`` array; row ``s`` is the probability
    of the walker that started in window ``s + 1`` being in each window.
    """
    nw = n_windows(traj)
    probs = np.zeros((nw, nw), dtype=float)
    for start in range(nw):
        probs[start] = np.bincount(traj[:, start] - 1, minlength=nw)
    probs /= traj.shape[0]
    return probs


def native_profile(traj: np.ndarray, start_window: int) -> np.ndarray:
    """Occupancy distribution for a walker that starts in ``start_window``."""
    nw = n_windows(traj)
    counts = np.bincount(traj[:, start_window - 1] - 1, minlength=nw).astype(float)
    return counts / counts.sum()


def conditioned_profile_after_hit(
    traj: np.ndarray,
    start_window: int,
    target_window: int,
    lag: int = 0,
) -> tuple[np.ndarray, int | None]:
    """Occupancy of a walker after it first reaches ``target_window``.

    Returns the occupancy distribution over windows for the segment beginning
    ``lag`` steps after the first hit, plus the hit time (or ``None`` if the
    target was never reached).
    """
    nw = n_windows(traj)
    pos = traj[:, start_window - 1]
    hits = np.where(pos == target_window)[0]
    if len(hits) == 0:
        return np.zeros(nw, dtype=float), None

    hit_idx = int(hits[0])
    start_idx = hit_idx + lag
    if start_idx >= len(pos):
        return np.zeros(nw, dtype=float), hit_idx

    segment = pos[start_idx:]
    counts = np.bincount(segment - 1, minlength=nw).astype(float)
    return counts / len(segment), hit_idx
