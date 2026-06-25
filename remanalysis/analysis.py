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


def exchange_probability_by_walker(
    traj: np.ndarray, accept: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Conditional exchange-acceptance per (walker, window).

    For every exchange, each walker occupies one window and makes at most one
    attempt; its outcome is credited to ``(walker, window)``. Marginalizing over
    time gives ``P(accept | walker, window)``.

    Parameters
    ----------
    traj
        Trajectory of shape ``(n_exchanges + 1, n_windows)``.
    accept
        Acceptance array of shape ``(n_exchanges, n_windows)`` aligned with the
        pre-swap occupancy ``traj[:-1]`` (see
        :func:`remanalysis.parsing.build_acceptance`).

    Returns
    -------
    prob
        ``(n_walkers, n_windows)`` acceptance probability; ``nan`` where a walker
        made no attempts in that window. Row ``k`` is the walker that started in
        window ``k + 1``.
    attempts
        ``(n_walkers, n_windows)`` count of attempts behind each ``prob`` cell.
    marginal
        ``(n_windows,)`` window acceptance ``P(accept | window)`` pooled over
        walkers (independent of identity).
    """
    nw = n_windows(traj)
    traj_pre = traj[:-1]
    n_steps = traj_pre.shape[0]
    if accept.shape != (n_steps, nw):
        raise ValueError(
            f"accept shape {accept.shape} does not match trajectory {(n_steps, nw)}"
        )

    # walker_at[t, w] = index of the walker occupying window w+1 at time t.
    walker_at = np.empty_like(traj_pre)
    rows = np.arange(n_steps)[:, None]
    walker_at[rows, traj_pre - 1] = np.arange(nw)[None, :]

    mask = ~np.isnan(accept)
    t_idx, w_idx = np.where(mask)
    walker_idx = walker_at[t_idx, w_idx]

    attempts = np.zeros((nw, nw))
    accepted = np.zeros((nw, nw))
    np.add.at(attempts, (walker_idx, w_idx), 1.0)
    np.add.at(accepted, (walker_idx, w_idx), accept[t_idx, w_idx])

    with np.errstate(invalid="ignore", divide="ignore"):
        prob = np.where(attempts > 0, accepted / attempts, np.nan)
        col_attempts = attempts.sum(axis=0)
        marginal = np.where(col_attempts > 0, accepted.sum(axis=0) / col_attempts, np.nan)
    return prob, attempts, marginal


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
