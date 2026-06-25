"""Parse a single REMD exchange log into a walker-position trajectory."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import numpy as np

# A line that starts a new exchange block, e.g. "# exchange 42".
PAT_EXCHANGE = re.compile(r"^# exchange\s+(\d+)")

# A per-replica row. Columns are, in order:
#   replica  neighbor  Temp0  PotE(x_1)  PotE(x_2)  left_fe  right_fe  Success  rate
# Amber writes these fixed-width, so adjacent numeric columns can run together
# (e.g. "298.00-129690.32") and the fe columns may read "-Infinity". We only
# need the replica, neighbor, and success flag, so match the two leading
# integers and the standalone T/F that precedes the trailing success rate, and
# skip over whatever lies between.
PAT_ROW = re.compile(r"^\s*(\d+)\s+(-?\d+)\b.*\s([TF])\s+[-0-9.]+\s*$")


def read_log_text(path: Path) -> str:
    """Return the text of a remlog, transparently decompressing ``.tar.zst``.

    A plain log file is read directly. A ``.tar.zst`` archive is streamed
    through ``tar``/``unzstd`` and its contents are concatenated to stdout.
    """
    path = Path(path)
    if path.suffix == ".zst" or path.name.endswith(".tar.zst"):
        return subprocess.check_output(
            ["tar", "--use-compress-program=unzstd", "-xOf", str(path)],
            text=True,
            errors="ignore",
        )
    return path.read_text(errors="ignore")


def parse_exchanges(text: str) -> list[list[tuple[int, int, bool]]]:
    """Split raw log text into a list of exchange blocks.

    Each block is a list of ``(replica, neighbor, success)`` tuples.
    """
    exchanges: list[list[tuple[int, int, bool]]] = []
    current: list[tuple[int, int, bool]] | None = None
    for line in text.splitlines():
        if PAT_EXCHANGE.match(line):
            if current is not None:
                exchanges.append(current)
            current = []
            continue
        row = PAT_ROW.match(line)
        if row and current is not None:
            current.append((int(row.group(1)), int(row.group(2)), row.group(3) == "T"))
    if current is not None:
        exchanges.append(current)
    return exchanges


def build_trajectory(exchanges: list[list[tuple[int, int, bool]]]) -> np.ndarray:
    """Replay accepted swaps to produce a walker-position trajectory.

    Returns an ``(n_exchanges + 1, n_windows)`` integer array where entry
    ``[t, w]`` is the window index (1-based) occupied at time ``t`` by the
    walker that started in window ``w + 1``.
    """
    if not exchanges:
        raise ValueError("no exchange blocks found in log")

    n_windows = max(rep for block in exchanges for rep, _, _ in block)
    walker_at_pos = list(range(1, n_windows + 1))
    pos_of_walker = list(range(1, n_windows + 1))
    traj = np.zeros((len(exchanges) + 1, n_windows), dtype=int)
    traj[0] = np.arange(1, n_windows + 1)

    for t, block in enumerate(exchanges, start=1):
        for rep, neigh, success in block:
            if neigh == -1 or rep > neigh:
                continue
            if success:
                wi = walker_at_pos[rep - 1]
                wj = walker_at_pos[neigh - 1]
                walker_at_pos[rep - 1], walker_at_pos[neigh - 1] = wj, wi
                pos_of_walker[wi - 1], pos_of_walker[wj - 1] = neigh, rep
        traj[t] = np.array(pos_of_walker)
    return traj


def build_acceptance(exchanges: list[list[tuple[int, int, bool]]]) -> np.ndarray:
    """Per-window exchange-attempt outcomes, one row per exchange block.

    Returns an ``(n_exchanges, n_windows)`` float array where entry ``[i, w]``
    is ``1.0``/``0.0`` for an accepted/rejected attempt at window ``w + 1`` in
    block ``i``, and ``nan`` when that window made no attempt (neighbor ``-1``).
    Row ``i`` aligns with the pre-swap occupancy ``trajectory[i]``.
    """
    if not exchanges:
        raise ValueError("no exchange blocks found in log")

    n_windows = max(rep for block in exchanges for rep, _, _ in block)
    accept = np.full((len(exchanges), n_windows), np.nan)
    for i, block in enumerate(exchanges):
        for rep, neigh, success in block:
            if neigh != -1:
                accept[i, rep - 1] = 1.0 if success else 0.0
    return accept


def parse_log(path: Path) -> np.ndarray:
    """Parse a single remlog file into a walker-position trajectory."""
    return build_trajectory(parse_exchanges(read_log_text(Path(path))))


def parse_log_with_acceptance(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Parse a remlog into ``(trajectory, acceptance)``.

    ``trajectory`` has shape ``(n_exchanges + 1, n_windows)`` and ``acceptance``
    has shape ``(n_exchanges, n_windows)``; ``acceptance[i]`` is aligned with the
    pre-swap occupancy ``trajectory[i]``.
    """
    exchanges = parse_exchanges(read_log_text(Path(path)))
    return build_trajectory(exchanges), build_acceptance(exchanges)
