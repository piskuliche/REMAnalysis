"""Parse a single REMD exchange log into a walker-position trajectory."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import numpy as np

# A line that starts a new exchange block, e.g. "# exchange 42".
PAT_EXCHANGE = re.compile(r"^# exchange\s+(\d+)")

# A per-replica row. Columns are, in order:
#   replica  neighbor  temperature  energy  energy  tag  tag  success(T/F)  rng
# The temperature is no longer pinned to a specific value so that logs run at
# any temperature parse cleanly.
PAT_ROW = re.compile(
    r"^\s*(\d+)\s+(-?\d+)\s+[-0-9.]+\s+[-0-9.]+\s+[-0-9.]+"
    r"\s+[-A-Za-z0-9.]+\s+[-A-Za-z0-9.]+\s+([TF])\s+([0-9.]+)"
)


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


def parse_log(path: Path) -> np.ndarray:
    """Parse a single remlog file into a walker-position trajectory."""
    return build_trajectory(parse_exchanges(read_log_text(Path(path))))
