# remanalysis

Walker-diffusion analysis for a single replica-exchange MD (REMD) exchange log.

Given one remlog, it replays the accepted swaps into per-walker position
trajectories and renders a set of diffusion diagnostics: mean-squared
displacement, a position heatmap, example traces, end-to-end round trips,
occupancy profiles and ridgelines, and conditioned/lag-conditioned occupancy
comparisons.

## Install

```bash
pip install -e .
```

`tar` with `unzstd` support must be on `PATH` to read `.tar.zst` logs; plain
log files are read directly.

## Usage

```bash
rem-diffusion path/to/remd.log.tar.zst -o figures/ -l complex
```

Options:

- `-o/--outdir` — output directory for PNGs (default: current directory)
- `-p/--prefix` — filename prefix (default: `walker`)
- `-l/--label` — title label, e.g. the system/leg name
- `--start-window`, `--target-window` — windows used by the conditioned plots
  (defaults: 1 and 6)

## Library

```python
from remanalysis import parse_log
from remanalysis import analysis, plotting

traj = parse_log("remd.log.tar.zst")          # (n_steps + 1, n_windows)
rt = analysis.roundtrips_by_window(traj)
plotting.plot_occupancy_profiles(traj, outdir=".", label="complex")
```
