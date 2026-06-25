# remanalysis

Walker-diffusion analysis for a single replica-exchange MD (REMD) exchange log.

Given one remlog, it replays the accepted swaps into per-walker position
trajectories and renders a set of diffusion diagnostics: mean-squared
displacement, a position heatmap, example traces, end-to-end round trips,
occupancy profiles and ridgelines, conditioned/lag-conditioned occupancy
comparisons, and the conditional exchange-acceptance per walker and window.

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
- `--min-attempts` — minimum attempts before a `(walker, window)` acceptance
  cell is drawn; sparser cells are greyed as under-sampled (default: 10)

### Exchange acceptance by walker

`..._exchange_probability_by_walker.png` shows `P(accept | walker, window)` as a
walker × window heatmap, with a lower panel of the pooled per-window acceptance
`P(accept | window)` and the across-walker spread. Vertical stripes mean
acceptance is governed by the window alone (the stationary, well-mixed case);
horizontal structure or a large spread flags walker-dependent acceptance, and
greyed corners mark windows a walker rarely reached.

## Movie

Animate a plot filling in exchange-by-exchange:

```bash
rem-diffusion-movie remd.log.tar.zst -o walker.mp4 --plot heatmap -l complex
rem-diffusion-movie remd.log.tar.zst -o walker.gif --plot occupancy
```

The output format follows the suffix (`.mp4` needs ffmpeg; `.gif` uses the
bundled Pillow writer, and is also used as an automatic fallback when ffmpeg is
missing). `--frames` caps the frame count (the trajectory is subsampled to fit)
and `--fps` sets playback speed.

## Library

```python
from remanalysis import parse_log
from remanalysis import analysis, plotting

traj = parse_log("remd.log.tar.zst")          # (n_steps + 1, n_windows)
rt = analysis.roundtrips_by_window(traj)
plotting.plot_occupancy_profiles(traj, outdir=".", label="complex")
```
