# remanalysis

Walker-diffusion analysis for a single replica-exchange MD (REMD) exchange log.

Given one remlog, it replays the accepted swaps into per-walker position
trajectories and renders a set of diffusion diagnostics: mean-squared
displacement, a position heatmap, example traces, end-to-end round trips,
occupancy profiles and ridgelines, conditioned/lag-conditioned occupancy
comparisons, the conditional exchange-acceptance per walker and window, and the
per-window exchange rate constants and walker flux, and a Trebst-Troyer
replica-flow analysis with a suggested window-density reweighting. It also
writes a convergence check, a traversal-time distribution, and a machine-readable
summary (JSON + per-window CSV).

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

### Exchange rate constants and flux

`..._exchange_flux.png` reports nearest-neighbor first-order rate constants
`k_up`/`k_down` for leaving each window (`transitions / residence time`) and the
gross walker-crossing flux at each boundary, which dips at diffusion
bottlenecks. By default rates are per exchange attempt; pass
`--exchange-interval` (with `--time-unit`, e.g. `--exchange-interval 2
--time-unit ps`) to report physical rates. Net flux is not plotted: because the
walkers form a permutation of the windows at every step, the net current across
every boundary is identically zero (a useful consistency check, surfaced in the
console output).

### Replica flow (Trebst-Troyer)

`..._replica_flow.png` labels each walker by the last endpoint it touched and
plots the steady-state fraction moving up, `f(λ)`, against the ideal linear
profile — the largest gap to linearity is the diffusion bottleneck. Unlike the
raw walker flux, the *labeled* current is nonzero; the bottom panel converts the
local drop in `f` into a suggested relative window density (peaks where windows
should be added, following feedback-optimized parallel tempering). The console
prints the round-trip count/rate, labeled fraction, and mean up-current; pass
`--exchange-interval`/`--time-unit` for physical rate units.

### Per-walker net drift

`..._walker_net_drift.png` is a walker × window heatmap of the per-walker net
drift `k_up - k_down` (blue = the walker tends to climb out of that window, red
= tends to fall). The reflecting endpoints (window 1 can only go up, the top
only down) are excluded when setting the color scale so interior structure stays
visible; cells below `--min-residence` are greyed out. Unlike the acceptance
heatmap, this exposes each walker's directional kinetics — bottlenecks show up
as a red wall where walkers get pushed back. `--drift-gamma` (default 2.5) sets
the color sensitivity: higher values widen the neutral white center so only
strong drifts show color (1.0 is a plain linear scale).

### Convergence and traversal times

`..._convergence.png` splits the run into `--blocks` contiguous blocks (default
2) and overlays `f(λ)` per block alongside the cumulative traversal count;
overlapping curves and a constant slope indicate a converged, steady-state run.
`..._roundtrip_time_distribution.png` histograms the endpoint-to-endpoint
traversal times (a full round trip is two traversals).

### Summary export

`..._summary.json` collects the headline metrics (acceptance, round trips/rate,
traversal-time mean/median, replica-flow bottleneck, `f(λ)`, optimal density,
rate constants) and `..._per_window.csv` tabulates the per-window quantities.
NaN values (e.g. rate constants at the endpoints) become `null`/blank.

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
