# Details

Material moved out of the [README](../README.md): the full scenario set-up, the learning-rate choices, timing,
reproducibility, where the shipped outputs come from, and the full comparison with Gauss-FWI.

## Scenarios

| | Lens model (synthetic) | Marmousi | Overthrust |
|---|---|---|---|
| grid | 120 x 240 @ 12.5 m (1.5 x 3 km) | 140 x 680 @ 25 m (3.5 x 17 km), 2 x 2 block average of sweep's 12.5 m demo | 93 x 400 @ 50 m (4.65 x 20 km), 2 x 2 block average of sweep's 25 m demo |
| dt / nt | 1 ms / 2000 (2 s) | 2 ms / 2000 (4 s) | 3 ms / 1500 (4.5 s) |
| shots / receivers | 16 / 120 (every 2 cells) | 24 / 340 | 20 / 200 |
| free surface | no (PML all round) | yes | yes |
| starting models | smooth (σ = 225 m) | smooth (σ = 300 m), linear gradient, constant (2840 m/s) | smooth (σ = 300 m), linear gradient, constant (4483 m/s) |
| bands, smooth start | Ricker 4 → 8 Hz | 3 → 6 Hz | 3 → 5 Hz |
| bands, linear start | | 2 → 3 → 6 Hz | 2 → 3 → 5 Hz |
| bands, constant start | | 1 → 2 → 3 → 6 Hz | 1 → 2 → 3 → 5 Hz |
| low-cut data (constant start) | | f_cut = 2 Hz: low-pass 3.5 → 5 Hz → full | same |

*Ricker per band* means each band re-models the observed data with that band's Ricker wavelet, which keeps
substantial energy below the peak frequency (a 1 Hz Ricker is far more favourable than real data). The *low-cut*
scenarios model the data once with a broadband Ricker (6 Hz Marmousi, 5 Hz Overthrust), apply a zero-phase
Butterworth high-pass whose corner is chosen so that every band is at least 46 dB below its own peak for
f ≤ f_cut, low-pass per band, and apply the same filters to the modelling wavelet (`gsfwi.make_data`).

The inversion mask `m(x)` is shared by all methods: the water column (Marmousi) or the top rows holding the sources
and receivers (Overthrust: 2 rows, lens: 4 rows) are not inverted. The RMSE is taken over the whole grid for the
lens model and over the invertible region for Marmousi and Overthrust.

## Methods

* Gaussians: `Σ_k = R(θ_k) diag(s1², s2²) R(θ_k)ᵀ`. Tiled rendering differs from dense rendering by at most
  0.05 m/s.
* Adaptive Gaussians: 3DGS / GaussianImage-style density control, active during the first 75 % of the iterations;
  new Gaussians get fresh Adam moments.
* Gauss-FWI refinement: the score of a Gaussian is the squared velocity gradient accumulated under its footprint;
  of the top 25 %, Gaussians refined before or whose halved scale would fall below 1.5 cells are skipped. The
  children sit at ±s_j/2 along the parent's principal axes. Scales are kept in [1.5, 150] cells.
* SIREN: 3 x 128, ω₀ = 30, output x 1000 m/s. ifwi-pub's SIREN: 6 x 128, bias-free, ω₀ = 30, output x 370 m/s.
* Hash encoding: ifwi-pub's 4-level Instant-NGP hash grid + 1-hidden-layer SIREN (paper Table 2 settings),
  output x 3700 m/s.

## Learning-rate choices

The learning rate (and N for the Gaussians) is the minimum of the final model RMSE over a sweep, an oracle choice
made the same way for every method (`gsfwi.HP`). The Gauss-FWI refinement was swept over 0.0625–2
(`gsfwi.GSREF_LR`); the optimum is inside the range in 8 of the 9 scenarios. Exceptions:

* Marmousi with low-cut data: the global RMSE keeps falling as the learning rate shrinks because the model moves
  less, while the shallow part gets worse. Gauss-FWI refinement, lr 0.125 / 0.0625: 691 / 659 m/s, shallow
  333 / 406, final data misfit 0.11–0.14 / 0.20–0.27. Fixed-N Gaussians, lr 1 / 0.25: 852 / 831, shallow
  346 / 463. ifwi-pub's SIREN uses lr 1; the global-RMSE pick (lr 0.3, 849) barely moves the model (data
  misfit > 1). The table uses the first of each pair.
* The two adaptive-Gaussian runs on Overthrust from the constant start (with and without low-cut) use the
  smooth-start hyper-parameters; they were not part of the sweep.

Sensitivity: the fixed-N Gaussians change little between neighbouring learning rates and, in a 3-seed check on the
low-cut data, between seeds (±10–30 m/s). The hash encoding can go from best to failed one learning-rate step away
(Overthrust constant start: lr 0.3 / 1 / 3 / 10 → 759 / 257 / 211 / 1107), and the SIREN's global RMSE varies by
±150–300 between seeds. The Gauss-FWI refinement diverges one step above the optimum from the constant start
(Marmousi lr 0.25 / 0.5 → 388 / 1110, Overthrust 0.5 / 1 → 280 / 1253); on the other starts it degrades or
diverges two to four steps above the optimum.

## Timing

RTX 6000 Ada 48 GB. A method notebook takes about 45 min (lens 2.5 min, Overthrust 3–4 min, Marmousi 7 min per
scenario). Some wall times in the notebooks' summary tables were measured while other jobs shared the GPU (the lens
hash-encoding run took 8.7 min there against 2.3 min alone). On the lens model, sweep forward + adjoint of 16 shots
takes 213 ms per iteration; rendering + backward takes 0.2 ms (grid), 5 / 21 / 42 ms (N = 400 / 1600 / 3200
Gaussians, dense) and 1.4 ms (SIREN).

## Reproducibility

On the lens model every method reproduces bit for bit. On Marmousi and Overthrust the grid FWI does too, but the
Gaussian runs do not: tiled rendering accumulates with atomic `index_add` on the GPU, so the summation order changes
from run to run. Two runs agree for the first iterations and then drift apart at the level of floating-point
rounding; the final RMSE differs by 1–2 m/s (Overthrust, fixed N: 232.2 vs 233.7). Differences of that size between
methods are not significant.

## Provenance of the shipped outputs

The lens scenario was recomputed from scratch when the notebooks were executed (bit-identical to the original runs
for every method except the adaptive Gaussians, which match up to iteration 50 and end at 204 vs 206 m/s). The
Marmousi and Overthrust caches were imported from the original experiment runs (`tools/import_results.py`), made with
the development version of the same code, except the two adaptive-Gaussian Overthrust constant-start runs and all
Gauss-FWI-refinement runs, which were computed with this code (the refinement's learning-rate sweep through
`scripts/run_fwi.py`).

## Full comparison with Gauss-FWI

Yang, Liu, Fang, Zhang and Feng, *Full-waveform inversion with adaptive anisotropic Gaussian primitives*,
[arXiv 2611.34441](https://arxiv.org/abs/2611.34441), v1, 25 Nov 2026. Same representation:
`v = v0 + s Σ a_k g_k`, six parameters per anisotropic Gaussian, amplitudes initialized at zero.

| | Gauss-FWI | This repository |
|---|---|---|
| Initial dictionary | 682 isotropic Gaussians on 5 dyadic levels | regular lattice (fixed N); smaller lattice (split/clone); the same 5 dyadic levels (Gauss-FWI refinement) |
| Density control | every 200 updates the top 25 % by accumulated gradient energy each get 4 zero-amplitude children (parent kept), up to 4096 | split along the major axis or clone by mean position gradient (`gsad`), and the Gauss-FWI rule (`gsref`), compared with a fixed N |
| Rendering | dense, O(KN) | tiled, 4σ cut-off, ~50x faster than dense at N = 4800 |
| Implicit-network baseline | one coordinate network (986,113 weights, architecture not given) | SIREN 3 x 128, SIREN 6 x 128 and the hash encoding, the last two from ifwi-pub |
| Models | 225 x 92 @ 20 m sections (4.5 x 1.8 km) of Marmousi and Overthrust, BP 2004 salt | full-width Marmousi (17 x 3.5 km) and Overthrust (20 x 4.65 km), lens model |
| Starting models | Overthrust: network output, linear, uniform; BP: smoothed, linear | smooth, linear gradient and constant, on both Marmousi and Overthrust |
| Missing low frequencies | high-pass below 8 Hz on 15 Hz Ricker data; cycle skipping judged from first-arrival times | low-cut at f_cut with ≥ 46 dB attenuation in every band, verified on long-record spectra |

Not adopted from Gauss-FWI: AdamW with per-group learning rates (Adam with column scaling and a learning-rate sweep
is used for every Gaussian variant here) and the vertical-extent bound σ_z ≤ 160 m, which is tied to its 20 m
grid. In its own ablation the refinement is the largest gain (Marmousi 254.5 → 143.6 m/s); under our protocol it
beats our split/clone densification in 8 of 9 scenarios and a fixed N in 6 of 9 (not on Marmousi smooth and linear
and Overthrust linear), and our split/clone beats a fixed N only in global RMSE on Overthrust with low-cut data
(547 vs 570, shallow 314 vs 290).
