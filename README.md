# gs-fwi-pub

Full-waveform inversion with **anisotropic Gaussian primitives** (a "splatting" parameterization of the
velocity model), compared under one protocol against **conventional grid FWI**, **SIREN** implicit FWI and
**hash-encoded** implicit FWI, on a synthetic lens model, Marmousi and Overthrust, from smooth, linear-gradient
and constant starting models, with Ricker-multiscale data and with genuinely low-cut data.

All forward/adjoint modelling runs on the [**sweep**](https://github.com/DeepWave-KAUST/sweep) differentiable
wave solver. The hash encoding and the 6 x 128 SIREN baseline are run through the code of
[**ifwi-pub**](https://github.com/DeepWave-KAUST/ifwi-pub) (`src/ifwi_sweep.py`, vendored unchanged), so those
two baselines are the published implementations, not re-implementations.

One notebook per method, each running the same nine scenarios, plus one comparison notebook:

| Notebook | Method | Parameters (lens / Marmousi / Overthrust) |
|---|---|---|
| [`notebooks/conventional_fwi.ipynb`](notebooks/conventional_fwi.ipynb) | conventional FWI, grid velocity | 28,800 / 95,200 / 37,200 |
| [`notebooks/gaussian_fwi.ipynb`](notebooks/gaussian_fwi.ipynb) | **Gaussian primitives, fixed N** | 9,576 / 14,364 / 11,970 |
| [`notebooks/gaussian_adaptive_fwi.ipynb`](notebooks/gaussian_adaptive_fwi.ipynb) | Gaussian primitives with densification and pruning | up to 7,200 / 21,600 / 9,000 |
| [`notebooks/siren_fwi.ipynb`](notebooks/siren_fwi.ipynb) | implicit FWI, SIREN 3 x 128 (ifwi-pub 6 x 128 SIREN on the low-cut data) | 33,537 (98,688) |
| [`notebooks/hash_encoding_fwi.ipynb`](notebooks/hash_encoding_fwi.ipynb) | implicit FWI, multiresolution hash encoding (ifwi-pub) | 123,832 |
| [`notebooks/compare.ipynb`](notebooks/compare.ipynb) | convergence matrix (data misfit and model RMSE per scenario), final models, summary table | |

![Convergence matrix](docs/convergence_matrix.png)

*Relative data misfit (left) and model RMSE (right) against iteration for every scenario and method; dotted
verticals mark the band changes, the dashed line is the starting model's RMSE.*

## Quick start

```bash
pip install -r requirements.txt
python examples/quickstart.py            # Gaussians vs. conventional FWI on the lens model, ~5 min on one GPU
```

It prints the final RMSE (initial 340, conventional FWI 163, Gaussians 167 m/s) and writes
`figures/quickstart_{models,ellipses,curves}.png`. Any single method and scenario runs from the command line
with the same code and cache as the notebooks:

```bash
python scripts/run_fwi.py --model overthrust --init linear --method gs
python scripts/run_fwi.py --model marmousi --init const --lowcut 2 --method hash
```

## Method

The velocity model is the starting model plus a masked perturbation,

```
v(x) = v_init(x) + m(x) · dv(x)
```

and `dv` is one of

* **Conventional FWI**: `dv` is the finite-difference grid itself.
* **Gaussian primitives** (`gs`): `dv = Σ_k a_k exp(−½ (x−μ_k)ᵀ Σ_k⁻¹ (x−μ_k))`,
  `Σ_k = R(θ_k) diag(s1², s2²) R(θ_k)ᵀ`; six parameters per Gaussian (centre, two log-scales, rotation,
  amplitude). The Gaussians start on a regular grid, isotropic, with `a = 0`. At each iteration they are
  rendered onto the FD grid (tiled rendering, 4σ cut-off, ~50x faster than dense at N = 4800, max difference
  0.05 m/s), the grid goes through the wave solver, and the gradient flows back to the six parameters by autograd.
* **Adaptive Gaussians** (`gsad`): the same, with 3DGS / GaussianImage-style density control: every 25
  iterations the Gaussians with the largest mean position gradient are split (along the major axis) or cloned,
  small-amplitude ones are pruned, with fresh Adam moments for the new ones; active during the first 75 % of the
  iterations.
* **SIREN** (`siren`): a 3 x 128 SIREN (ω₀ = 30) on the grid coordinates, output x 1000 m/s.
* **Hash encoding** (`hash`): ifwi-pub's 4-level Instant-NGP hash grid + 1-hidden-layer SIREN
  (paper Table 2 settings), output x 3700 m/s.
* **SIREN 6 x 128** (`sirenpub`): ifwi-pub's SIREN baseline (bias-free, ω₀ = 30, output x 370 m/s); used on
  the low-cut data.

`m(x)` is the inversion mask shared by all methods: the water column (Marmousi) or the top rows holding the
sources and receivers (Overthrust: 2 rows, lens: 4 rows) are not inverted.

**Protocol, identical for every method**: Adam, 600 iterations, cosine decay of the learning rate to 0.1x,
all shots every iteration, loss `‖d − d_obs‖² / ‖d_obs‖²`, multiscale by bands. The learning rate (and N for the
Gaussians) is selected per method and scenario by a sweep on the final model RMSE, an oracle choice made the
same way for every method (`gsfwi.HP` lists them). All runs are single-seed (`SEED = 0`).

### Scenarios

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
substantial energy below the peak frequency (a 1 Hz Ricker is far more favourable than real data). The
*low-cut* scenarios model the data once with a broadband Ricker (6 Hz Marmousi, 5 Hz Overthrust), apply a
zero-phase Butterworth high-pass whose corner is chosen so that every band is at least 46 dB below its own peak
for f ≤ f_cut, low-pass per band, and apply the same filters to the modelling wavelet (`gsfwi.make_data`).

## Layout

```
src/gsfwi.py            models, acquisition, data (incl. low-cut), the six parameterizations, FWI loop,
                        caching, metrics and plots
src/ifwi_sweep.py       ifwi-pub's hash encoding + SIREN (vendored, unchanged)
notebooks/              five method notebooks + compare.ipynb
examples/quickstart.py  Gaussians vs. conventional FWI on the lens model (~5 min)
scripts/run_fwi.py      one method on one scenario from the command line
docs/                   the figures shown in this README (copied from figures/)
results/                cached inversions (results/<scenario>_<method>.npz, gitignored)
figures/                figures written by the notebooks (gitignored); summary tables
logs/                   headless execution logs of the shipped notebook outputs
tools/make_notebooks.py regenerates the method notebooks from one template
tools/import_results.py authors' tool: converts the original experiment runs into the cache format
                        (needs the original result tree, not shipped)
```

No model data files are needed: the lens model is generated in code, Marmousi and Overthrust come from
`sweep.datasets` (bundled with `sweep-solver`; cite Martin, Wiley & Marfurt 2006 and Aminzadeh, Brac & Kunz 1997).

## Installation

A CUDA GPU is required (`impl='c'`, the compiled path of sweep). Marmousi runs need 30–40 GB of GPU memory,
Overthrust 10–18 GB, the lens model under 4 GB.

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

`sweep-solver` ships prebuilt CUDA cores, so no `nvcc` or build step is needed; the pinned `torch==2.9.1` is
the CUDA 12.8 wheel (driver ≥ 570). Tested on Python 3.12, sweep-solver 0.3.6, torch 2.9.1+cu128,
RTX 6000 Ada 48 GB.

## Running

```bash
cd notebooks
jupyter lab                    # open a notebook, run all cells
```

or headless, which is how the shipped outputs and `logs/` were produced:

```bash
cd notebooks
for nb in conventional_fwi gaussian_fwi gaussian_adaptive_fwi siren_fwi hash_encoding_fwi compare; do
  jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 $nb.ipynb
done
```

Each method notebook runs its method over the nine scenarios (about 45 min per notebook on the GPU above:
lens 2.5 min, Overthrust 3–4 min, Marmousi 7 min per scenario) and caches every inversion under
`results/<scenario>_<method>.npz`; a re-run only re-plots. (The wall times in the notebooks' summary tables were partly measured while other
jobs shared the GPU; the lens hash-encoding run, for example, took 8.7 min there against 2.3 min alone.) The cache key is the configuration (`gsfwi.signature`),
not the solver version: delete `results/*.npz` after upgrading sweep. `SMOKE = True` in the config cell gives a
30-iteration check (it overwrites the cache of the full run). `compare.ipynb` reads whatever caches exist and
draws the convergence matrix, the final models and `figures/summary_table.md`.

The notebook outputs in this repository: the lens scenario was recomputed from scratch when the notebooks were
executed (bit-identical to the original runs for every method except the adaptive Gaussians, which match the
original run up to iteration 50 and then drift slightly, 204 vs 206 m/s at the end); the Marmousi and Overthrust caches were imported from the
original experiment runs (`tools/import_results.py`), made with the development version of the same code, except
the two adaptive-Gaussian Overthrust constant-start runs, which were computed by the notebook.

## Expected results

Final model RMSE in m/s over the evaluation region (whole grid for the lens model, the invertible region
for Marmousi and Overthrust), with the shallow-middle RMSE (z < 0.6 x depth) in brackets. Bold = best.

| Scenario | Initial | Conventional FWI | Gaussian, fixed N | Gaussian, adaptive | SIREN | Hash encoding |
|---|---|---|---|---|---|---|
| Lens, smooth | 340 (169) | **163** (100) | 167 (**56**) | 204 (89) | 278 (91) | 195 (85) |
| Marmousi, smooth | 394 (247) | **196** (85) | 214 (98) | 258 (114) | 273 (135) | 199 (**84**) |
| Overthrust, smooth | 344 (359) | **174** (**178**) | 232 (211) | 289 (261) | 190 (184) | 199 (188) |
| Marmousi, linear | 481 (339) | 442 (199) | **310** (**101**) | 328 (111) | 374 (155) | 406 (148) |
| Overthrust, linear | 451 (481) | 262 (262) | **244** (**221**) | 306 (282) | 332 (329) | 262 (234) |
| Marmousi, constant | 919 (833) | 610 (214) | **414** (**142**) | 415 (155) | 665 (205) | 576 (280) |
| Overthrust, constant | 1051 (938) | 1054 (911) | 290 (208) | 306 (247) ³ | 492 (390) | **211** (**143**) |
| Overthrust, constant, low-cut 2 Hz | 1051 (938) | 1015 (901) | 570 (**290**) | **547** (314) ³ | 932 (450) ¹ | 817 (690) |
| Marmousi, constant, low-cut 2 Hz | 919 (833) | 776 (531) | 852 (**346**) | 875 (536) | 1013 (395) ¹ ² | **725** (446) |

¹ ifwi-pub's 6 x 128 SIREN. ² lr = 1, the setting of the multi-seed study; the global-RMSE pick (lr 0.3,
849) barely moves the model (data misfit > 1). ³ Computed by the notebook with the smooth-start
hyper-parameters; these two runs were not part of the learning-rate sweep.

Per-method learning rates and Gaussian counts are in `gsfwi.HP`. The lens-model timing on the RTX 6000 Ada:
sweep forward + adjoint of 16 shots 213 ms per iteration; rendering + backward 0.2 ms (grid), 5 / 21 / 42 ms
(N = 400 / 1600 / 3200 Gaussians, dense), 1.4 ms (SIREN).

![Overthrust, constant starting model](docs/overthrust_const_models.png)

*Overthrust from a constant starting model (Ricker bands 1 → 2 → 3 → 5 Hz): grid FWI cycle-skips from the
surface at every learning rate; the Gaussians and the hash encoding recover the folds, faults and the 3 km
high-velocity layer, the hash encoding most cleanly; the Gaussians leave vertical streaks in the basement.*

![Marmousi, linear-gradient starting model](docs/marmousi_linear_models.png)

*Marmousi from a laterally invariant linear-gradient start (2 → 3 → 6 Hz): grid FWI and the hash encoding
cycle-skip in the shallow left part; the Gaussians keep the most complete structure.*

![Overthrust, data low-cut at 2 Hz](docs/overthrust_const_fc2_models.png)

*Overthrust, constant start, data genuinely low-cut at 2 Hz: only the Gaussians recover the upper 2.5 km.*

### What the comparison shows

1. **From a smooth start, conventional FWI is still the most accurate**, and hash encoding is the strongest INR
   (Marmousi: tie with the grid, best shallow RMSE). The Gaussians tie with the grid on the lens model with 1/3 of
   the parameters, and lose on Marmousi and Overthrust, mainly in the poorly illuminated deep high-velocity
   regions, where they degenerate into isolated blobs and vertical streaks.
2. **The worse the starting model, the better the Gaussians do relative to the grid and to SIREN.** From the
   linear-gradient start they are best on both models (the grid and the hash encoding cycle-skip in the shallow
   left part of Marmousi); from the constant start with 1 Hz Ricker bands, grid FWI fails on Overthrust at every
   learning rate (Gaussians 290, hash encoding 211), and the Gaussians are best on Marmousi (414 vs 610).
   Without the 1 Hz band every method fails.
3. **With genuinely low-cut data the advantage shrinks.** At f_cut = 2 Hz only the Gaussians recover the upper
   2.5 km of Overthrust (fixed N 570, adaptive 547, vs 1015 for the grid, 817 hash, 932 SIREN); on Marmousi no
   method succeeds. At
   3–4 Hz every method cycle-skips (runs not included here).
4. **Stability.** The Gaussians change little between neighbouring learning rates and, in a 3-seed check on
   the low-cut data (not included here), between seeds (±10–30 m/s), whereas the hash encoding can go from best
   to failed one learning-rate step away (Overthrust constant start: lr 0.3 / 1 / 3 / 10 → 759 / 257 / 211 /
   1107) and the SIREN's global RMSE varies by ±150–300 between seeds. The Gaussians also drift least with a
   longer budget and have the lowest shallow high-wavenumber error.
5. **Adaptive density control does not beat a fixed N**, with one exception in global RMSE: Overthrust with
   low-cut data (547 vs 570), where its shallow part is worse (314 vs 290).

## Relation to Gauss-FWI (arXiv 2611.34441)

Yang, Liu, Fang, Zhang and Feng, *Full-waveform inversion with adaptive anisotropic Gaussian primitives*
([arXiv 2611.34441](https://arxiv.org/abs/2611.34441), v1, 25 Nov 2026), appeared while this code was being
prepared. It uses the same representation (`v = v0 + s Σ a_k g_k`, six parameters per anisotropic Gaussian,
amplitudes initialized at zero). The implementations and the evaluations differ as follows:

| | Gauss-FWI (arXiv 2611.34441) | This repository |
|---|---|---|
| Code | no code release stated | full code, one notebook per method, command-line runner, cached results |
| Wave solver | Deepwave, 4th-order space | sweep, 8th-order space, compiled CUDA kernels |
| Initial dictionary | 682 isotropic Gaussians on 5 dyadic levels | N Gaussians on a regular lattice (fixed N), or a smaller lattice grown by density control |
| Density control | every 200 updates the top 25 % by accumulated gradient energy each get 4 zero-amplitude children (parent kept), up to 4096 | every 25 iterations split along the major axis or clone by mean position gradient, up to `N_max` |
| Pruning | none (listed as future work) | Gaussians with \|a\| < 8 m/s are removed |
| Rendering | dense, O(KN); tiled rendering listed as future work | tiled, 4σ cut-off (~50x faster than dense at N = 4800) |
| Grid-based baseline | grid without and with multiscale | grid FWI with the same multiscale schedule, optimizer and budget as every other method |
| Implicit-network baseline | one coordinate network (986,113 weights, architecture not given) | SIREN 3 x 128, SIREN 6 x 128 and the multiresolution hash encoding, both from the published ifwi-pub code |
| Hyper-parameters | one shared setting | learning rate (and N) swept per method and scenario, so no method is handicapped by a poor step size |
| Models | 225 x 92 @ 20 m sections (4.5 x 1.8 km) of Marmousi and Overthrust, BP 2004 salt | full-width Marmousi (17 x 3.5 km) and Overthrust (20 x 4.65 km), plus a lens model |
| Starting models | Overthrust: network output, linear, uniform; BP: smoothed, linear | smooth, linear gradient and constant, on both Marmousi and Overthrust |
| Missing low frequencies | high-pass below 8 Hz on 15 Hz Ricker data; cycle skipping judged from first-arrival times | data low-cut at f_cut with ≥ 46 dB attenuation in every band, verified on long-record spectra |

The two studies do not agree on everything. In Gauss-FWI the Gaussians beat every baseline in every test.
Here, with a multiscale grid baseline and per-method learning rates, conventional FWI remains the most accurate
from a smooth starting model, and the Gaussians pull ahead as the starting model gets worse. Our split/clone
density control also does not beat a fixed N, whereas the field-preserving refinement of Gauss-FWI is the largest
gain in its ablation (Marmousi 254.5 → 143.6 m/s). The grids, acquisitions and frequency bands differ, so the RMSE
values of the two studies cannot be compared directly.

## License

Released under the MIT License. See [`LICENSE`](LICENSE). `src/ifwi_sweep.py` is ifwi-pub's file under
the same license; sweep-solver is MIT as well.

## Citation

If this code is useful in your research, please cite this repository (see [`CITATION.cff`](CITATION.cff))
and the wave solver it runs on:

* S. Wang and T. Alkhalifah, *SWEEP: A Unified Solver Framework for Differentiable Wave Physics*.
  arXiv [2604.14189](https://arxiv.org/abs/2604.14189)

The hash-encoding and SIREN baselines are those of ifwi-pub; if you use them, please also cite
S. Wang, M. Ravasi and T. Alkhalifah, *Multiresolution hash encoding for high resolution implicit full
waveform inversion*, EAGE 2025, DOI [10.3997/2214-4609.202510109](https://doi.org/10.3997/2214-4609.202510109).
