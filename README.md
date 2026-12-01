# gs-fwi-pub

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24708297.svg)](https://doi.org/10.5281/zenodo.24708297)

Full-waveform inversion with **anisotropic Gaussian primitives**, compared under one protocol with
**conventional grid FWI**, **SIREN** and **hash-encoded** implicit FWI on a lens model, Marmousi and Overthrust.
Modelling runs on the [sweep](https://github.com/DeepWave-KAUST/sweep) wave solver; the hash encoding and the
6 x 128 SIREN are the published [ifwi-pub](https://github.com/DeepWave-KAUST/ifwi-pub) code
(`src/ifwi_sweep.py`, vendored unchanged).

![Convergence matrix](docs/convergence_matrix.png)

*Data misfit (left) and model RMSE (right) against iteration for every scenario and method.*

## Notebooks

One notebook per method, each running the same nine scenarios:

| Notebook | Method | Parameters (lens / Marmousi / Overthrust) |
|---|---|---|
| [`conventional_fwi`](notebooks/conventional_fwi.ipynb) | grid FWI | 28,800 / 95,200 / 37,200 |
| [`gaussian_fwi`](notebooks/gaussian_fwi.ipynb) | **Gaussians, fixed N** | 9,576 / 14,364 / 11,970 |
| [`gaussian_adaptive_fwi`](notebooks/gaussian_adaptive_fwi.ipynb) | Gaussians, split/clone densification and pruning | up to 7,200 / 21,600 / 9,000 |
| [`gaussian_refine_fwi`](notebooks/gaussian_refine_fwi.ipynb) | Gaussians, dyadic dictionary and refinement of Gauss-FWI | up to 24,576 |
| [`siren_fwi`](notebooks/siren_fwi.ipynb) | SIREN 3 x 128 (ifwi-pub 6 x 128 on the low-cut data) | 33,537 (98,688) |
| [`hash_encoding_fwi`](notebooks/hash_encoding_fwi.ipynb) | multiresolution hash encoding (ifwi-pub) | 123,832 |
| [`compare`](notebooks/compare.ipynb) | convergence matrix, final models, summary table | |

## Quick start

```bash
pip install -r requirements.txt
python examples/quickstart.py                                   # Gaussians vs. grid FWI, lens model, ~5 min
python scripts/run_fwi.py --model overthrust --init linear --method gs   # any method x scenario
```

A CUDA GPU is required: under 4 GB for the lens model, 10–18 GB for Overthrust, 30–40 GB for Marmousi.
`sweep-solver` ships prebuilt CUDA cores, so there is no build step. Tested with Python 3.12, sweep-solver 0.3.6,
torch 2.9.1+cu128 on an RTX 6000 Ada. No data files are needed: the lens model is generated in code, Marmousi and
Overthrust come from `sweep.datasets` (cite Martin, Wiley & Marfurt 2006 and Aminzadeh, Brac & Kunz 1997).

## Method

`v(x) = v_init(x) + m(x) · dv(x)`, where `m` masks the water column or the acquisition rows, and `dv` is

* **grid** (`pixel`): the finite-difference grid itself;
* **Gaussians** (`gs`): `Σ_k a_k exp(−½ (x−μ_k)ᵀ Σ_k⁻¹ (x−μ_k))`, six parameters each (centre, two log-scales,
  rotation, amplitude), started isotropic on a lattice with `a = 0`, rendered by tiles with a 4σ cut-off
  (~50x faster than dense rendering at N = 4800);
* **adaptive Gaussians** (`gsad`): every 25 iterations the Gaussians with the largest position gradient are split
  along the major axis or cloned, and those with |a| < 8 m/s are pruned;
* **Gauss-FWI refinement** (`gsref`): isotropic Gaussians on 5 dyadic levels; every 4 % of the iterations the top
  25 % by gradient energy under their footprint keep the parent and get four zero-amplitude half-scale children,
  so the model does not change; up to 4096 Gaussians;
* **SIREN** (`siren` 3 x 128, `sirenpub` ifwi-pub 6 x 128) and **hash encoding** (`hash`, ifwi-pub).

**Protocol, the same for every method:** Adam, 600 iterations, cosine learning-rate decay to 0.1x, all shots,
loss `‖d − d_obs‖² / ‖d_obs‖²`, multiscale bands. The learning rate (and N) is picked per method and scenario by a
sweep on the final RMSE (`gsfwi.HP`); one seed.

| | Lens | Marmousi | Overthrust |
|---|---|---|---|
| grid | 120 x 240 @ 12.5 m | 140 x 680 @ 25 m | 93 x 400 @ 50 m |
| starting models | smooth | smooth, linear, constant | smooth, linear, constant |
| Ricker bands | 4 → 8 Hz | from 3 / 2 / 1 Hz to 6 Hz | from 3 / 2 / 1 Hz to 5 Hz |

The two low-cut scenarios start from the constant model with data whose energy below 2 Hz is at least 46 dB under
each band's peak. Acquisition, bands and the low-cut filter are in [`docs/details.md`](docs/details.md).

## Results

Final model RMSE in m/s, shallow part (z < 0.6 x depth) in brackets, bold = best.

| Scenario | Initial | Grid FWI | Gaussian, fixed N | Gaussian, adaptive | Gaussian, Gauss-FWI refinement | SIREN | Hash encoding |
|---|---|---|---|---|---|---|---|
| Lens, smooth | 340 (169) | 163 (100) | 167 (**56**) | 204 (89) | **160** (57) | 278 (91) | 195 (85) |
| Marmousi, smooth | 394 (247) | **196** (85) | 214 (98) | 258 (114) | 240 (112) | 273 (135) | 199 (**84**) |
| Overthrust, smooth | 344 (359) | **174** (**178**) | 232 (211) | 289 (261) | 221 (216) | 190 (184) | 199 (188) |
| Marmousi, linear | 481 (339) | 442 (199) | **310** (**101**) | 328 (111) | 371 (123) | 374 (155) | 406 (148) |
| Overthrust, linear | 451 (481) | 262 (262) | **244** (**221**) | 306 (282) | 260 (253) | 332 (329) | 262 (234) |
| Marmousi, constant | 919 (833) | 610 (214) | 414 (**142**) | 415 (155) | **388** (143) | 665 (205) | 576 (280) |
| Overthrust, constant | 1051 (938) | 1054 (911) | 290 (208) | 306 (247) ² | 280 (220) | 492 (390) | **211** (**143**) |
| Overthrust, constant, low-cut 2 Hz | 1051 (938) | 1015 (901) | 570 (**290**) | 547 (314) ² | **494** (364) | 932 (450) ¹ | 817 (690) |
| Marmousi, constant, low-cut 2 Hz | 919 (833) | 776 (531) | 852 (346) ³ | 875 (536) | **691** (**333**) ³ | 1013 (395) ¹ ³ | 725 (446) |

¹ ifwi-pub 6 x 128 SIREN. ² Smooth-start hyper-parameters, not swept. ³ Smaller learning rates lower the global
RMSE here only by moving the model less, with a worse shallow part; the table keeps the learning rate with the
better shallow RMSE ([details](docs/details.md#learning-rate-choices)).

1. **Smooth start:** grid FWI is the most accurate on Marmousi and Overthrust, and the hash encoding is the
   strongest implicit network. The Gaussians lose mainly in the poorly illuminated deep high-velocity zones, where
   they leave blobs and vertical streaks. On the lens model the Gauss-FWI refinement is best (160 vs 163).
2. **Poor start:** the worse the starting model, the better the Gaussians do. They are best on both models from the
   linear start and on Marmousi from the constant start (388 vs 610 for the grid); on Overthrust from the constant
   start grid FWI fails at every learning rate and the hash encoding is best (211).
3. **Low-cut data:** at 2 Hz only the Gaussians recover the upper 2.5 km of Overthrust (494–570 vs 1015 for the
   grid); no method recovers Marmousi below about 1.8 km. At 3–4 Hz every method cycle-skips.
4. **Robustness:** fixed-N Gaussians change little between neighbouring learning rates, whereas the hash encoding
   can go from best to failed in one step (Overthrust constant start, lr 1 / 3 / 10: 257 / 211 / 1107). The
   Gauss-FWI refinement has a narrower learning-rate window than a fixed N.
5. **Density control:** the Gauss-FWI refinement beats our split/clone densification in 8 of 9 scenarios and a
   fixed N in 6 of 9.

![Overthrust, constant starting model](docs/overthrust_const_models.png)

*Overthrust, constant start: grid FWI cycle-skips; the Gaussians and the hash encoding (cleanest) recover the folds,
faults and the 3 km high-velocity layer.*

![Marmousi, linear-gradient starting model](docs/marmousi_linear_models.png)

*Marmousi, linear start: grid FWI and the hash encoding cycle-skip in the shallow left part.*

![Overthrust, data low-cut at 2 Hz](docs/overthrust_const_fc2_models.png)

*Overthrust, constant start, data low-cut at 2 Hz: only the Gaussians recover the upper 2.5 km.*

## Relation to Gauss-FWI (arXiv 2611.34441)

Yang et al., *Full-waveform inversion with adaptive anisotropic Gaussian primitives*
([arXiv 2611.34441](https://arxiv.org/abs/2611.34441), 25 Nov 2026), appeared while this code was being prepared
and uses the same representation. The differences:

| | Gauss-FWI | This repository |
|---|---|---|
| Code | not released | full code, one notebook per method, cached results |
| Solver | Deepwave, 4th order in space | sweep, 8th order in space, CUDA kernels |
| Density control | dyadic refinement | the same rule (`gsref`), split/clone (`gsad`) and fixed N, side by side |
| Pruning | future work | \|a\| < 8 m/s |
| Rendering | dense; tiled rendering is future work | tiled, 4σ cut-off |
| Baselines | grid with and without multiscale, one coordinate network | multiscale grid, two SIRENs, hash encoding (ifwi-pub code) |
| Learning rate | one shared setting | swept per method and scenario |
| Models | 4.5 x 1.8 km sections of Marmousi and Overthrust, BP 2004 | full-width Marmousi and Overthrust from three starts, lens |
| Low frequencies | high-pass below 8 Hz on 15 Hz data | low-cut ≥ 46 dB, checked on long-record spectra |

In Gauss-FWI the Gaussians beat every baseline. Here, with a multiscale grid baseline and tuned learning rates,
grid FWI stays best from a smooth start and the Gaussians take over as the start gets worse. Both studies find the
refinement to be the better density control. Grids, acquisitions and bands differ, so their RMSE values cannot be
compared directly.

## Running

```bash
cd notebooks
for nb in conventional_fwi gaussian_fwi gaussian_adaptive_fwi gaussian_refine_fwi siren_fwi hash_encoding_fwi compare; do
  jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 $nb.ipynb
done
```

A method notebook takes about 45 min and caches every run in `results/<scenario>_<method>.npz`; a re-run only
re-plots. The cache key is the configuration, not the solver version, so delete `results/*.npz` after upgrading
sweep. `SMOKE = True` in the config cell gives a 30-iteration check. Gaussian runs on Marmousi and Overthrust
reproduce to ±1–2 m/s because the tiled renderer accumulates with atomic GPU adds; all other runs are bit-exact.
Where the shipped outputs come from is in [`docs/details.md`](docs/details.md#provenance-of-the-shipped-outputs).

```
src/gsfwi.py            models, data, the parameterizations, FWI loop, caching, metrics, plots
src/ifwi_sweep.py       ifwi-pub's hash encoding and SIREN (vendored, unchanged)
notebooks/              six method notebooks + compare.ipynb
scripts/run_fwi.py      one method on one scenario from the command line
examples/quickstart.py  Gaussians vs. grid FWI on the lens model
tools/                  notebook generator; importer for the original runs (authors only)
results/, figures/      caches and figures written by the notebooks (gitignored); summary tables
```

## License

MIT, see [`LICENSE`](LICENSE). `src/ifwi_sweep.py` is ifwi-pub's file under the same license; sweep-solver is
MIT as well.

## Citation

Please cite this repository, archived on Zenodo as DOI [10.5281/zenodo.24708297](https://doi.org/10.5281/zenodo.24708297)
(all versions; [`CITATION.cff`](CITATION.cff)), and the wave solver:
S. Wang and T. Alkhalifah, *SWEEP: A Unified Solver Framework for Differentiable Wave Physics*,
arXiv [2604.14189](https://arxiv.org/abs/2604.14189).
If you use the hash-encoding or SIREN baselines, please also cite S. Wang, M. Ravasi and T. Alkhalifah,
*Multiresolution hash encoding for high resolution implicit full waveform inversion*, EAGE 2025,
DOI [10.3997/2214-4609.202510109](https://doi.org/10.3997/2214-4609.202510109).
