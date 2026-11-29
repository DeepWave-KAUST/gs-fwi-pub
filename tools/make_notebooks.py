"""Generate the notebooks in ``notebooks/`` (one per method, plus the comparison notebook).

The notebooks are plain data; this script only keeps the five method notebooks consistent. Run it after
changing the shared cells, then execute the notebooks (see README, "Running").

    python tools/make_notebooks.py
"""
import os

import nbformat as nbf

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
NB = os.path.join(ROOT, "notebooks")

SCENARIOS = [("lens", "smooth", 0.0), ("marmousi", "smooth", 0.0), ("overthrust", "smooth", 0.0),
             ("marmousi", "linear", 0.0), ("overthrust", "linear", 0.0),
             ("marmousi", "const", 0.0), ("overthrust", "const", 0.0),
             ("overthrust", "const", 2.0), ("marmousi", "const", 2.0)]

# notebook file -> (method, title, description)
NOTEBOOKS = {
    "conventional_fwi.ipynb": ("pixel", "Conventional FWI (grid velocity)", """
The baseline: the velocity perturbation is the finite-difference grid itself, optimized directly with Adam
(lr = 1 in `gsfwi.run_fwi` is about 10 m/s per step). Every other notebook replaces this grid by a
parameterization and keeps everything else (data, schedule, optimizer, budget) identical."""),
    "gaussian_fwi.ipynb": ("gs", "FWI with anisotropic Gaussian primitives (fixed N)", """
The velocity perturbation is a sum of **N anisotropic 2-D Gaussians**,

$$v(\\mathbf{x}) = v_\\mathrm{init}(\\mathbf{x}) + m(\\mathbf{x})\\sum_{k=1}^{N} a_k \\exp\\!\\big(-\\tfrac12 (\\mathbf{x}-\\boldsymbol\\mu_k)^\\top \\Sigma_k^{-1} (\\mathbf{x}-\\boldsymbol\\mu_k)\\big),
\\qquad \\Sigma_k = R(\\theta_k)\\,\\mathrm{diag}(s_{1k}^2, s_{2k}^2)\\,R(\\theta_k)^\\top ,$$

six parameters per Gaussian (centre $\\mu_z, \\mu_x$, log-scales $\\log s_1, \\log s_2$, rotation $\\theta$,
amplitude $a$). The Gaussians start on a regular grid, isotropic, with $a = 0$; $N$ is fixed. At each
iteration they are rendered onto the FD grid (tiled rendering with a $4\\sigma$ cut-off on the dataset
models), the grid goes through the wave solver, and the gradient flows back to the six parameters by autograd.
$m(\\mathbf{x})$ is the inversion mask shared by all methods (water column / fixed top rows)."""),
    "gaussian_adaptive_fwi.ipynb": ("gsad", "FWI with anisotropic Gaussian primitives (adaptive density control)", """
Same representation as [`gaussian_fwi.ipynb`](gaussian_fwi.ipynb), but the number of Gaussians is
**adapted during the inversion** (3DGS / GaussianImage style): every 25 iterations, Gaussians whose mean
position gradient exceeds `g_rel` x the average are densified (at most 25 % per round, up to `N_max`):
split along the major axis if the largest scale is above 3 cells, cloned (with jitter, amplitude halved on
both copies) otherwise. Gaussians with $|a| < 8$ m/s are pruned, Gaussians centred in the fixed top rows are
not densified. New Gaussians get fresh Adam moments. Density control runs during the first 75 % of the
iterations. It starts from a smaller $N$ than the fixed-N run and ends at a comparable or larger one."""),
    "gaussian_refine_fwi.ipynb": ("gsref", "FWI with anisotropic Gaussian primitives (Gauss-FWI dictionary and refinement)", """
Same representation as [`gaussian_fwi.ipynb`](gaussian_fwi.ipynb), with the initial dictionary and the
refinement rule of **Gauss-FWI** (Yang et al., [arXiv 2611.34441](https://arxiv.org/abs/2611.34441)), run
under this repository's protocol so that only the density control differs:

* **dyadic initialization**: level $l = 0..4$ holds $2^l$ rows x $\\mathrm{round}(2^l \\cdot \\text{aspect})$
  columns of isotropic Gaussians over the invertible region (the paper's $2^l \\times 2^{l+1}$ is aspect 2,
  682 Gaussians); 706 / 1900 / 1494 Gaussians on the lens model / Marmousi / Overthrust;
* **refinement** every 4 % of the iterations (the paper's every 200 of 5000 updates): Gaussians are scored by
  $S_k = \\sum_x g_k(x) E(x)$, with $E$ the squared velocity gradient accumulated since the previous event; of
  the top 25 % by score, those not refined before and whose halved scales stay $\\geq 1.5$ cells are refined;
  a refined parent is **kept** and gets **four zero-amplitude children** with half its scales, centred at
  $\\mu \\pm s_j/2$ along its principal axes, so the velocity model is unchanged by a refinement; at most 4096
  Gaussians; scales limited to [1.5, 150] cells as in the paper.

Not taken over: the paper's optimizer (AdamW with its per-group rates; here Adam with the same column scaling
and learning-rate sweep as every Gaussian run) and its vertical-scale cap $\\sigma_z \\leq 160$ m, which is
tied to its 20 m grid."""),
    "siren_fwi.ipynb": ("siren", "Implicit FWI with a SIREN (coordinate network)", """
The velocity perturbation is a **SIREN** evaluated on the grid coordinates (implicit FWI). Two
networks are used, as in the comparison: our small 3 x 128 SIREN ($\\omega_0 = 30$, output x 1000 m/s,
coordinates in $[-1, 1]$) for the Ricker-multiscale scenarios, and for the low-cut scenarios the
6 x 128 SIREN baseline of [ifwi-pub](https://github.com/DeepWave-KAUST/ifwi-pub) (bias-free,
$\\omega_0 = 30$, output x 370 m/s, coordinates in $[0, 1]^2$), run through ifwi-pub's own code
(`src/ifwi_sweep.py`). `METHOD_OF` below says which one each scenario uses; change it to run both
everywhere."""),
    "hash_encoding_fwi.ipynb": ("hash", "Implicit FWI with multiresolution hash encoding", """
The velocity perturbation is the **hash-encoded coordinate network** of ifwi-pub (paper Table 2 of
*Accelerating high resolution implicit full waveform inversion*): a 4-level Instant-NGP hash grid (1 feature
per level, table size $2^{18}$, resolution 64 -> 256, coordinates in $[0, 1]^2$) followed by a
1-hidden-layer bias-free SIREN (128 wide, $\\omega_0 = 30$), output x 3700 m/s; 123,832 parameters whatever
the grid size. The network code is ifwi-pub's `src/ifwi_sweep.py`, vendored unchanged; only the optimizer
protocol differs from the ifwi-pub notebooks (all shots every iteration, cosine decay, same budget as every
other method here)."""),
}

COMMON_INTRO = """
Part of **gs-fwi-pub**: the same inversion protocol is applied to six parameterizations of the velocity
model (grid, Gaussians fixed-N / adaptive, SIREN, hash encoding), see the [README](../README.md).
This notebook runs **one** method over the scenarios listed in the configuration cell:

| model | starting model | observed data | multiscale schedule |
|---|---|---|---|
| lens (synthetic, 120 x 240 @ 12.5 m) | smooth (sigma = 225 m) | Ricker per band | 4 -> 8 Hz |
| Marmousi (140 x 680 @ 25 m) | smooth (sigma = 300 m) / linear gradient / constant | Ricker per band | 3 -> 6 / 2 -> 3 -> 6 / 1 -> 2 -> 3 -> 6 Hz |
| Overthrust (93 x 400 @ 50 m) | smooth / linear / constant | Ricker per band | 3 -> 5 / 2 -> 3 -> 5 / 1 -> 2 -> 3 -> 5 Hz |
| Marmousi, Overthrust | constant | **low-cut at 2 Hz** (zero-phase Butterworth, >= 46 dB) | low-pass 3.5 -> 5 Hz -> full band |

Protocol shared by every method: Adam, 600 iterations, cosine decay of the learning rate to 0.1x, all shots
every iteration, loss $\\|d - d_\\mathrm{obs}\\|^2 / \\|d_\\mathrm{obs}\\|^2$, learning rate (and $N$) selected per
method and scenario by a sweep on the final model RMSE (`gsfwi.HP`). Results are cached in `../results/`
and re-used on the next run (`[cache] loaded ...`); delete the cache to recompute. The config cell ships
with `SMOKE = False` (the full 600-iteration runs); `SMOKE = True` is a quick 30-iteration check.
"""

CONFIG = '''import os
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")   # Marmousi needs 30-40 GB; avoids fragmentation OOM on a 48 GB GPU
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", os.environ["PYTORCH_ALLOC_CONF"])   # older name, still read by torch 2.9

METHOD = {method!r}{method_of}
# (model, starting model, f_cut in Hz; 0 = each band re-models the observed data with its own Ricker)
SCENARIOS = {scenarios}
SMOKE = False                                                   # True = quick check; False = the full run
ITERS = int(os.environ.get("GSFWI_ITERS", "0")) or (30 if SMOKE else 600)
SEED = 0
'''

SETUP = '''import sys, time
import numpy as np, torch, matplotlib.pyplot as plt
sys.path.insert(0, os.path.abspath("../src"))
import gsfwi as G

dev = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", dev, torch.cuda.get_device_name(0) if dev == "cuda" else "", "| sweep", __import__("sweep").__version__)
os.makedirs("../results", exist_ok=True); os.makedirs("../figures", exist_ok=True)
RESULTS = {}


def method_of(model, init, lowcut):
    return METHOD_OF(model, init, lowcut) if "METHOD_OF" in globals() else METHOD


def run_scenario(model, init, lowcut):
    """Set up the scenario, generate the observed data, run (or load) the inversion of this notebook's method."""
    method = method_of(model, init, lowcut)
    P = G.setup(model, init, lowcut=lowcut, device=dev)
    hp = G.hyper(model, init, method, lowcut)
    name = G.scenario_name(model, init, lowcut)
    print(f"=== {name}: {G.LABEL[method]}, {hp}, schedule {G.stage_label(dict(stages=P.stages, lowcut=lowcut))}")

    def _run():
        t0 = time.time()
        data = G.make_data(P)
        print(f"observed data for {len(P.stages)} bands generated in {time.time() - t0:.1f} s")
        out = G.run_fwi(P, data, method, iters=ITERS, seed=SEED, **hp)
        data.free()
        return out

    out = G.run_cached(f"../results/{name}_{method}.npz", _run, G.signature(P, method, hp, iters=ITERS, seed=SEED))
    RESULTS[name] = out
    torch.cuda.empty_cache()
    return out


def show(out):
    name = G.scenario_name(out["args"]["model"], out["args"]["init"], out["args"]["lowcut"])
    m = out["args"]["method"]
    G.plot_models([out], save=f"../figures/{name}_{m}_models.png"); plt.show()
    if "gauss" in out:
        G.plot_ellipses(out, save=f"../figures/{name}_{m}_ellipses.png"); plt.show()
    G.plot_curves([out], save=f"../figures/{name}_{m}_curves.png"); plt.show()
    mt = G.metrics(out)
    print(f"{name} / {G.result_label(out)}: RMSE {mt['all']:.1f} m/s (shallow {mt['shallow']:.1f}, deep {mt['deep']:.1f}, "
          f"shallow high-k {mt['hf']:.1f}); {out['hist']['nparams'][-1]} parameters; wall {float(out['wall']) / 60:.1f} min")
'''

SCENARIO_CELL = 'out = run_scenario({model!r}, {init!r}, {lowcut!r})\nshow(out)'

SUMMARY = '''table = {name: {out["args"]["method"]: out} for name, out in RESULTS.items()}
order = [G.scenario_name(*s) for s in SCENARIOS]
md = G.metrics_table(table, order)
print(md)
with open(f"../figures/summary_{METHOD}.md", "w") as f:
    f.write(md + "\\n")
'''

SIREN_METHOD_OF = '''
# which SIREN each scenario uses: our 3x128 SIREN, or the 6x128 ifwi-pub SIREN baseline for the low-cut data
METHOD_OF = lambda model, init, lowcut: "sirenpub" if lowcut > 0 else "siren"'''

SCENARIO_TITLE = {
    ("lens", "smooth", 0.0): "Lens model, smooth start",
    ("marmousi", "smooth", 0.0): "Marmousi, smooth start",
    ("overthrust", "smooth", 0.0): "Overthrust, smooth start",
    ("marmousi", "linear", 0.0): "Marmousi, linear-gradient start",
    ("overthrust", "linear", 0.0): "Overthrust, linear-gradient start",
    ("marmousi", "const", 0.0): "Marmousi, constant start (Ricker bands down to 1 Hz)",
    ("overthrust", "const", 0.0): "Overthrust, constant start (Ricker bands down to 1 Hz)",
    ("overthrust", "const", 2.0): "Overthrust, constant start, data low-cut at 2 Hz",
    ("marmousi", "const", 2.0): "Marmousi, constant start, data low-cut at 2 Hz",
}


def method_notebook(fname, method, title, desc):
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = dict(display_name="Python 3", language="python", name="python3")
    cells = [nbf.v4.new_markdown_cell(f"# {title}\n{desc}\n{COMMON_INTRO}"),
             nbf.v4.new_markdown_cell("## Configuration"),
             nbf.v4.new_code_cell(CONFIG.format(method=method, scenarios=repr(SCENARIOS).replace("), (", "),\n             ("),
                                                method_of=SIREN_METHOD_OF if method == "siren" else "")),
             nbf.v4.new_code_cell(SETUP)]
    for s in SCENARIOS:
        cells.append(nbf.v4.new_markdown_cell(f"## {SCENARIO_TITLE[s]}"))
        cells.append(nbf.v4.new_code_cell(SCENARIO_CELL.format(model=s[0], init=s[1], lowcut=s[2])))
    cells.append(nbf.v4.new_markdown_cell("## Summary\n\nFinal RMSE over the evaluation region (whole grid for the lens model, "
                                          "the invertible region for the dataset models), the shallow-middle / deep split "
                                          "(z < / >= 0.6 x depth) and the shallow high-wavenumber error (speckle)."))
    cells.append(nbf.v4.new_code_cell(SUMMARY))
    nb.cells = cells
    nbf.write(nb, os.path.join(NB, fname))


COMPARE_INTRO = """# Comparison of the six parameterizations

Collects the cached results of the five method notebooks (`../results/*.npz`) and draws

1. the **convergence matrix**: one row per scenario, relative data misfit (left) and model RMSE (right)
   against iteration, one line per method (dotted verticals: band changes; dashed: the starting model's RMSE);
2. the final models of every scenario side by side;
3. the summary table (final RMSE, shallow / deep split, parameter count, wall time).

Run the method notebooks first; a scenario or method without a cache file is skipped.
"""

COMPARE_CONFIG = '''import os, sys, glob
import numpy as np, matplotlib.pyplot as plt
sys.path.insert(0, os.path.abspath("../src"))
import gsfwi as G

SCENARIOS = {scenarios}
TITLES = {titles}
ORDER = [G.scenario_name(*s) for s in SCENARIOS]
NAMES = {{G.scenario_name(*s): t for s, t in TITLES.items()}}
os.makedirs("../figures", exist_ok=True)
'''

COMPARE_LOAD = '''table = {}
for path in sorted(glob.glob("../results/*.npz")):
    r = G.load_result(path)
    a = r["args"]
    name = G.scenario_name(a["model"], a["init"], a["lowcut"])
    table.setdefault(name, {})[a["method"]] = r
for name in ORDER:
    print(f"{name:28s}", "  ".join(f"{G.LABEL[m]}: {G.metrics(r)['all']:.0f}" for m, r in table.get(name, {}).items()))
missing = [n for n in ORDER if n not in table]
print("missing scenarios:", missing or "none")
'''

COMPARE_MATRIX = '''fig = G.plot_matrix(table, ORDER, save="../figures/convergence_matrix.png", scenario_titles=NAMES)
plt.show()
'''

COMPARE_MODELS = '''for name in ORDER:
    if name not in table:
        continue
    runs = [table[name][m] for m in G.METHODS if m in table[name]]
    G.plot_models(runs, ncol=2, save=f"../figures/{name}_models.png", title=NAMES.get(name, name))
    plt.show()
'''

COMPARE_TABLE = '''md = G.metrics_table(table, ORDER)
print(md)
with open("../figures/summary_table.md", "w") as f:
    f.write(md + "\\n")
'''

COMPARE_NOTES = """## Reading the matrix

* The RMSE curves of the dataset models are over the **whole grid**, including the water column / fixed
  top rows, so they sit slightly below the table's values (evaluated over the invertible region only).
* A low data misfit with a high RMSE is a velocity-depth trade-off (constant-start Marmousi: all methods
  fit the data while the deep part is wrong); a flat RMSE near the dashed line is a run that barely moved
  the model. The global RMSE favours "fewer updates": a deep part made worse costs more than a shallow part
  made better, so judge the low-cut rows together with the shallow RMSE in the table and the model figures.
* Learning rates are the per-method optimum of a sweep on the final RMSE (an oracle choice made the same way
  for every method, `gsfwi.HP`); all runs are single-seed.
"""


def compare_notebook():
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = dict(display_name="Python 3", language="python", name="python3")
    titles = "{\n    " + ",\n    ".join(f"{s!r}: {t!r}" for s, t in SCENARIO_TITLE.items()) + ",\n}"
    nb.cells = [nbf.v4.new_markdown_cell(COMPARE_INTRO),
                nbf.v4.new_code_cell(COMPARE_CONFIG.format(scenarios=repr(SCENARIOS).replace("), (", "),\n             ("), titles=titles)),
                nbf.v4.new_markdown_cell("## Load the cached results"),
                nbf.v4.new_code_cell(COMPARE_LOAD),
                nbf.v4.new_markdown_cell("## Convergence matrix: data misfit and model RMSE per scenario"),
                nbf.v4.new_code_cell(COMPARE_MATRIX),
                nbf.v4.new_markdown_cell("## Final models"),
                nbf.v4.new_code_cell(COMPARE_MODELS),
                nbf.v4.new_markdown_cell("## Summary table"),
                nbf.v4.new_code_cell(COMPARE_TABLE),
                nbf.v4.new_markdown_cell(COMPARE_NOTES)]
    nbf.write(nb, os.path.join(NB, "compare.ipynb"))


if __name__ == "__main__":
    import sys
    # python tools/make_notebooks.py                     -> all notebooks (overwrites executed outputs)
    # python tools/make_notebooks.py gaussian_refine_fwi -> only the named ones
    only = set(a.removesuffix(".ipynb") for a in sys.argv[1:])
    os.makedirs(NB, exist_ok=True)
    for fname, (method, title, desc) in NOTEBOOKS.items():
        if only and fname.removesuffix(".ipynb") not in only:
            continue
        method_notebook(fname, method, title, desc)
        print("wrote", fname)
    if not only or "compare" in only:
        compare_notebook()
        print("wrote compare.ipynb")
