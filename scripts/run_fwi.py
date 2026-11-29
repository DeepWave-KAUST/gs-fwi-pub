"""Run one method on one scenario from the command line (same code and cache as the notebooks).

    python scripts/run_fwi.py --model overthrust --init linear --method gs
    python scripts/run_fwi.py --model marmousi --init const --lowcut 2 --method hash --lr 0.3
    python scripts/run_fwi.py --model lens --method gsad --N 200 --N_max 1200 --g_rel 1

Without --lr / --N / --N_max / --g_rel the selected hyper-parameters of ``gsfwi.HP`` are used. The result is
cached as results/<scenario>_<method>.npz (pass --tag to keep a variant next to it) and the model, ellipse
and curve figures go to figures/. Marmousi needs 30-40 GB of GPU memory.
"""
import argparse
import os
import sys

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", os.environ["PYTORCH_ALLOC_CONF"])   # older name, still read by torch 2.9
import matplotlib  # noqa: E402
matplotlib.use("Agg")

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
import gsfwi as G  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="lens", choices=["lens", "marmousi", "overthrust"])
    ap.add_argument("--init", default="smooth", choices=["smooth", "linear", "const"])
    ap.add_argument("--lowcut", type=float, default=0.0, help="f_cut in Hz for genuinely low-cut data (0 = Ricker per band)")
    ap.add_argument("--method", required=True, choices=list(G.METHODS))
    ap.add_argument("--lr", type=float)
    ap.add_argument("--N", type=int, help="number of Gaussians (gs) / initial number (gsad)")
    ap.add_argument("--N_max", type=int, help="gsad: maximum number of Gaussians")
    ap.add_argument("--g_rel", type=float, help="gsad: densification threshold, x the mean position gradient")
    ap.add_argument("--iters", type=int, default=600)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--noise", type=float, default=0.0, help="white noise, x the RMS of each shot gather")
    ap.add_argument("--tag", default="", help="suffix of the cache file name")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    P = G.setup(a.model, a.init, lowcut=a.lowcut, device=a.device)
    hp = G.hyper(a.model, a.init, a.method, a.lowcut)
    for k in ("lr", "N", "N_max", "g_rel"):
        if getattr(a, k) is not None:
            hp[k] = getattr(a, k)
    name = f"{P.name}_{a.method}" + (f"_{a.tag}" if a.tag else "")
    print(f"{name}: {G.LABEL[a.method]}, {hp}, schedule {G.stage_label(dict(stages=P.stages, lowcut=P.lowcut))}")

    def _run():
        data = G.make_data(P, noise=a.noise)
        return G.run_fwi(P, data, a.method, iters=a.iters, seed=a.seed, **hp)

    out = G.run_cached(os.path.join(ROOT, "results", name + ".npz"), _run,
                       G.signature(P, a.method, hp, iters=a.iters, seed=a.seed, noise=a.noise))
    figs = os.path.join(ROOT, "figures")
    os.makedirs(figs, exist_ok=True)
    G.plot_models([out], save=os.path.join(figs, f"{name}_models.png"))
    if "gauss" in out:
        G.plot_ellipses(out, save=os.path.join(figs, f"{name}_ellipses.png"))
    G.plot_curves([out], save=os.path.join(figs, f"{name}_curves.png"))
    m = G.metrics(out)
    print(f"final RMSE {m['all']:.1f} m/s (shallow {m['shallow']:.1f}, deep {m['deep']:.1f}); "
          f"{out['hist']['nparams'][-1]} parameters; figures in {os.path.abspath(figs)}")


if __name__ == "__main__":
    main()
