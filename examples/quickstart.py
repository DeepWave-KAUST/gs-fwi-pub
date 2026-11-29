"""Quick start: Gaussian-primitive FWI vs. conventional FWI on the small lens model (~5 min on one GPU).

    python examples/quickstart.py            # full 600 iterations per method
    python examples/quickstart.py --iters 60 # a one-minute check

Writes figures/quickstart_models.png, figures/quickstart_ellipses.png and figures/quickstart_curves.png.
Expected final RMSE with the full budget: initial 340, conventional FWI 163, Gaussians (N = 1600) 167 m/s.
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
import gsfwi as G  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=600)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    figs = os.path.join(ROOT, "figures")
    os.makedirs(figs, exist_ok=True)

    P = G.setup("lens", "smooth", device=a.device)          # 120 x 240 @ 12.5 m, 16 shots, Ricker 4 -> 8 Hz
    data = G.make_data(P)
    runs = []
    for method in ("pixel", "gs"):
        hp = G.hyper("lens", "smooth", method)               # pixel: lr 16; gs: lr 2, N = 1600
        runs.append(G.run_fwi(P, data, method, iters=a.iters, log_every=100, **hp))

    G.plot_models(runs, save=os.path.join(figs, "quickstart_models.png"))
    G.plot_ellipses(runs[1], save=os.path.join(figs, "quickstart_ellipses.png"))
    G.plot_curves(runs, save=os.path.join(figs, "quickstart_curves.png"))
    print(G.metrics_table({P.name: {r["args"]["method"]: r for r in runs}}))
    print("figures written to", os.path.abspath(figs))


if __name__ == "__main__":
    main()
