"""Import the original experiment runs into the notebooks' cache format (authors' tool).

The notebooks cache every inversion under ``results/<scenario>_<method>.npz`` and re-run it only when
the configuration signature changes. This script converts the runs behind the paper's tables, produced
by the development script that ``src/gsfwi.py`` was ported from, into that format, so ``compare.ipynb``
can be drawn without re-running everything. It needs the original result tree and is not required to
run the notebooks: delete ``results/*.npz`` and run the method notebooks to recompute from scratch.

    python tools/import_results.py /path/to/original/results
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import gsfwi as G  # noqa: E402

if len(sys.argv) < 2 and "GSFWI_ORIGINAL_RESULTS" not in os.environ:
    sys.exit("usage: python tools/import_results.py /path/to/original/results  (or set GSFWI_ORIGINAL_RESULTS)")
SRC = sys.argv[1] if len(sys.argv) > 1 else os.environ["GSFWI_ORIGINAL_RESULTS"]
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")

# scenario -> (original directory, {method: tag})
RUNS = {
    ("lens", "smooth", 0.0): ("lrsweep", dict(pixel="pixel_lr16", gs="gs_lr2_N1600", gsad="gsad_lr2_N200_g1",
                                              siren="siren_lr3", hash="hash_lr3")),
    ("marmousi", "smooth", 0.0): ("marmousi", dict(pixel="pixel_lr8", gs="gs_lr0.5_N2400", gsad="gsad_lr2_N600_max3600",
                                                   siren="siren_lr3", hash="hash_lr3")),
    ("overthrust", "smooth", 0.0): ("overthrust", dict(pixel="pixel_lr1", gs="gs_lr1_N2000", gsad="gsad_lr1_N250_max1500",
                                                       siren="siren_lr10", hash="hash_lr0.3")),
    ("marmousi", "linear", 0.0): ("marmousi/linear", dict(pixel="pixel_lr8", gs="gs_lr2_N2400", gsad="gsad_lr4_N600_max3600",
                                                          siren="siren_lr10", hash="hash_lr3")),
    ("overthrust", "linear", 0.0): ("overthrust/linear", dict(pixel="pixel_lr2", gs="gs_lr1_N2000", gsad="gsad_lr0.5_N250_max1500",
                                                              siren="siren_lr3", hash="hash_lr0.3")),
    ("marmousi", "const", 0.0): ("marmousi/const", dict(pixel="pixel_lr8_s1236", gs="gs_lr1_N2400", gsad="gsad_lr2_N600_max3600",
                                                        siren="siren_lr1", hash="hash_lr0.3")),
    ("overthrust", "const", 0.0): ("overthrust/const", dict(pixel="pixel_lr0.5_s1235", gs="gs_lr1_N2000",
                                                            siren="siren_lr3", hash="hash_lr3")),
    ("overthrust", "const", 2.0): ("overthrust/const_lowcut", dict(pixel="pixel_lr1_fc2", gs="gs_lr1_N2000_fc2",
                                                                   hash="hash_lr3_fc2", sirenpub="sirenpub_lr1_fc2")),
    ("marmousi", "const", 2.0): ("marmousi/const_lowcut", dict(pixel="pixel_lr4_fc2", gs="gs_lr1_N2400_fc2", gsad="gsad_lr2_N600_fc2",
                                                               hash="hash_lr1_fc2", sirenpub="sirenpub_lr1_fc2")),
}


def main():
    os.makedirs(OUT, exist_ok=True)
    n = 0
    for (model, init, lowcut), (d, tags) in RUNS.items():
        P = G.setup(model, init, lowcut=lowcut, build_solver=False)   # default schedule, mask and signature only
        for method, tag in tags.items():
            src = os.path.join(SRC, d, tag + ".npz")
            z = np.load(src, allow_pickle=True)
            old = json.loads(str(z["args"]))
            hist = json.loads(str(z["hist"]))
            assert old["method"] == method and old.get("model", "lens") == model and old.get("init", "smooth") == init
            assert float(old.get("lowcut", 0.0)) == lowcut and old["iters"] == 600 and old.get("seed", 0) == 0
            stages = [(float(f), float(p)) for f, p in (x.split(":") for x in old["stages"].split(","))] if old.get("stages") else P.stages
            assert stages == P.stages, (src, stages, P.stages)
            hp = G.hyper(model, init, method, lowcut)
            assert hp["lr"] == old["lr"], (src, hp, old["lr"])
            if method in ("gs", "gsad"):
                assert hp["N"] == old["N"], (src, hp, old["N"])
            if method == "gsad":
                assert hp["N_max"] == old["N_max"] and hp["g_rel"] == old["g_rel"], (src, hp, old)
            cfg = dict(model=model, init=init, lowcut=lowcut, stages=P.stages, method=method, lr=old["lr"], iters=600,
                       N=old["N"], N_max=old["N_max"], g_rel=old["g_rel"], geo_lr=old.get("geo_lr", 1.0), seed=0,
                       dens_every=old["dens_every"], dens_until=old["dens_until"], dens_frac=old["dens_frac"],
                       prune_from=old["prune_from"], a_min=old["a_min"], s_split=old["s_split"])
            out = {k: z[k] for k in z.files if k not in ("hist", "events", "args")}
            out.update(hist=hist, events=json.loads(str(z["events"])), args=cfg)
            if "mask" not in out:
                out["mask"] = P.mask
            if "dh" not in out:
                out["dh"] = P.dh
            dst = os.path.join(OUT, f"{G.scenario_name(model, init, lowcut)}_{method}.npz")
            G.save_result(dst, out, G.signature(P, method, hp))
            n += 1
            print(f"{src} -> {dst}  rmse {hist['rmse'][-1]:.1f}")
    print(f"imported {n} runs")


if __name__ == "__main__":
    main()
