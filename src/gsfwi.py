"""gsfwi.py -- FWI with 2-D anisotropic Gaussian primitives, and its baselines, on the sweep solver.

The velocity model is the starting model plus a masked perturbation,

    v(x) = v_init(x) + m(x) * dv(x),

and ``dv`` is one of six parameterizations (``METHODS``):

    pixel     dv is the finite-difference grid itself            (conventional FWI)
    gs        dv = sum_k a_k exp(-1/2 (x-mu_k)^T Sigma_k^-1 (x-mu_k)), N fixed
    gsad      same, with 3DGS-style densification (split / clone) and pruning
    gsref     same, with the dictionary and refinement of Gauss-FWI (arXiv 2611.34441): dyadic multilevel
              initialization, parents kept and refined into 4 zero-amplitude children (field-preserving)
    siren     dv = SIREN(x, z), 3 x 128, omega_0 = 30                 (INR baseline)
    hash      dv = SIREN(multiresolution hash encoding(x, z))         (INR baseline, ifwi-pub code)
    sirenpub  dv = SIREN(x, z), 6 x 128, the ifwi-pub SIREN baseline  (INR baseline, ifwi-pub code)

Every Gaussian has 6 parameters (mu_z, mu_x, log s1, log s2, theta, a). At each iteration the
Gaussians are rendered onto the FD grid, the grid goes through sweep's acoustic solver, and the
gradient flows back to the Gaussian parameters by autograd.

Three models (``setup(model=...)``): a synthetic lens model (120 x 240 @ 12.5 m), Marmousi
(sweep's bundled 2-D demo, block-averaged to 25 m, 140 x 680) and Overthrust (block-averaged to
50 m, 93 x 400). Three starting models (``init=``): ``smooth`` (Gaussian-smoothed truth),
``linear`` (one linear fit of the depth trend) and ``const`` (one constant). ``lowcut=f_cut``
switches the observed data to a genuinely low-cut version (zero-phase Butterworth, >= 46 dB
below f_cut in every multiscale band).

The only external dependency is sweep's differentiable wave solver. The hash encoding and the
6 x 128 SIREN come from ``ifwi_sweep.py`` (vendored unchanged from
https://github.com/DeepWave-KAUST/ifwi-pub, MIT).
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from dataclasses import dataclass

import numpy as np
import torch
from scipy.ndimage import binary_dilation, gaussian_filter
from scipy.signal import butter, sosfiltfilt
from torch.utils.checkpoint import checkpoint

from sweep.equations import Acoustic
from sweep.propagator.torch import PropTorch
from sweep.signal import ricker

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ifwi_sweep  # noqa: E402  (vendored from ifwi-pub: MultiResHashGrid, Siren, VelocityNet, SEED)

METHODS = ("pixel", "gs", "gsad", "gsref", "siren", "hash", "sirenpub")
LABEL = dict(pixel="Conventional FWI", gs="Gaussian (fixed N)", gsad="Gaussian (adaptive)",
             gsref="Gaussian (Gauss-FWI refinement)",
             siren="SIREN 3x128", hash="Hash encoding (ifwi-pub)", sirenpub="SIREN 6x128 (ifwi-pub)")
COLOR = dict(pixel="C0", gs="C3", gsad="C1", gsref="C8", siren="C2", hash="C4", sirenpub="C5")

# ---------------------------------------------------------------- default schedules and hyper-parameters
# Multiscale schedule: (Ricker peak frequency in Hz, fraction of the iterations), low to high.
DEFAULT_STAGES = {
    ("lens", "smooth"): [(4.0, 0.45), (8.0, 0.55)],
    ("marmousi", "smooth"): [(3.0, 0.45), (6.0, 0.55)],
    ("overthrust", "smooth"): [(3.0, 0.45), (5.0, 0.55)],
    ("marmousi", "linear"): [(2.0, 0.3), (3.0, 0.3), (6.0, 0.4)],
    ("overthrust", "linear"): [(2.0, 0.3), (3.0, 0.3), (5.0, 0.4)],
    ("marmousi", "const"): [(1.0, 0.25), (2.0, 0.25), (3.0, 0.25), (6.0, 0.25)],
    ("overthrust", "const"): [(1.0, 0.25), (2.0, 0.25), (3.0, 0.25), (5.0, 0.25)],
    # the lens model was only studied from the smooth start; these two follow the same pattern
    ("lens", "linear"): [(2.0, 0.3), (4.0, 0.3), (8.0, 0.4)],
    ("lens", "const"): [(1.0, 0.25), (2.0, 0.25), (4.0, 0.25), (8.0, 0.25)],
}

# Learning rates (and Gaussian counts) selected per method and scenario by a learning-rate sweep on
# the final model RMSE (an oracle choice, applied identically to every method). ``lr`` is in the
# units of ``run_fwi``: pixel lr=1 is ~10 m/s per step, Gaussian lr=1 is the ``GaussField.COL``
# step, network lr=1 is Adam 1e-4. Entries marked ``swept=False`` were not swept.
HP = {
    ("lens", "smooth"): dict(pixel=dict(lr=16), gs=dict(lr=2, N=1600),
                             gsad=dict(lr=2, N=200, N_max=1200, g_rel=1.0),
                             siren=dict(lr=3), hash=dict(lr=3), sirenpub=dict(lr=1, swept=False)),
    ("marmousi", "smooth"): dict(pixel=dict(lr=8), gs=dict(lr=0.5, N=2400),
                                 gsad=dict(lr=2, N=600, N_max=3600, g_rel=1.0),
                                 siren=dict(lr=3), hash=dict(lr=3), sirenpub=dict(lr=1, swept=False)),
    ("overthrust", "smooth"): dict(pixel=dict(lr=1), gs=dict(lr=1, N=2000),
                                   gsad=dict(lr=1, N=250, N_max=1500, g_rel=1.0),
                                   siren=dict(lr=10), hash=dict(lr=0.3), sirenpub=dict(lr=1, swept=False)),
    ("marmousi", "linear"): dict(pixel=dict(lr=8), gs=dict(lr=2, N=2400),
                                 gsad=dict(lr=4, N=600, N_max=3600, g_rel=1.0),
                                 siren=dict(lr=10), hash=dict(lr=3), sirenpub=dict(lr=1, swept=False)),
    ("overthrust", "linear"): dict(pixel=dict(lr=2), gs=dict(lr=1, N=2000),
                                   gsad=dict(lr=0.5, N=250, N_max=1500, g_rel=1.0),
                                   siren=dict(lr=3), hash=dict(lr=0.3), sirenpub=dict(lr=1, swept=False)),
    ("marmousi", "const"): dict(pixel=dict(lr=8), gs=dict(lr=1, N=2400),
                                gsad=dict(lr=2, N=600, N_max=3600, g_rel=1.0),
                                siren=dict(lr=1), hash=dict(lr=0.3), sirenpub=dict(lr=1, swept=False)),
    ("overthrust", "const"): dict(pixel=dict(lr=0.5), gs=dict(lr=1, N=2000),
                                  gsad=dict(lr=1, N=250, N_max=1500, g_rel=1.0, swept=False),
                                  siren=dict(lr=3), hash=dict(lr=3), sirenpub=dict(lr=1, swept=False)),
    # low-cut data (init = const). For the Marmousi 6x128 SIREN the global-RMSE pick is lr 0.3, a run
    # that barely moves the model (data misfit > 1); lr 1 is the one used in the multi-seed study.
    ("marmousi", "lowcut"): dict(pixel=dict(lr=4), gs=dict(lr=1, N=2400),
                                 gsad=dict(lr=2, N=600, N_max=3600, g_rel=1.0),
                                 hash=dict(lr=1), sirenpub=dict(lr=1), siren=dict(lr=3, swept=False)),
    ("overthrust", "lowcut"): dict(pixel=dict(lr=1), gs=dict(lr=1, N=2000),
                                   gsad=dict(lr=1, N=250, N_max=1500, g_rel=1.0, swept=False),
                                   hash=dict(lr=3), sirenpub=dict(lr=1), siren=dict(lr=3, swept=False)),
}
# Gauss-FWI refinement (gsref): dyadic initialization (5 levels), at most 4096 Gaussians as in the paper;
# the learning rate is swept like every other method (0.0625-2). Marmousi low-cut uses 0.125, not the global-RMSE
# minimum 0.0625, which moves the model less and has the worse shallow part (docs/details.md, "Learning-rate choices").
GSREF_LR = {("lens", "smooth"): 1.0, ("marmousi", "smooth"): 0.25, ("overthrust", "smooth"): 0.125,
            ("marmousi", "linear"): 0.5, ("overthrust", "linear"): 0.25, ("marmousi", "const"): 0.25,
            ("overthrust", "const"): 0.5, ("marmousi", "lowcut"): 0.125, ("overthrust", "lowcut"): 0.5}
for _key, _d in HP.items():
    _d["gsref"] = dict(lr=GSREF_LR.get(_key, 1.0), levels=5, k_max=4096, swept=_key in GSREF_LR)
# the lens model was only run from the smooth start; reuse its hyper-parameters for the other starts
for _k in ("linear", "const", "lowcut"):
    HP[("lens", _k)] = {m: dict(v, swept=False) for m, v in HP[("lens", "smooth")].items()}

# Densification / pruning defaults (``gsad``), see GaussField.densify_and_prune
DENS = dict(dens_every=25, dens_until=0.75, dens_frac=0.25, prune_from=50, a_min=8.0, s_split=3.0)


def hyper(model, init, method, lowcut=0.0):
    """Default hyper-parameters of ``method`` for a scenario (a copy; ``swept`` is informational)."""
    key = (model, "lowcut" if lowcut > 0 else init)
    hp = dict(HP[key][method])
    hp.pop("swept", None)
    return hp


def scenario_name(model, init, lowcut=0.0):
    return f"{model}_{init}" + (f"_fc{lowcut:g}" if lowcut > 0 else "")


# ---------------------------------------------------------------- models, acquisition, solver
def _block_mean(v, k):
    nz, nx = (v.shape[0] // k) * k, (v.shape[1] // k) * k
    return v[:nz, :nx].reshape(nz // k, k, nx // k, k).mean(axis=(1, 3))


def lens_model(nz=120, nx=240, dh=12.5):
    """Synthetic lens model: 5 dipping layers (1800-3600 m/s), a 65-degree normal fault (throw 120 m)
    and a dipping high-velocity lens (4200 m/s, 600 m x 300 m)."""
    z = np.arange(nz)[:, None] * dh
    x = np.arange(nx)[None, :] * dh
    tops = [0, 250, 480, 700, 950, 1200]
    vels = [1800, 2100, 2450, 2800, 3200, 3600]
    dip = 0.08
    xf0, fault_dip, throw = 1200.0, math.radians(65), 120.0
    hanging = x > xf0 + z / math.tan(fault_dip)          # hanging wall (right of the fault) moves down
    zz = z - np.where(hanging, throw, 0.0)
    v = np.full((nz, nx), vels[0], np.float32)
    for t, vv in zip(tops[1:], vels[1:]):
        v = np.where(zz >= t + dip * x, vv, v)
    xc, zc, a, b, ang = 2250.0, 620.0, 380.0, 150.0, math.radians(-12)
    u = (x - xc) * math.cos(ang) + (z - zc) * math.sin(ang)
    w = -(x - xc) * math.sin(ang) + (z - zc) * math.cos(ang)
    v = np.where((u / a) ** 2 + (w / b) ** 2 <= 1.0, 4200.0, v)
    return v.astype(np.float32)


@dataclass
class Problem:
    """Grid, acquisition, true/starting model, inversion mask, multiscale schedule and solver."""
    model: str
    init: str
    nz: int
    nx: int
    dh: float
    dt: float
    nt: int
    nshot: int
    stages: list
    top_mask: int
    free_surface: bool
    smooth_m: float
    vclamp: tuple
    src_z: int
    rec_z: int
    lowcut: float
    base_f: float
    vt: np.ndarray
    v0: np.ndarray
    mask: np.ndarray
    src: np.ndarray
    rec: np.ndarray
    device: str
    solver: object

    @property
    def name(self):
        return scenario_name(self.model, self.init, self.lowcut)

    @property
    def shape(self):
        return (self.nz, self.nx)

    def tensors(self):
        d = self.device
        return (torch.from_numpy(self.vt).to(d), torch.from_numpy(self.v0).to(d),
                torch.from_numpy(self.mask).to(d))

    def inv_region(self):
        """Where the RMSE is evaluated: the whole grid for the lens model, the invertible region
        (no water, no fixed top rows) for the dataset models."""
        return np.ones(self.vt.shape, bool) if self.model == "lens" else self.mask > 0


def setup(model="lens", init="smooth", stages=None, lowcut=0.0, base_f=None, device="cuda", build_solver=True):
    """Build a Problem. ``stages`` overrides the default multiscale schedule, as a list of
    (frequency, fraction) pairs; with ``lowcut`` > 0 the frequency is the low-pass upper limit of
    the band (0 = full band) instead of a Ricker peak frequency. ``build_solver=False`` skips the
    solver (grid, models and schedule only)."""
    if model == "lens":
        nz, nx, dh, dt, nt = 120, 240, 12.5, 1.0e-3, 2000
        vt = lens_model(nz, nx, dh)
        nshot, free_surface, smooth_m, vclamp, src_z, rec_z, top_mask = 16, False, 225.0, (1400.0, 5000.0), 2, 2, 4
        mask = np.ones_like(vt)
        mask[:top_mask] = 0
    elif model == "marmousi":
        from sweep import datasets
        v12 = datasets.load("marmousi")["vp"].astype(np.float32)      # 281 x 1361 @ 12.5 m
        water12 = v12 == 1500.0
        vt = _block_mean(v12, 2).astype(np.float32)                   # 140 x 680 @ 25 m
        water = _block_mean(water12.astype(np.float32), 2) == 1.0     # all four sub-cells are water
        water = np.cumprod(water, axis=0).astype(bool)                # keep only water connected to the top
        vt[water] = 1500.0
        nz, nx = vt.shape
        dh, dt, nt = 25.0, 2.0e-3, 2000                               # 4 s
        nshot, free_surface, smooth_m, vclamp, src_z, rec_z = 24, True, 300.0, (1000.0, 5500.0), 2, 2
        mask = (~water).astype(np.float32)
        top_mask = int(np.argmax(mask.any(axis=1)))                   # shallowest seabed row
    elif model == "overthrust":
        from sweep import datasets
        v25 = datasets.load("overthrust")["vp"].astype(np.float32)    # 187 x 801 @ 25 m
        vt = _block_mean(v25, 2).astype(np.float32)                   # 93 x 400 @ 50 m
        nz, nx = vt.shape
        dh, dt, nt = 50.0, 3.0e-3, 1500                               # 4.5 s
        nshot, free_surface, smooth_m, vclamp, src_z, rec_z, top_mask = 20, True, 300.0, (2000.0, 6500.0), 1, 1, 2
        mask = np.ones_like(vt)
        mask[:top_mask] = 0
    else:
        raise ValueError(model)
    base_f = base_f or dict(lens=8.0, marmousi=6.0, overthrust=5.0)[model]
    if stages is None:
        if lowcut > 0:
            stages = [(1.75 * lowcut, 0.3), (2.5 * lowcut, 0.3), (0.0, 0.4)]
        else:
            stages = DEFAULT_STAGES[(model, init)]
    stages = [(float(f), float(p)) for f, p in stages]

    # starting model
    if init == "smooth":
        v0 = gaussian_filter(vt, sigma=smooth_m / dh, mode="nearest").astype(np.float32)
        if model == "marmousi":
            v0 = np.where(mask > 0, v0, vt)
    elif init == "linear":
        # one linear fit of the depth trend, laterally invariant, no layering;
        # Marmousi: fit vp against depth below the seabed, water fixed at 1500
        z = np.arange(nz, dtype=np.float64) * dh
        if model == "marmousi":
            sb = np.argmax(mask > 0, axis=0)
            dz = (np.arange(nz)[:, None] - sb[None, :]) * dh
            sel = mask > 0
            b, a = np.polyfit(dz[sel], vt[sel].astype(np.float64), 1)
            v0 = np.where(sel, a + b * dz, vt)
        else:
            b, a = np.polyfit(z, vt.mean(1).astype(np.float64), 1)
            v0 = np.broadcast_to((a + b * z)[:, None], (nz, nx))
    elif init == "const":
        sel = mask > 0
        v0 = np.where(sel, float(vt[sel].mean()), vt)
    else:
        raise ValueError(init)
    v0 = np.ascontiguousarray(v0, dtype=np.float32)

    src = np.stack([np.linspace(4, nx - 5, nshot).round().astype(int), np.full(nshot, src_z)], 1)
    rx = np.arange(0, nx, 2)
    rec = np.repeat(np.stack([rx, np.full_like(rx, rec_z)], 1)[None], nshot, 0)
    solver = None
    if build_solver:
        eq = Acoustic(spatial_order=8, device=device)
        solver = PropTorch(eq, shape=(nz, nx), dh=dh, dt=dt, dev=device, use_ckpt=False, free_surface=free_surface)
    return Problem(model, init, nz, nx, dh, dt, nt, nshot, stages, top_mask, free_surface, smooth_m, vclamp,
                   src_z, rec_z, float(lowcut), float(base_f), vt, v0, mask.astype(np.float32),
                   src.astype(np.int64), rec.astype(np.int64), device, solver)


# ---------------------------------------------------------------- wavelets and observed data
LOWCUT_DELAY = 1.0   # delay of the broadband wavelet (s): room for the precursor of the zero-phase filter
BW_ORDER = 8         # Butterworth order; sosfiltfilt runs it forward and backward (16th order, zero phase)


def ricker_wavelet(P, f):
    t = np.arange(P.nt) * P.dt
    return ricker(t - 1.2 / f, f=f).astype(np.float32)


def _sos(P, kind, fc):
    return butter(BW_ORDER, fc, btype=kind, fs=1.0 / P.dt, output="sos")


def zp_filter(x, sos_list, axis):
    for sos in sos_list:
        x = sosfiltfilt(sos, x, axis=axis)
    return x


def _base_wavelet_long(P, f):
    """Broadband Ricker on the extended axis [-nt, nt), delayed by LOWCUT_DELAY; filtered, then cut at t >= 0."""
    t = np.arange(-P.nt, P.nt) * P.dt
    return ricker(t - LOWCUT_DELAY, f=f).astype(np.float64)


def amp_spec(x, dt, axis=-1, nfft=16384):
    return np.fft.rfftfreq(nfft, dt), np.abs(np.fft.rfft(x, n=nfft, axis=axis))


def design_lowcut(P, f_cut, lps=(0.0,), atten_db=46.0):
    """Smallest high-pass corner fc such that, for every band (high-pass + that band's low-pass), the
    filtered wavelet's amplitude spectrum in (0, f_cut] is at least ``atten_db`` below the band's own
    peak. 46 dB = the required 40 dB plus a 6 dB margin for data-vs-wavelet spectral differences."""
    wl = _base_wavelet_long(P, P.base_f)
    lp_sos = [[_sos(P, "lowpass", f)] if f > 0 else [] for f in lps]
    lo, hi = f_cut, 4.0 * f_cut

    def ok(fc):
        for extra in lp_sos:
            f, X = amp_spec(zp_filter(wl, [_sos(P, "highpass", fc)] + extra, -1), P.dt)
            band = (f > 0) & (f <= f_cut)
            if 20 * np.log10(X[band].max() / X.max()) > -atten_db:
                return False
        return True

    for _ in range(40):
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if ok(mid) else (mid, hi)
    return hi


def lowcut_wavelet(P, sos_list):
    return zp_filter(_base_wavelet_long(P, P.base_f), sos_list, -1)[P.nt:].astype(np.float32)


@dataclass
class Data:
    wavelets: list      # one source wavelet per multiscale band
    dobs: list          # observed data per band (torch, on the device)
    norms: list         # ||d_obs||^2 per band (within the loss time window)
    tw: object = None   # loss time window (lowcut only)
    info: dict = None   # lowcut diagnostics (corner frequency, spectra, consistency checks)

    def free(self):
        self.dobs = []
        torch.cuda.empty_cache()


def make_data(P, noise=0.0, noise_seed=1234, verbose=True):
    """Observed data for every band. Default: each band re-models the data with that band's Ricker.
    With ``P.lowcut`` > 0: model once with the broadband Ricker, zero-phase high-pass at the designed
    corner, then low-pass per band; the same filters are applied to the modelling wavelet."""
    dev = P.device
    vt_t = torch.from_numpy(P.vt).to(dev)
    wavs, dobs, norms = [], [], []
    tw, info = None, None
    if P.lowcut > 0:
        nt, dt = P.nt, P.dt
        # taper the last 0.5 s before filtering; loss window cosine 1 -> 0 over T-1.0 .. T-0.5 s, zero after
        n5, n10 = int(round(0.5 / dt)), int(round(1.0 / dt))
        tap_np = np.ones(nt)
        tap_np[-n5:] = 0.5 * (1 + np.cos(np.linspace(0, np.pi, n5)))
        tw_np = np.ones(nt)
        tw_np[nt - n10:nt - n5] = 0.5 * (1 + np.cos(np.linspace(0, np.pi, n10 - n5)))
        tw_np[nt - n5:] = 0.0
        tw = torch.from_numpy(tw_np.astype(np.float32)).to(dev).view(1, nt, 1, 1)
        fc_hp = design_lowcut(P, P.lowcut, [f for f, _ in P.stages])
        w0 = lowcut_wavelet(P, [])
        with torch.no_grad():
            d_bb = P.solver(w0, P.src, P.rec, models=[vt_t]).double().cpu().numpy()   # (ns, nt, nr, 1)
        d_hp = zp_filter(d_bb * tap_np[None, :, None, None], [_sos(P, "highpass", fc_hp)], axis=1)
        # spectral check on 3x longer records (every 6th shot, cosine taper) to avoid the 4 s truncation leakage
        sub = slice(None, None, 6)

        def long_spec(sos):
            wl = zp_filter(np.concatenate([_base_wavelet_long(P, P.base_f), np.zeros(2 * nt)]), sos, -1)[nt:]
            with torch.no_grad():
                dl = np.concatenate([P.solver(wl.astype(np.float32), P.src[sub][k:k + 1], P.rec[sub][k:k + 1],
                                              models=[vt_t]).double().cpu().numpy()
                                     for k in range(len(P.src[sub]))], 0)
            torch.cuda.empty_cache()
            tap = np.ones(3 * nt)
            tap[-nt // 2:] = 0.5 * (1 + np.cos(np.linspace(0, np.pi, nt // 2)))
            return amp_spec(dl * tap[None, :, None, None], dt, axis=1, nfft=12 * nt)

        spec_f, Xbb = long_spec([])
        specs = [Xbb.mean(axis=(0, 2, 3))]
        for f_lp, _ in P.stages:
            specs.append(long_spec([_sos(P, "highpass", fc_hp)] + ([_sos(P, "lowpass", f_lp)] if f_lp > 0 else []))[1]
                         .mean(axis=(0, 2, 3)))
        for f_lp, _ in P.stages:
            sos = [_sos(P, "highpass", fc_hp)] + ([_sos(P, "lowpass", f_lp)] if f_lp > 0 else [])
            d_np = d_hp if f_lp <= 0 else zp_filter(d_hp, sos[1:], axis=1)
            wavs.append(lowcut_wavelet(P, sos))
            d = torch.from_numpy(d_np.astype(np.float32)).to(dev)
            dobs.append(d)
            norms.append((d * tw).pow(2).sum())
        twc = tw_np[None, :, None, None]
        chk = []
        for w_s, d_s in zip(wavs, dobs):   # filtered data vs. modelling with the filtered wavelet
            with torch.no_grad():
                d_chk = P.solver(w_s, P.src, P.rec, models=[vt_t]).double().cpu().numpy()
            chk.append(float(np.linalg.norm((d_chk - d_s.double().cpu().numpy()) * twc) / np.linalg.norm(d_chk * twc)))
        below = (spec_f > 0) & (spec_f <= P.lowcut)
        db_below = [float(20 * np.log10(S[below].max() / S.max())) for S in specs[1:]]
        keep = spec_f <= 3 * P.base_f
        info = dict(fc_hp=fc_hp, base_f=P.base_f, f_cut=P.lowcut, consistency=np.array(chk), time_window=tw_np,
                    db_below=np.array(db_below), spec_f=spec_f[keep], specs=np.stack(specs)[:, keep])
        if verbose:
            print(f"[{P.name}] low-cut f_cut = {P.lowcut:g} Hz: high-pass corner {fc_hp:.3f} Hz (zero phase), "
                  f"broadband Ricker {P.base_f:g} Hz; max amplitude below f_cut per band (rel. to band peak): "
                  f"{['%.1f dB' % x for x in db_below]}; filtered data vs filtered-wavelet modelling: "
                  f"{['%.2e' % c for c in chk]}")
    else:
        rng = np.random.default_rng(noise_seed)
        for f, _ in P.stages:
            w = ricker_wavelet(P, f)
            with torch.no_grad():
                d = P.solver(w, P.src, P.rec, models=[vt_t])
            if noise > 0:   # white noise, ``noise`` x the RMS of each shot gather
                rms = d.pow(2).mean(dim=tuple(range(1, d.ndim)), keepdim=True).sqrt()
                d = d + noise * rms * torch.from_numpy(rng.standard_normal(d.shape).astype(np.float32)).to(dev)
            wavs.append(w)
            dobs.append(d)
            norms.append(d.pow(2).sum())
    return Data(wavs, dobs, norms, tw, info)


# ---------------------------------------------------------------- parameterizations
class Adam:
    """Single-tensor Adam whose moments can be re-indexed when Gaussians are added or removed."""

    def __init__(self, p, lr, b1=0.9, b2=0.999, eps=1e-8):
        self.p, self.lr, self.b1, self.b2, self.eps = p, lr, b1, b2, eps
        self.m = torch.zeros_like(p)
        self.v = torch.zeros_like(p)
        self.t = torch.zeros(p.shape[0], device=p.device)

    @torch.no_grad()
    def step(self, lr_scale=1.0):
        g = self.p.grad
        self.t = self.t + 1   # per-row step count: a new Gaussian starts its bias correction at step 1
        self.m.mul_(self.b1).add_(g, alpha=1 - self.b1)
        self.v.mul_(self.b2).addcmul_(g, g, value=1 - self.b2)
        t = self.t.view(-1, *([1] * (g.ndim - 1)))
        mh = self.m / (1 - self.b1 ** t)
        vh = self.v / (1 - self.b2 ** t)
        self.p.sub_(self.lr * lr_scale * mh / (vh.sqrt() + self.eps))
        self.p.grad = None

    def reindex(self, new_p, keep_idx):
        """new_p = cat(p[keep_idx], new rows); the new rows start with zero moments and step count (as in 3DGS)."""
        n_new = new_p.shape[0] - keep_idx.numel()
        z = torch.zeros((n_new,) + self.m.shape[1:], device=self.m.device)
        self.m = torch.cat([self.m[keep_idx], z])
        self.v = torch.cat([self.v[keep_idx], z])
        self.t = torch.cat([self.t[keep_idx], torch.zeros(n_new, device=self.t.device)])
        self.p = new_p


class PixelField:
    """Conventional FWI: the perturbation is the grid itself."""

    def __init__(self, P):
        self.p = torch.zeros(P.nz, P.nx, device=P.device, requires_grad=True)

    def render(self):
        return self.p

    def nparams(self):
        return self.p.numel()


class GaussField:
    """N anisotropic 2-D Gaussians, 6 parameters each: mu_z, mu_x (grid units), log s1, log s2, theta, a (m/s).
    The raw parameters are multiplied column-wise by COL, so Adam with lr = 1 moves each by about COL per step."""
    COL = torch.tensor([0.25, 0.25, 0.02, 0.02, 0.02, 12.0])
    SMIN, SMAX = 0.6, 40.0   # scale limits in grid cells

    def __init__(self, P, N, s0=None, geo_lr=1.0, seed=0, layout="lattice", levels=5, smin=None, smax=None):
        dev = P.device
        self.P = P
        self.smin = self.SMIN if smin is None else smin   # scale limits in grid cells (Gauss-FWI: 1.5 / 150)
        self.smax = self.SMAX if smax is None else smax
        self.col = self.COL.to(dev).clone()
        self.col[:5] *= geo_lr   # step multiplier of the geometric parameters (mu, log s, theta)
        nz, nx, top = P.nz, P.nx, P.top_mask
        zg = torch.arange(nz, device=dev, dtype=torch.float32)
        xg = torch.arange(nx, device=dev, dtype=torch.float32)
        self.Z, self.X = torch.meshgrid(zg, xg, indexing="ij")
        self.mask = torch.from_numpy(P.mask).to(dev)
        if layout == "dyadic":
            self.p = (self._dyadic(levels).to(dev) / self.col).requires_grad_(True)
            self.refined = torch.zeros(self.N, dtype=torch.bool, device=dev)
            return
        nzg = max(1, int(round(math.sqrt(N * (nz - top) / nx))))
        nxg = max(1, int(round(N / nzg)))
        zc = torch.linspace(top + 0.5 * (nz - top) / nzg, nz - 0.5 * (nz - top) / nzg, nzg)
        xc = torch.linspace(0.5 * nx / nxg, nx - 0.5 * nx / nxg, nxg)
        Zc, Xc = torch.meshgrid(zc, xc, indexing="ij")
        n = Zc.numel()
        sp = s0 if s0 is not None else 0.6 * math.sqrt((nz - top) * nx / n)
        phys = torch.zeros(n, 6)
        phys[:, 0], phys[:, 1] = Zc.flatten(), Xc.flatten()
        phys[:, 2:4] = math.log(sp)
        if seed > 0:   # multi-seed runs: jitter the centres inside their cells, random theta (seed 0 = regular grid)
            g = torch.Generator().manual_seed(seed)
            phys[:, 0] += (torch.rand(n, generator=g) - 0.5) * (nz - top) / nzg
            phys[:, 1] += (torch.rand(n, generator=g) - 0.5) * nx / nxg
            phys[:, 4] = (torch.rand(n, generator=g) - 0.5) * math.pi
        self.p = (phys.to(dev) / self.col).requires_grad_(True)
        self.refined = torch.zeros(self.N, dtype=torch.bool, device=dev)

    def _dyadic(self, levels):
        """Gauss-FWI initial dictionary: level l holds 2^l rows x round(2^l * aspect) columns of isotropic
        Gaussians on a uniform lattice over the invertible region (aspect = width / invertible depth; the
        paper's 2^l x 2^(l+1) is aspect 2, 682 Gaussians for 5 levels). The paper does not state the initial
        scale; we use 0.6 x the lattice spacing of the level, as for the regular lattice."""
        nz, nx, top = self.P.nz, self.P.nx, self.P.top_mask
        aspect = nx / (nz - top)
        rows = []
        for l in range(levels):
            nzg, nxg = 2 ** l, max(1, int(round(2 ** l * aspect)))
            dz, dx = (nz - top) / nzg, nx / nxg
            zc = top + dz * (torch.arange(nzg) + 0.5)
            xc = dx * (torch.arange(nxg) + 0.5)
            Zc, Xc = torch.meshgrid(zc, xc, indexing="ij")
            ph = torch.zeros(Zc.numel(), 6)
            ph[:, 0], ph[:, 1] = Zc.flatten(), Xc.flatten()
            ph[:, 2:4] = math.log(min(self.smax, max(self.smin, 0.6 * math.sqrt(dz * dx))))
            rows.append(ph)
        return torch.cat(rows)

    def phys(self, p=None):
        q = (self.p if p is None else p) * self.col
        mu = q[:, :2]
        ls = q[:, 2:4].clamp(math.log(self.smin), math.log(self.smax))
        return mu, ls, q[:, 4], q[:, 5]

    def _chunk(self, mu, ls, th, a):
        dz = self.Z[None] - mu[:, 0, None, None]
        dx = self.X[None] - mu[:, 1, None, None]
        c, s = torch.cos(th)[:, None, None], torch.sin(th)[:, None, None]
        u = c * dx + s * dz
        w = -s * dx + c * dz
        e = (u / ls[:, 0, None, None].exp()) ** 2 + (w / ls[:, 1, None, None].exp()) ** 2
        return (a[:, None, None] * torch.exp(-0.5 * e)).sum(0)

    def render(self, chunk=256):
        """Dense rendering on the small lens model (kept for exact reproducibility), tiled otherwise."""
        if self.P.model != "lens":
            return self.render_tiled()
        return self.render_dense(chunk)

    def render_tiled(self, T=16, nsig=4.0):
        """Tiled rendering (as in GaussianImage): each Gaussian is evaluated only on the T x T tiles
        covered by its nsig * sigma_max bounding box. ~50x faster than dense at N = 4800, max difference 0.05 m/s."""
        nz, nx = self.P.nz, self.P.nx
        nTz, nTx = -(-nz // T), -(-nx // T)
        gid, flat, val = self._tile_eval(T, nsig, amplitude=True)
        out = torch.zeros(nTz * T * nTx * T, device=val.device).index_add(0, flat, val.reshape(-1))
        return out.reshape(nTz * T, nTx * T)[:nz, :nx]

    @torch.no_grad()
    def footprint_sum(self, E, T=16, nsig=4.0):
        """S_k = sum_x g_k(x) E(x) with g_k the unit-amplitude Gaussian (Gauss-FWI's refinement score, Eq. 6)."""
        nz, nx = self.P.nz, self.P.nx
        nTz, nTx = -(-nz // T), -(-nx // T)
        Ep = torch.zeros(nTz * T, nTx * T, device=E.device)
        Ep[:nz, :nx] = E
        gid, flat, val = self._tile_eval(T, nsig, amplitude=False)
        contrib = (val.reshape(gid.numel(), -1) * Ep.reshape(-1)[flat].reshape(gid.numel(), -1)).sum(1)
        return torch.zeros(self.N, device=E.device).index_add(0, gid, contrib)

    def _tile_eval(self, T, nsig, amplitude=True):
        """Per (Gaussian, tile) values on T x T tiles: returns the Gaussian index of each tile, the flat
        indices of its pixels in the padded grid, and the values (P, T, T), times a_k if ``amplitude``."""
        nz, nx = self.P.nz, self.P.nx
        mu, ls, th, a = self.phys()
        nTz, nTx = -(-nz // T), -(-nx // T)
        with torch.no_grad():
            r = nsig * ls.exp().max(1).values
            tz0 = torch.floor((mu[:, 0] - r) / T).clamp(0, nTz - 1).long()
            tz1 = torch.floor((mu[:, 0] + r) / T).clamp(0, nTz - 1).long()
            tx0 = torch.floor((mu[:, 1] - r) / T).clamp(0, nTx - 1).long()
            tx1 = torch.floor((mu[:, 1] + r) / T).clamp(0, nTx - 1).long()
            wz, wx = tz1 - tz0 + 1, tx1 - tx0 + 1
            cnt = wz * wx
            gid = torch.repeat_interleave(torch.arange(mu.shape[0], device=mu.device), cnt)
            off = torch.cumsum(cnt, 0) - cnt
            k = torch.arange(gid.numel(), device=mu.device) - off[gid]
            tz = tz0[gid] + k // wx[gid]
            tx = tx0[gid] + k % wx[gid]
            ar = torch.arange(T, device=mu.device, dtype=torch.float32)
            zz = (tz[:, None].float() * T + ar)[:, :, None]          # (P, T, 1)
            xx = (tx[:, None].float() * T + ar)[:, None, :]          # (P, 1, T)
            flat = (zz.long() * (nTx * T) + xx.long()).reshape(-1)
        m, l, t, aa = mu[gid], ls[gid], th[gid], a[gid]
        dz = zz - m[:, 0, None, None]
        dx = xx - m[:, 1, None, None]
        c, s = torch.cos(t)[:, None, None], torch.sin(t)[:, None, None]
        u = c * dx + s * dz
        w = -s * dx + c * dz
        e = (u / l[:, 0, None, None].exp()) ** 2 + (w / l[:, 1, None, None].exp()) ** 2
        val = torch.exp(-0.5 * e)
        if amplitude:
            val = aa[:, None, None] * val
        return gid, flat, val

    def render_dense(self, chunk=256):
        """Dense rendering in chunks under torch checkpoint: memory of one output image."""
        mu, ls, th, a = self.phys()
        out = 0.0
        for i in range(0, mu.shape[0], chunk):
            sl = slice(i, i + chunk)
            if torch.is_grad_enabled():
                out = out + checkpoint(self._chunk, mu[sl], ls[sl], th[sl], a[sl], use_reentrant=False)
            else:
                out = out + self._chunk(mu[sl], ls[sl], th[sl], a[sl])
        return out

    def nparams(self):
        return self.p.numel()

    @property
    def N(self):
        return self.p.shape[0]

    def table(self):
        """(N, 6) array of physical parameters: mu_z, mu_x, s1, s2, theta, a."""
        mu, ls, th, a = self.phys()
        return torch.cat([mu, ls.exp(), th[:, None], a[:, None]], 1).detach().cpu().numpy()

    # ---------- adaptive density control (3DGS / GaussianImage style)
    @torch.no_grad()
    def densify_and_prune(self, opt, grad_acc, n_acc, frac, n_max, a_min, s_split, g_rel=2.0, prune=True):
        nz, nx = self.P.nz, self.P.nx
        dev = self.P.device
        mu, ls, th, a = self.phys()
        Pm = self.p.detach() * self.col   # physical parameters
        N = Pm.shape[0]
        # prune: amplitude too small, or centre outside the model
        keep = torch.ones(N, dtype=torch.bool, device=dev)
        if prune:
            keep &= a.abs() >= a_min
        keep &= (mu[:, 0] > -5) & (mu[:, 0] < nz + 5) & (mu[:, 1] > -5) & (mu[:, 1] < nx + 5)
        iz = mu[:, 0].round().long().clamp(0, nz - 1)
        ix = mu[:, 1].round().long().clamp(0, nx - 1)
        in_mask = self.mask[iz, ix] > 0
        # densify: Gaussians whose mean position gradient exceeds g_rel x the mean, at most frac*N per round,
        # never beyond n_max; centres in the fixed top rows (largest gradients, never updated) are excluded
        g = grad_acc / max(n_acc, 1)
        cand = keep & (g > g_rel * g[keep].mean()) & in_mask
        n_dens = int(min(frac * N, int(cand.sum()), max(0, n_max - int(keep.sum()))))
        dens = torch.zeros(N, dtype=torch.bool, device=dev)
        if n_dens > 0:
            gk = torch.where(cand, g, torch.full_like(g, -1.0))
            dens[torch.topk(gk, n_dens).indices] = True
        smax = ls.exp().max(1).values
        split = dens & (smax > s_split)
        clone = dens & ~split
        new_rows, stay = [], keep & ~split   # a split parent is replaced by its two children
        if split.any():
            Q = Pm[split].clone()
            s1, s2 = Q[:, 2].exp(), Q[:, 3].exp()
            major_is_1 = s1 >= s2
            smaj = torch.where(major_is_1, s1, s2)
            ang = Q[:, 4] + torch.where(major_is_1, 0.0, math.pi / 2)
            off = 0.5 * smaj
            dzx = torch.stack([off * torch.sin(ang), off * torch.cos(ang)], 1)   # (dz, dx)
            Qa, Qb = Q.clone(), Q.clone()
            Qa[:, :2] += dzx
            Qb[:, :2] -= dzx
            for QQ in (Qa, Qb):
                QQ[:, 2] = torch.where(major_is_1, (s1 / 2).log(), QQ[:, 2])
                QQ[:, 3] = torch.where(major_is_1, QQ[:, 3], (s2 / 2).log())
            new_rows += [Qa, Qb]
        if clone.any():
            Q = Pm[clone].clone()
            jit = 0.3 * Q[:, 2:4].exp().min(1).values[:, None] * torch.randn(Q.shape[0], 2, device=dev)
            Q[:, :2] += jit
            Q[:, 5] *= 0.5
            Pm[clone, 5] *= 0.5   # halve the parent too, so the rendered field is roughly unchanged
            new_rows.append(Q)
        keep_idx = torch.nonzero(stay).flatten()
        newP = torch.cat([Pm[keep_idx]] + new_rows) if new_rows else Pm[keep_idx]
        self.p = (newP / self.col).requires_grad_(True)
        opt.reindex(self.p, keep_idx)
        self.refined = torch.zeros(self.N, dtype=torch.bool, device=dev)
        return dict(pruned=int((~keep).sum()), split=int(split.sum()), clone=int(clone.sum()), N=self.N)

    @torch.no_grad()
    def refine_children(self, opt, score, frac=0.25, k_max=4096, s_min=1.5):
        """Gauss-FWI refinement (arXiv 2611.34441, Sec. 3.1): of the top ``frac`` of all Gaussians by ``score``,
        those not refined before and whose halved scales stay >= ``s_min`` cells are refined, up to ``k_max``
        Gaussians in total (refined parents keep their footprint, so they keep competing for the top slots).
        A refined parent is kept unchanged and gets four children with half its scales, its orientation and
        zero amplitude, centred at mu +/- s_j/2 along each principal axis, so the velocity model is unchanged."""
        mu, ls, th, a = self.phys()
        Pm = self.p.detach() * self.col
        K = Pm.shape[0]
        s = ls.exp()
        top = torch.topk(score, max(1, int(frac * K))).indices
        top = top[(~self.refined[top]) & ((s[top] / 2).min(1).values >= s_min)]   # keeps the score order
        idx = top[:max(0, (k_max - K) // 4)]
        n_ref = int(idx.numel())
        if n_ref <= 0:
            return dict(refined=0, N=K)
        m, sp, t = mu[idx], s[idx], th[idx]
        e1 = torch.stack([torch.sin(t), torch.cos(t)], 1)      # (z, x) direction of s1 (see _chunk)
        e2 = torch.stack([torch.cos(t), -torch.sin(t)], 1)     # (z, x) direction of s2
        kids = []
        for off in (0.5 * sp[:, :1] * e1, -0.5 * sp[:, :1] * e1, 0.5 * sp[:, 1:] * e2, -0.5 * sp[:, 1:] * e2):
            Q = torch.zeros(n_ref, 6, device=Pm.device)
            Q[:, :2] = m + off
            Q[:, 2:4] = (sp / 2).log()
            Q[:, 4] = t
            kids.append(Q)                                      # Q[:, 5] = 0: zero amplitude
        self.refined[idx] = True
        self.p = (torch.cat([Pm] + kids) / self.col).requires_grad_(True)
        opt.reindex(self.p, torch.arange(K, device=Pm.device))
        self.refined = torch.cat([self.refined, torch.zeros(4 * n_ref, dtype=torch.bool, device=Pm.device)])
        return dict(refined=n_ref, N=self.N)


class Siren(torch.nn.Module):
    """Small SIREN (3 hidden layers x 128, omega_0 = 30) with the standard SIREN initialization."""

    def __init__(self, hidden=128, layers=3, w0=30.0):
        super().__init__()
        self.w0 = w0
        dims = [2] + [hidden] * layers
        self.lins = torch.nn.ModuleList([torch.nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:])])
        self.out = torch.nn.Linear(hidden, 1)
        with torch.no_grad():
            self.lins[0].weight.uniform_(-1 / 2, 1 / 2)
            for l in self.lins[1:]:
                bnd = math.sqrt(6 / l.in_features) / w0
                l.weight.uniform_(-bnd, bnd)
            self.out.weight.mul_(1e-3)
            self.out.bias.zero_()

    def forward(self, x):
        for l in self.lins:
            x = torch.sin(self.w0 * l(x))
        return self.out(x)


class SirenField:
    """dv = 1000 m/s x SIREN(z, x) on coordinates in [-1, 1] (z scaled by the aspect ratio)."""

    def __init__(self, P):
        dev = P.device
        self.nz, self.nx = P.nz, P.nx
        self.net = Siren().to(dev)
        zg = torch.linspace(-1, 1, P.nz, device=dev) * (P.nz / P.nx)
        xg = torch.linspace(-1, 1, P.nx, device=dev)
        Z, X = torch.meshgrid(zg, xg, indexing="ij")
        self.coords = torch.stack([Z, X], -1).reshape(-1, 2)
        self.scale = 1000.0

    def parameters(self):
        return list(self.net.parameters())

    def render(self):
        return self.net(self.coords).reshape(self.nz, self.nx) * self.scale

    def nparams(self):
        return sum(p.numel() for p in self.net.parameters())


class HashField:
    """Hash-encoded INR, straight from ifwi-pub (MultiResHashGrid + VelocityNet). Hyper-parameters as in
    ifwi-pub's hash_encoding_marmousi notebook / paper Table 2: 4 levels, 1 feature per level, table size 2^18,
    resolution 64 -> 256, coordinates in [0, 1]^2, then a 1-hidden-layer bias-free SIREN (128 wide, omega_0 = 30),
    output x 3700 m/s. 123,832 parameters, independent of the grid size."""

    def __init__(self, P, std=3700.0, layers=1, hidden=128, omega=30.0,
                 hash_cfg=dict(n_levels=4, n_features_per_level=1, log2_hashmap_size=18,
                               base_resolution=64, finest_resolution=256), seed=0):
        torch.manual_seed(ifwi_sweep.SEED + seed)   # seed 0 = the ifwi-pub default
        self.net = ifwi_sweep.VelocityNet((P.nz, P.nx), std=std, mean=0.0, hidden=hidden, layers=layers,
                                          omega=omega, hash_cfg=hash_cfg, device=P.device)
        self.zero = torch.zeros(P.nz, P.nx, device=P.device)

    def parameters(self):
        return list(self.net.parameters())

    def render(self):
        return self.net(self.zero)   # = std * net(coords), the velocity perturbation

    def nparams(self):
        return sum(p.numel() for p in self.net.parameters())


class SirenPubField(HashField):
    """The ifwi-pub SIREN baseline (no hash): coordinates in [0, 1]^2, 6 hidden layers x 128, omega_0 = 30,
    bias-free, output x 370 m/s. 98,688 parameters."""

    def __init__(self, P, seed=0):
        super().__init__(P, std=370.0, layers=6, hidden=128, omega=30.0, hash_cfg=None, seed=seed)


def make_field(P, method, N=400, geo_lr=1.0, seed=0, levels=5):
    if method == "pixel":
        return PixelField(P)
    if method in ("gs", "gsad"):
        return GaussField(P, N, geo_lr=geo_lr, seed=seed)
    if method == "gsref":
        return GaussField(P, None, geo_lr=geo_lr, layout="dyadic", levels=levels, smin=1.5, smax=150.0)
    if method == "siren":
        return SirenField(P)
    if method == "hash":
        return HashField(P, seed=seed)
    if method == "sirenpub":
        return SirenPubField(P, seed=seed)
    raise ValueError(method)


# ---------------------------------------------------------------- the inversion loop
def run_fwi(P, data, method, lr, iters=600, N=400, N_max=1200, g_rel=2.0, geo_lr=1.0, seed=0,
            dens_every=25, dens_until=0.75, dens_frac=0.25, prune_from=50, a_min=8.0, s_split=3.0,
            levels=5, k_max=4096, ref_frac=0.25, ref_every_frac=0.04, s_min_ref=1.5,
            log_every=50, tag=None):
    """Multiscale FWI with one parameterization. Adam, cosine decay of the learning rate to 0.1x, all shots
    every iteration, loss ||d - d_obs||^2 / ||d_obs||^2. Returns a result dict (see ``save_result``).

    ``gsref`` (Gauss-FWI refinement): ``levels`` dyadic levels, refinement events every ``ref_every_frac`` of
    the iterations (the paper's every 200 of 5000 updates), scored by the squared velocity gradient
    accumulated since the previous event, top ``ref_frac`` refined, at most ``k_max`` Gaussians."""
    dev = P.device
    tag = tag or f"{P.name}/{method}"
    torch.manual_seed(seed)
    np.random.seed(seed)
    vt_t, v0_t, mask = P.tensors()
    stage_end = np.cumsum([int(round(fr * iters)) for _, fr in P.stages])
    stage_end[-1] = iters
    tw = data.tw

    torch.cuda.empty_cache()   # release blocks cached while generating the data (Marmousi low-cut on a 48 GB GPU)
    field = make_field(P, method, N=N, geo_lr=geo_lr, seed=seed, levels=levels)
    ref_every = max(1, int(round(ref_every_frac * iters)))
    E_acc = None
    if method == "pixel":
        opt = Adam(field.p, lr=lr * 10.0)          # lr = 1 -> about 10 m/s per step
    elif method in ("gs", "gsad", "gsref"):
        opt = Adam(field.p, lr=lr)
    else:
        base_lr = 1e-4                             # lr = 1 -> 1e-4 (ifwi-pub's NN_LR)
        topt = torch.optim.Adam(field.parameters(), lr=lr * base_lr)

    hist = dict(it=[], loss=[], rmse=[], N=[], nparams=[], stage=[])
    events = []
    grad_acc, n_acc = None, 0
    t0 = time.time()
    for it in range(iters):
        st = int(np.searchsorted(stage_end, it, side="right"))
        lr_scale = 0.5 * (1 + math.cos(math.pi * it / iters)) * 0.9 + 0.1
        dv = field.render()
        if method == "gsref":
            dv.retain_grad()                       # dL/d(dv) = masked velocity gradient, for the refinement score
        vp = (v0_t + mask * dv).clamp(*P.vclamp)
        d = P.solver(data.wavelets[st], P.src, P.rec, models=[vp])
        r = d - data.dobs[st]
        loss = (r if tw is None else r * tw).pow(2).sum() / data.norms[st]
        if method in ("siren", "hash", "sirenpub"):
            topt.zero_grad()
            loss.backward()
            for g in topt.param_groups:
                g["lr"] = lr * base_lr * lr_scale
            topt.step()
        else:
            loss.backward()
            if method == "gsad":
                gpos = field.p.grad[:, :2].mul(field.col[:2]).norm(dim=1)   # position gradient in physical units
                grad_acc = gpos.detach() if grad_acc is None or grad_acc.shape != gpos.shape else grad_acc + gpos.detach()
                n_acc += 1
            if method == "gsref":
                g2 = dv.grad.detach() ** 2
                E_acc = g2 if E_acc is None else E_acc + g2
            opt.step(lr_scale)
            if method == "gsref":
                field.p = opt.p
                if it > 0 and it % ref_every == 0:
                    ev = field.refine_children(opt, field.footprint_sum(E_acc), ref_frac, k_max, s_min_ref)
                    ev["it"] = it
                    events.append(ev)
                    E_acc = None
            if method == "gsad":
                field.p = opt.p
                if it > 0 and it % dens_every == 0 and it <= dens_until * iters:
                    ev = field.densify_and_prune(opt, grad_acc, n_acc, dens_frac, N_max, a_min, s_split, g_rel,
                                                 prune=it >= prune_from)
                    ev["it"] = it
                    events.append(ev)
                    grad_acc, n_acc = None, 0
        with torch.no_grad():
            rmse = (vp - vt_t).pow(2).mean().sqrt().item()
        hist["it"].append(it)
        hist["loss"].append(loss.item())
        hist["rmse"].append(rmse)
        hist["N"].append(getattr(field, "N", 0))
        hist["nparams"].append(field.nparams())
        hist["stage"].append(st)
        if log_every and (it % log_every == 0 or it == iters - 1):
            print(f"[{tag}] it {it:4d} stage {st} loss {loss.item():.4e} rmse {rmse:7.2f} "
                  f"np {field.nparams()} N {getattr(field, 'N', '-')} t {time.time() - t0:.1f}s", flush=True)
    wall = time.time() - t0
    with torch.no_grad():
        dv = field.render()
        vp = (v0_t + mask * dv).clamp(*P.vclamp)
        res_clean = []   # final noise-free relative data residual, per band
        for w in data.wavelets:
            dc = P.solver(w, P.src, P.rec, models=[vt_t])
            dd = P.solver(w, P.src, P.rec, models=[vp])
            res_clean.append(((dd - dc).pow(2).sum() / dc.pow(2).sum()).item())
    cfg = dict(model=P.model, init=P.init, lowcut=P.lowcut, stages=P.stages, method=method, lr=lr, iters=iters,
               N=N, N_max=N_max, g_rel=g_rel, geo_lr=geo_lr, seed=seed, dens_every=dens_every,
               dens_until=dens_until, dens_frac=dens_frac, prune_from=prune_from, a_min=a_min, s_split=s_split,
               levels=levels, k_max=k_max, ref_frac=ref_frac, ref_every_frac=ref_every_frac, s_min_ref=s_min_ref)
    out = dict(vp=vp.cpu().numpy(), vt=P.vt, v0=P.v0, mask=P.mask, dh=P.dh, wall=wall,
               res_clean=np.array(res_clean), hist=hist, events=events, args=cfg)
    if data.info is not None:
        for k, v in data.info.items():
            out["lowcut_" + k] = v
    if method in ("gs", "gsad", "gsref"):
        out["gauss"] = field.table()
    print(f"[{tag}] done: rmse {hist['rmse'][-1]:.2f}  res_clean {['%.2e' % x for x in res_clean]}  "
          f"wall {wall:.1f}s  nparams {field.nparams()}", flush=True)
    return out


def signature(P, method, hp, iters=600, seed=0, noise=0.0):
    """Cache key of a run: everything that changes the result."""
    return dict(model=P.model, init=P.init, lowcut=P.lowcut, stages=P.stages, method=method, iters=iters,
                seed=seed, noise=noise, **{k: hp[k] for k in sorted(hp)})


# ---------------------------------------------------------------- results on disk
def save_result(path, out, sig=None):
    d = dict(out)
    for k in ("hist", "events", "args"):
        d[k] = json.dumps(d[k])
    if sig is not None:
        d["signature"] = json.dumps(sig, sort_keys=True)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez(path, **d)


def load_result(path):
    z = np.load(path, allow_pickle=True)
    r = {k: z[k] for k in z.files}
    for k in ("hist", "events", "args", "signature"):
        if k in r:
            r[k] = json.loads(str(r[k]))
    return r


def run_cached(path, fn, sig):
    """Run ``fn`` unless ``path`` holds a result with the same signature (then load it, as in ifwi-pub)."""
    s = json.dumps(sig, sort_keys=True)
    if os.path.exists(path):
        r = load_result(path)
        if json.dumps(r.get("signature"), sort_keys=True) == s:
            print(f"[cache] loaded {path}")
            return r
        print(f"[cache] signature changed, recomputing {path}")
    out = fn()
    save_result(path, out, sig)
    return out


# ---------------------------------------------------------------- metrics
def regions(r):
    """Evaluation regions of a result. Dataset models: invertible region, shallow-middle (z < 0.6 depth)
    and deep. Lens model: whole grid, shallow-middle z in [0.1, 1.0) km away from the lens, lens
    neighbourhood (dilated by 10 cells) and deep z >= 1 km away from the lens."""
    vt, dh = r["vt"], float(r["dh"])
    nz, nx = vt.shape
    zz = np.arange(nz)[:, None] * dh * np.ones((1, nx))
    if r["args"]["model"] == "lens":
        lens = binary_dilation(vt > 4000, iterations=10)
        return dict(all=np.ones(vt.shape, bool), shallow=(zz >= 100) & (zz < 1000) & ~lens, lens=lens,
                    deep=(zz >= 1000) & ~lens)
    inv = r["mask"] > 0
    zb = 0.6 * nz * dh
    return dict(all=inv, shallow=inv & (zz < zb), deep=inv & (zz >= zb))


def metrics(r, v=None):
    """RMSE (m/s) per region, plus the shallow high-wavenumber error (error minus its 3-cell smoothing)."""
    v = r["vp"] if v is None else v
    e = v - r["vt"]
    R = regions(r)
    rm = lambda m: float(np.sqrt((e[m] ** 2).mean()))
    out = {k: rm(m) for k, m in R.items()}
    out["hf"] = float(np.sqrt(((e - gaussian_filter(e, 3))[R["shallow"]] ** 2).mean()))
    return out


def stage_label(args):
    fs = [f for f, _ in args["stages"]]
    if args.get("lowcut", 0) > 0:
        return "low-pass " + " / ".join("full" if f == 0 else f"{f:g}" for f in fs) + " Hz"
    return " / ".join(f"{f:g}" for f in fs) + " Hz"


def result_label(r):
    a = r["args"]
    s = LABEL[a["method"]]
    if a["method"] == "gs":
        s += f", N = {r['hist']['N'][-1]}"
    if a["method"] in ("gsad", "gsref"):
        s += f", N {r['hist']['N'][0]} -> {r['hist']['N'][-1]}"
    return s


# ---------------------------------------------------------------- plotting
import string  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Ellipse  # noqa: E402

DPI = 200


def _tag(ax, i):
    ax.text(0.01, 0.97, f"({string.ascii_lowercase[i]})", transform=ax.transAxes, va="top", ha="left",
            fontsize=10, fontweight="bold", bbox=dict(boxstyle="square,pad=0.15", fc="w", ec="none", alpha=0.8))


def _extent(r):
    nz, nx = r["vt"].shape
    k = float(r["dh"]) / 1000
    return [0, nx * k, nz * k, 0]


def plot_models(results, labels=None, ncol=2, save=None, title=None):
    """True / initial / inverted models side by side (jet, common colour limits), RMSE in the titles."""
    r0 = results[0]
    labels = labels or [result_label(r) for r in results]
    inv = regions(r0)["all"]
    rmse = lambda v: np.sqrt(((v - r0["vt"])[inv] ** 2).mean())
    panels = [("True", r0["vt"]), (f"Initial, RMSE = {rmse(r0['v0']):.0f} m/s", r0["v0"])]
    panels += [(f"{lb}, RMSE = {rmse(r['vp']):.0f} m/s", r["vp"]) for lb, r in zip(labels, results)]
    lens = r0["args"]["model"] == "lens"
    pw, ph = (5.6, 2.5) if lens else (7.5, 2.4)
    nrow = int(np.ceil(len(panels) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(pw * ncol, ph * nrow + 0.4), squeeze=False, constrained_layout=True)
    ext, vmin, vmax = _extent(r0), r0["vt"].min(), r0["vt"].max()
    for i, (ax, (t, v)) in enumerate(zip(axs.flat, panels)):
        im = ax.imshow(v, cmap="jet", vmin=vmin, vmax=vmax, extent=ext, aspect="auto")
        ax.set_title(t, fontsize=10)
        _tag(ax, i)
        if i % ncol == 0:
            ax.set_ylabel("z (km)")
        else:
            ax.tick_params(labelleft=False)
        if i >= len(panels) - ncol:   # bottom panel of its column: shared x label and tick labels
            ax.set_xlabel("x (km)")
        else:
            ax.tick_params(labelbottom=False)
    for ax in list(axs.flat)[len(panels):]:
        ax.axis("off")
    fig.colorbar(im, ax=axs, shrink=0.7, label="vp (m/s)")
    if title:
        fig.suptitle(title, fontsize=11)
    if save:
        fig.savefig(save, dpi=DPI, bbox_inches="tight")
    return fig


def plot_ellipses(r, nsig=1.0, save=None):
    """Inverted model with the 1-sigma ellipses of the Gaussians (white a > 0, black a < 0), and the
    perturbation v - v_init with the Gaussian centres."""
    g, ext = r["gauss"], _extent(r)
    k = float(r["dh"]) / 1000
    dv = r["vp"] - r["v0"]
    m = np.percentile(np.abs(dv), 99.5)
    lens = r["args"]["model"] == "lens"
    pw, ph = (5.6, 2.5) if lens else (7.5, 2.4)
    fig, axs = plt.subplots(1, 2, figsize=(2 * pw, ph + 0.9), constrained_layout=True)
    im0 = axs[0].imshow(r["vp"], cmap="jet", vmin=r["vt"].min(), vmax=r["vt"].max(), extent=ext, aspect="auto")
    amax = np.abs(g[:, 5]).max()
    for mz, mx, s1, s2, th, a in g:
        axs[0].add_patch(Ellipse((mx * k, mz * k), 2 * nsig * s1 * k, 2 * nsig * s2 * k, angle=np.degrees(th),
                                 fill=False, lw=0.5, ec=("w" if a > 0 else "k"),
                                 alpha=float(np.clip(abs(a) / amax, 0.15, 1.0))))
    axs[0].set_title(f"{result_label(r)}: 1-sigma ellipses", fontsize=10)
    im1 = axs[1].imshow(dv, cmap="seismic", vmin=-m, vmax=m, extent=ext, aspect="auto")
    axs[1].plot(g[:, 1] * k, g[:, 0] * k, "k.", ms=1.2 if len(g) < 2000 else 0.6)
    axs[1].set_title("v - v_init and the Gaussian centres", fontsize=10)
    for j, ax in enumerate(axs):
        ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3])
        ax.set_xlabel("x (km)")
        _tag(ax, j)
    axs[0].set_ylabel("z (km)")
    axs[1].tick_params(labelleft=False)
    fig.colorbar(im0, ax=axs[0], shrink=0.8, label="vp (m/s)", location="bottom", aspect=40)
    fig.colorbar(im1, ax=axs[1], shrink=0.8, label="dvp (m/s)", location="bottom", aspect=40)
    if save:
        fig.savefig(save, dpi=DPI, bbox_inches="tight")
    return fig


def _stage_lines(ax, hist):
    st = np.array(hist["stage"])
    for s in np.nonzero(np.diff(st))[0]:
        ax.axvline(s, color="gray", ls=":", lw=0.8)


def plot_curves(results, labels=None, save=None):
    """Relative data misfit, model RMSE and parameter count against iteration."""
    labels = labels or [result_label(r) for r in results]
    fig, axs = plt.subplots(1, 3, figsize=(15, 3.8), constrained_layout=True)
    for lb, r in zip(labels, results):
        h, c = r["hist"], COLOR[r["args"]["method"]]
        axs[0].semilogy(h["it"], h["loss"], label=lb, lw=1, color=c)
        axs[1].plot(h["it"], h["rmse"], lw=1, color=c)
        axs[2].semilogy(h["it"], h["nparams"], lw=1, color=c)
    for ax in axs:
        _stage_lines(ax, results[0]["hist"])
        ax.set_xlabel("iteration")
    axs[0].set_title(f"(a) Relative data misfit (dotted: {stage_label(results[0]['args'])})", fontsize=10)
    axs[1].set_title("(b) Model RMSE (m/s)", fontsize=10)
    axs[2].set_title("(c) Number of parameters", fontsize=10)
    axs[0].legend(fontsize=8)
    if save:
        fig.savefig(save, dpi=DPI, bbox_inches="tight")
    return fig


def plot_matrix(table, order=None, save=None, scenario_titles=None):
    """Convergence matrix: one row per scenario, columns = relative data misfit and model RMSE (over the
    evaluation region), one line per method. ``table`` = {scenario: {method: result}}."""
    scenarios = [s for s in (order or table) if s in table and table[s]]
    nrow = len(scenarios)
    fig, axs = plt.subplots(nrow, 2, figsize=(11, 2.6 * nrow + 0.4), squeeze=False, constrained_layout=True)
    for i, scn in enumerate(scenarios):
        runs = table[scn]
        for m in METHODS:
            if m not in runs:
                continue
            r, h = runs[m], runs[m]["hist"]
            axs[i, 0].semilogy(h["it"], h["loss"], lw=1, color=COLOR[m], label=LABEL[m])
            axs[i, 1].plot(h["it"], h["rmse"], lw=1, color=COLOR[m])
        r0 = next(iter(runs.values()))
        for ax in axs[i]:
            _stage_lines(ax, r0["hist"])
            ax.grid(alpha=0.3)
        t = (scenario_titles or {}).get(scn, scn)
        axs[i, 0].set_title(f"{t}: data misfit ({stage_label(r0['args'])})", fontsize=9)
        axs[i, 1].set_title(f"{t}: model RMSE (m/s)", fontsize=9)
        _tag(axs[i, 0], 2 * i)
        _tag(axs[i, 1], 2 * i + 1)
        if i < nrow - 1:
            for ax in axs[i]:
                ax.tick_params(labelbottom=False)
        axs[i, 1].axhline(float(np.sqrt(((r0["v0"] - r0["vt"]) ** 2).mean())), color="k", ls="--", lw=0.8)
    seen = {}
    for ax in axs[:, 0]:
        for h, l in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(l, h)
    handles, labels = list(seen.values()), list(seen.keys())
    fig.legend(handles, labels, loc="outside upper center", ncol=len(labels), fontsize=8, frameon=False)
    for ax in axs[-1]:
        ax.set_xlabel("iteration")
    if save:
        fig.savefig(save, dpi=DPI, bbox_inches="tight")
    return fig


def metrics_table(table, order=None):
    """Markdown table of the final RMSE (global / shallow / deep) and parameter count per scenario and method."""
    rows = ["| Scenario | Method | lr | # params | RMSE (m/s) | shallow | deep | shallow high-k | wall (min) |",
            "|---|---|---|---|---|---|---|---|---|"]
    for scn in (order or table):
        if scn not in table:
            continue
        first = True
        for m in METHODS:
            if m not in table[scn]:
                continue
            r = table[scn][m]
            if first:
                r0 = r
                mi = metrics(r0, r0["v0"])
                rows.append(f"| {scn} | initial model | | | {mi['all']:.0f} | {mi['shallow']:.0f} | {mi['deep']:.0f} | {mi['hf']:.0f} | |")
                first = False
            mt = metrics(r)
            rows.append(f"| | {result_label(r)} | {r['args']['lr']:g} | {r['hist']['nparams'][-1]} | {mt['all']:.0f} | "
                        f"{mt['shallow']:.0f} | {mt['deep']:.0f} | {mt['hf']:.0f} | {float(r['wall']) / 60:.1f} |")
    return "\n".join(rows)
