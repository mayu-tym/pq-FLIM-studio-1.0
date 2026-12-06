"""Synthetic FLIM data (demo mode and tests): two regions with different lifetimes."""

from __future__ import annotations

import numpy as np

from .fitting import exgauss_irf, reconv_model
from .io import PtuData


def synthetic_ptu(ny=128, nx=128, frames=4, dt_ns=0.08, sync_MHz=40.0, photons_per_px=150,
                  regions=None, irf=(2.5, 0.11, 0.12), bg_per_bin=0.002, seed=0) -> PtuData:
    """Generate a PtuData object: a short-lifetime background region and an ellipse
    with a long lifetime. ``regions``: list of (taus, amps) for [outside, inside]."""
    rng = np.random.default_rng(seed)
    period = 1e3 / sync_MHz
    nb = int(np.floor(period / dt_ns))
    t = (np.arange(nb) + 0.5) * dt_ns
    ti, w = exgauss_irf(irf[0], irf[1], irf[2], dt_ns)
    regions = regions or [([3.5, 0.7], [0.3, 0.7]), ([4.8, 1.8], [0.6, 0.4])]
    pdfs = []
    for taus, amps in regions:
        p = reconv_model([0.0, 0.0, *amps, *taus], t, ti, w, period, len(taus))
        pdfs.append(p / p.sum())
    yy, xx = np.mgrid[:ny, :nx]
    inside = ((yy - ny * 0.5) / (ny * 0.28)) ** 2 + ((xx - nx * 0.5) / (nx * 0.38)) ** 2 < 1
    brightness = photons_per_px * (0.6 + 0.4 * np.exp(-((xx - nx * 0.3) ** 2 + (yy - ny * 0.3) ** 2) / (0.3 * nx) ** 2))
    hist = np.zeros((ny, nx, nb), np.uint32)
    fdec = np.zeros((frames, nb))
    for f in range(frames):
        lam = (brightness / frames)[..., None] * np.where(inside[..., None], pdfs[1], pdfs[0]) + bg_per_bin / frames
        h = rng.poisson(lam).astype(np.uint32)
        hist += h
        fdec[f] = h.sum((0, 1))
    meta = dict(file='synthetic demo', hardware='synthetic', sync_rate_MHz=sync_MHz,
                tcspc_resolution_ps=dt_ns * 1e3, bins_in_period=nb, photons=int(hist.sum()),
                frames=frames, pixel_size_um=0.4, is_image=True, sizes=dict(Y=ny, X=nx, H=nb),
                truth=dict(regions=[dict(taus=list(r[0]), amps=list(r[1])) for r in regions],
                           irf=dict(t0=irf[0], sigma=irf[1], tail=irf[2])))
    return PtuData(hist=hist, frame_decays=fdec, frame_photons=fdec.sum(1), dt_ns=dt_ns, period_ns=period, meta=meta)
