"""IRF models and multi-exponential reconvolution fitting of TCSPC decays.

Conventions: times in ns; ``t`` are bin centres of width ``dt``; the laser period may
be a non-integer number of bins (e.g. 312.5 bins of 80 ps at 40 MHz). The IRF is a
set of discrete points (bin centres ``t_irf`` with weights ``irf`` summing to 1).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import exponnorm


# ---------------------------------------------------------------------- model
def reconv_model(p, t, t_irf, irf, period, ncomp):
    """Periodic multi-exponential decay convolved with a discrete IRF, bin-integrated.

    p = [irf_shift, background, A_1..A_n, tau_1..tau_n]
    """
    shift, bg = p[0], p[1]
    amps = p[2 : 2 + ncomp]
    taus = p[2 + ncomp :]
    dt = float(t[1] - t[0])
    # delay of each data bin centre after each IRF point, folded to [-dt/2, T-dt/2)
    d = (t[:, None] - (t_irf[None, :] + shift) + dt / 2) % period - dt / 2
    a_, b_ = d - dt / 2, d + dt / 2
    y = np.zeros_like(t, dtype=float)
    for a, tau in zip(amps, taus):
        norm = 1.0 - np.exp(-period / tau)
        cur = np.exp(-np.maximum(a_, 0) / tau) - np.exp(-np.maximum(b_, 0) / tau)
        prev = np.where(a_ < 0, np.exp(-(period + a_) / tau) - np.exp(-(period + np.minimum(b_, 0)) / tau), 0.0)
        y += a * (tau / dt * (cur + prev) / norm) @ irf
    return y + bg


@dataclass
class FitResult:
    ncomp: int
    taus: np.ndarray
    amps: np.ndarray
    bg: float
    shift_ns: float
    chi2r: float
    params: np.ndarray

    @property
    def A_rel(self):
        return self.amps / self.amps.sum()

    @property
    def I_rel(self):
        i = self.amps * self.taus
        return i / i.sum()

    @property
    def tau_av_int(self):
        return float(np.sum(self.I_rel * self.taus))

    @property
    def tau_av_amp(self):
        return float(np.sum(self.A_rel * self.taus))

    def as_dict(self):
        return dict(ncomp=self.ncomp, taus_ns=self.taus.tolist(), A_rel=self.A_rel.tolist(),
                    I_rel=self.I_rel.tolist(), tau_av_int_ns=self.tau_av_int, tau_av_amp_ns=self.tau_av_amp,
                    background_per_bin=self.bg, irf_shift_ns=self.shift_ns, chi2r=self.chi2r)


_STARTS = {1: [[1.5], [3.0]], 2: [[0.6, 2.8], [0.8, 4.0]], 3: [[0.3, 1.0, 3.0], [0.5, 1.5, 4.5]],
           4: [[0.2, 0.8, 2.0, 5.0]]}


def reconv_fit(t, y, t_irf, irf, period, ncomp, sel=None, fix_shift=False) -> FitResult:
    """Poisson-weighted least-squares reconvolution fit (several starting points)."""
    y = np.asarray(y, float)
    if sel is None:
        sel = np.ones(y.size, bool)
        sel[0] = False  # first bin is often partial
    bg0 = float(np.median(y[1:12]))
    peak = (y.max() - bg0) / max(float(np.max(irf)), 1e-12)
    lo = [-0.5, 0.0] + [0.0] * ncomp + [0.01] * ncomp
    hi = [0.5, np.inf] + [np.inf] * ncomp + [50.0] * ncomp
    if fix_shift:
        lo[0], hi[0] = -1e-9, 1e-9

    def res(p):
        m = reconv_model(p, t, t_irf, irf, period, ncomp)
        return ((y - m) / np.sqrt(np.maximum(y, 1.0)))[sel]

    best = None
    for tau0 in _STARTS[ncomp]:
        p0 = [0.0, bg0] + [peak / ncomp] * ncomp + tau0
        r = least_squares(res, p0, bounds=(lo, hi), x_scale='jac', max_nfev=20000)
        if best is None or r.cost < best.cost:
            best = r
    p = best.x
    order = np.argsort(p[2 + ncomp :])[::-1]  # long lifetime first
    amps, taus = p[2 : 2 + ncomp][order], p[2 + ncomp :][order]
    chi2 = float(np.sum(best.fun**2) / max(sel.sum() - len(p), 1))
    return FitResult(ncomp, taus, amps, float(p[1]), float(p[0]), chi2, np.concatenate([[p[0], p[1]], amps, taus]))


# ------------------------------------------------------------------------ IRF
def exgauss_irf(t0, sigma, tail, dt, support=(-1.0, 3.0), nsub=8):
    """Bin-averaged ex-Gaussian IRF; returns (bin-centre times, weights summing to 1)."""
    ti = np.arange(support[0], support[1], dt)
    sub = (np.arange(nsub) + 0.5) / nsub * dt - dt / 2
    v = np.zeros_like(ti)
    for o in sub:
        x = ti + o
        if tail < 1e-4:
            v += np.exp(-(x**2) / (2 * sigma**2))
        else:
            v += exponnorm.pdf(x, tail / sigma, loc=0.0, scale=sigma)
    v = np.clip(v, 0, None)
    return t0 + ti, v / v.sum()


@dataclass
class IRF:
    t_ns: np.ndarray  # bin centres
    weights: np.ndarray  # sum 1
    source: str
    params: dict

    @property
    def fwhm_ps(self) -> float:
        dt = float(self.t_ns[1] - self.t_ns[0]) if self.t_ns.size > 1 else 0.0
        return float(np.sum(self.weights >= self.weights.max() / 2) * dt * 1e3)

    @property
    def peak_ns(self) -> float:
        return float(self.t_ns[np.argmax(self.weights)])


def fit_exgauss_irf(t, y, period, dt, ncomp=3, sel=None) -> tuple[IRF, FitResult]:
    """Fit IRF (t0, sigma, tail) jointly with an n-exponential decay (blind IRF estimate)."""
    y = np.asarray(y, float)
    if sel is None:
        sel = np.ones(y.size, bool)
        sel[0] = False
    # rising edge: first bin above half maximum
    t_rise = float(t[np.argmax(y > (y.min() + y.max()) / 2)])
    tau0 = {1: [2.5], 2: [4.0, 0.8], 3: [4.5, 1.5, 0.5]}[ncomp]
    best = None
    for st in [(t_rise, 0.12, 0.10), (t_rise - 0.15, 0.08, 0.25), (t_rise + 0.1, 0.2, 0.05)]:
        def model(p):
            tt, ir = exgauss_irf(p[0], p[1], p[2], dt)
            return reconv_model(np.r_[0.0, p[3:]], t, tt, ir, period, ncomp)

        p0 = [*st, float(np.median(y[1:12]))] + [y.max() / ncomp] * ncomp + tau0
        lo = [st[0] - 1.0, 0.01, 0.0, 0.0] + [0.0] * ncomp + [0.01] * ncomp
        hi = [st[0] + 1.0, 0.6, 1.5, np.inf] + [np.inf] * ncomp + [50.0] * ncomp
        r = least_squares(lambda p: ((y - model(p)) / np.sqrt(np.maximum(y, 1)))[sel], p0,
                          bounds=(lo, hi), x_scale='jac', max_nfev=20000)
        if best is None or r.cost < best.cost:
            best = r
    p = best.x
    tt, ir = exgauss_irf(p[0], p[1], p[2], dt)
    irf = IRF(tt, ir, 'fitted ex-Gaussian', dict(t0_ns=float(p[0]), sigma_ps=float(p[1] * 1e3), tail_ps=float(p[2] * 1e3)))
    fit = reconv_fit(t, y, irf.t_ns, irf.weights, period, ncomp, sel)
    return irf, fit


def irf_from_curve(x_ns, y, dt, bg_points=12, floor=0.003) -> IRF:
    """Clean a measured / SymPhoTime 'calculated' IRF curve (x = bin start times)."""
    y = np.asarray(y, float)
    y = np.clip(y - np.median(y[: min(bg_points, max(y.size // 3, 1))]), 0, None)
    y[y < floor * y.max()] = 0.0
    nz = np.nonzero(y)[0]
    x = np.asarray(x_ns, float)[nz[0] : nz[-1] + 1] + dt / 2
    w = y[nz[0] : nz[-1] + 1]
    return IRF(x, w / w.sum(), 'measured curve', dict(points=int(w.size)))
