"""Phasor analysis of TCSPC histograms (built on phasorpy).

Key points
* The laser period is used exactly via ``sample_phase`` (works when the period is a
  non-integer number of TCSPC bins, e.g. 312.5 bins at 40 MHz / 80 ps).
* Calibration uses a *synthetic* reference: a mono-exponential of known lifetime
  convolved with the IRF through the same bin-integrated model as the fits. This
  cancels sampling/binning biases (validated < 2e-4 in G/S) better than using the
  IRF itself as a tau = 0 reference.
* A uniform background (counts per bin) can be removed exactly: it only changes the
  DC term, so real/imag are rescaled by mean / (mean - bg).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from phasorpy.filter import phasor_filter_median, phasor_threshold
from phasorpy.lifetime import (
    phasor_calibrate,
    phasor_from_lifetime,
    phasor_to_apparent_lifetime,
    phasor_to_normal_lifetime,
)
from phasorpy.phasor import phasor_from_signal

from .fitting import IRF, reconv_model


def bin_image(hist: np.ndarray, b: int) -> np.ndarray:
    """Sum b x b pixels of a (Y, X, H) histogram stack."""
    if b <= 1:
        return hist
    ny, nx, nh = hist.shape
    h = hist[: ny // b * b, : nx // b * b]
    return h.reshape(ny // b, b, nx // b, b, nh).sum((1, 3))


@dataclass
class PhasorResult:
    photons: np.ndarray  # (...) background-corrected photons per pixel
    real: np.ndarray  # (nh, ...) calibrated
    imag: np.ndarray
    harmonics: tuple
    frequency_MHz: float

    def apparent_lifetimes(self, h_index=0):
        return phasor_to_apparent_lifetime(self.real[h_index], self.imag[h_index], self.frequency_MHz)

    def normal_lifetime(self, h_index=0):
        return phasor_to_normal_lifetime(self.real[h_index], self.imag[h_index], self.frequency_MHz)


class PhasorCalculator:
    """Computes calibrated phasors for histograms of one instrument configuration."""

    def __init__(self, t_ns, period_ns, irf: IRF, irf_shift_ns=0.0, harmonics=(1, 2), tau_ref=1.5):
        self.t = np.asarray(t_ns, float)
        self.period = float(period_ns)
        self.harmonics = tuple(harmonics)
        self.frequency = 1e3 / self.period
        self.phase = 2 * np.pi * self.t / self.period
        self.tau_ref = tau_ref
        ref = reconv_model([irf_shift_ns, 0.0, 1.0, tau_ref], self.t, irf.t_ns, irf.weights, self.period, 1)
        m, r, i = self._raw(ref * 1e5)
        self.ref = (m, r, i)

    def _raw(self, signal):
        """Uncalibrated phasor for each harmonic along the last axis."""
        signal = np.asarray(signal)
        out = [phasor_from_signal(signal, axis=-1, sample_phase=h * self.phase, dtype=np.float64)
               for h in self.harmonics]
        mean = out[0][0]
        return mean, np.stack([o[1] for o in out]), np.stack([o[2] for o in out])

    def compute(self, signal, bg_per_bin=0.0) -> PhasorResult:
        mean, real, imag = self._raw(signal)
        mean_sig = mean - bg_per_bin
        with np.errstate(divide='ignore', invalid='ignore'):
            scale = np.where(mean_sig > 0, mean / mean_sig, np.nan)
        real, imag = real * scale, imag * scale
        rm, rr, ri = self.ref
        real, imag = phasor_calibrate(real, imag, rm, rr, ri, frequency=self.frequency,
                                      lifetime=self.tau_ref, harmonic=list(self.harmonics))
        nb = np.asarray(signal).shape[-1]
        return PhasorResult(mean_sig * nb, np.asarray(real), np.asarray(imag), self.harmonics, self.frequency)

    def model_phasor(self, taus, amps, preexponential=True):
        g, s = phasor_from_lifetime([self.frequency * h for h in self.harmonics], taus, amps,
                                    preexponential=preexponential)
        return np.atleast_1d(np.squeeze(g)), np.atleast_1d(np.squeeze(s))


def filter_and_threshold(res: PhasorResult, min_photons=50.0, size=3, repeat=1) -> PhasorResult:
    """Median-filter G/S (harmonic axis untouched) and mask pixels below ``min_photons``."""
    photons = res.photons.astype(np.float64)
    real, imag = res.real, res.imag
    if repeat > 0 and photons.ndim >= 2:
        photons, real, imag = phasor_filter_median(photons, real, imag, size=size, repeat=repeat)
    photons, real, imag = phasor_threshold(photons, real, imag, mean_min=min_photons)
    return PhasorResult(photons, np.asarray(real), np.asarray(imag), res.harmonics, res.frequency_MHz)


# ------------------------------------------------------------------- selections
def mask_circle(g, s, center, radius):
    return np.isfinite(g) & ((g - center[0]) ** 2 + (s - center[1]) ** 2 <= radius**2)


def mask_polygon(g, s, xs, ys):
    from matplotlib.path import Path as MplPath

    ok = np.isfinite(g) & np.isfinite(s)
    pts = np.column_stack([g[ok], s[ok]])
    inside = MplPath(np.column_stack([xs, ys])).contains_points(pts)
    m = np.zeros(g.shape, bool)
    m[ok] = inside
    return m


def mask_box(g, s, xr, yr):
    return np.isfinite(g) & (g >= min(xr)) & (g <= max(xr)) & (s >= min(yr)) & (s <= max(yr))


def fraction_on_line(g, s, comp_g, comp_s):
    """Fraction of the first component when projecting onto the line between two phasors."""
    from phasorpy.component import phasor_component_fraction

    return phasor_component_fraction(g, s, comp_g, comp_s)


def kmeans_phasor(g, s, k=2, n_iter=50, seed=0, weights=None):
    """Small k-means on (G, S) of finite pixels; labels -1 for invalid. Clusters are
    sorted by phase lifetime (cluster 0 = shortest)."""
    ok = np.isfinite(g) & np.isfinite(s)
    X = np.column_stack([g[ok], s[ok]])
    labels = -np.ones(g.shape, int)
    if X.shape[0] < k:
        return labels, np.zeros((0, 2))
    rng = np.random.default_rng(seed)
    w = None if weights is None else np.asarray(weights)[ok]
    # k-means++ init
    c = [X[rng.integers(X.shape[0])]]
    for _ in range(1, k):
        d = np.min(((X[:, None, :] - np.array(c)[None]) ** 2).sum(-1), axis=1)
        c.append(X[rng.choice(X.shape[0], p=d / d.sum())])
    c = np.array(c)
    for _ in range(n_iter):
        lab = np.argmin(((X[:, None, :] - c[None]) ** 2).sum(-1), axis=1)
        new = np.array([np.average(X[lab == j], axis=0, weights=None if w is None else w[lab == j])
                        if np.any(lab == j) else c[j] for j in range(k)])
        if np.allclose(new, c):
            break
        c = new
    # order by tau_phi = S / (G * omega) (monotone in S/G)
    order = np.argsort(c[:, 1] / np.maximum(c[:, 0], 1e-9))
    remap = np.empty(k, int)
    remap[order] = np.arange(k)
    labels[ok] = remap[lab]
    return labels, c[order]
