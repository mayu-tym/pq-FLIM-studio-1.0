import numpy as np
import pytest

from pqflim import (PhasorCalculator, exgauss_irf, filter_and_threshold, fit_exgauss_irf, kmeans_phasor,
                    mask_circle, mask_polygon, reconv_fit, reconv_model, synthetic_ptu)
from pqflim.fitting import IRF

DT, PERIOD = 0.08, 25.0  # 312.5 bins per period (non-integer on purpose)
T = (np.arange(int(PERIOD / DT)) + 0.5) * DT


def _irf():
    t, w = exgauss_irf(2.5, 0.11, 0.12, DT)
    return IRF(t, w, 'test', {})


@pytest.mark.parametrize('taus,amps', [([0.7], [1.0]), ([4.0, 0.8], [0.3, 0.7]), ([5.0, 1.8, 0.5], [0.2, 0.3, 0.5])])
def test_phasor_calibration_matches_analytic(taus, amps):
    irf = _irf()
    calc = PhasorCalculator(T, PERIOD, irf, harmonics=(1, 2))
    sig = reconv_model([0, 0, *amps, *taus], T, irf.t_ns, irf.weights, PERIOD, len(taus))
    res = calc.compute(sig * 1e4)
    g, s = calc.model_phasor(taus, amps)
    assert np.allclose(res.real, g, atol=5e-4) and np.allclose(res.imag, s, atol=5e-4)


def test_background_correction():
    irf = _irf()
    calc = PhasorCalculator(T, PERIOD, irf)
    sig = reconv_model([0, 0, 1.0, 2.5], T, irf.t_ns, irf.weights, PERIOD, 1) * 1e4
    bg = 5.0
    res = calc.compute(sig + bg, bg_per_bin=bg)
    g, s = calc.model_phasor([2.5], [1.0])
    assert abs(res.real[0] - g[0]) < 5e-4 and abs(res.imag[0] - s[0]) < 5e-4


def test_reconv_fit_recovers_lifetimes():
    irf = _irf()
    rng = np.random.default_rng(1)
    y = reconv_model([0, 20.0, 3e4, 9e4, 4.0, 0.8], T, irf.t_ns, irf.weights, PERIOD, 2)
    fit = reconv_fit(T, rng.poisson(y), irf.t_ns, irf.weights, PERIOD, 2)
    assert np.allclose(fit.taus, [4.0, 0.8], rtol=0.03)
    assert 0.8 < fit.chi2r < 1.3


def test_blind_irf_fit():
    irf = _irf()
    rng = np.random.default_rng(2)
    y = reconv_model([0, 10.0, 2e4, 5e4, 4.5, 1.0], T, irf.t_ns, irf.weights, PERIOD, 2)
    irf_fit, fit = fit_exgauss_irf(T, rng.poisson(y), PERIOD, DT, ncomp=2)
    assert abs(irf_fit.params['t0_ns'] - 2.5) < 0.05
    assert np.allclose(fit.taus, [4.5, 1.0], rtol=0.05)


def test_synthetic_two_regions_kmeans():
    d = synthetic_ptu(ny=48, nx=48, photons_per_px=400, seed=3)
    irf = _irf()
    calc = PhasorCalculator(d.t_ns, d.period_ns, irf, harmonics=(1,))
    res = filter_and_threshold(calc.compute(d.hist.astype(float)), min_photons=50)
    labels, centers = kmeans_phasor(res.real[0], res.imag[0], k=2)
    # truth: inside the ellipse = long lifetime = cluster 1
    yy, xx = np.mgrid[:48, :48]
    inside = ((yy - 24) / (48 * 0.28)) ** 2 + ((xx - 24) / (48 * 0.38)) ** 2 < 1
    acc = np.mean((labels == 1) == inside)
    assert acc > 0.95


def test_masks():
    g = np.array([[0.5, 0.6], [0.7, np.nan]])
    s = np.array([[0.4, 0.4], [0.3, 0.3]])
    assert mask_circle(g, s, (0.5, 0.4), 0.05).sum() == 1
    m = mask_polygon(g, s, [0.55, 0.75, 0.75, 0.55], [0.25, 0.25, 0.45, 0.45])
    assert m.tolist() == [[False, True], [True, False]]
