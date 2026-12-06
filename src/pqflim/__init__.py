"""pqflim: PicoQuant / SymPhoTime FLIM analysis (ptufile + phasorpy)."""

__version__ = '0.1.0'

from .fitting import IRF, FitResult, exgauss_irf, fit_exgauss_irf, irf_from_curve, reconv_fit, reconv_model
from .io import PtuData, detect_kind, load_dat, load_pck, load_pqres, load_ptu
from .phasor import (
    PhasorCalculator,
    PhasorResult,
    bin_image,
    filter_and_threshold,
    fraction_on_line,
    kmeans_phasor,
    mask_box,
    mask_circle,
    mask_polygon,
)
from .synthetic import synthetic_ptu

__all__ = [
    'IRF', 'FitResult', 'PhasorCalculator', 'PhasorResult', 'PtuData', 'bin_image', 'detect_kind',
    'exgauss_irf', 'filter_and_threshold', 'fit_exgauss_irf', 'fraction_on_line', 'irf_from_curve',
    'kmeans_phasor', 'load_dat', 'load_pck', 'load_pqres', 'load_ptu', 'mask_box', 'mask_circle',
    'mask_polygon', 'reconv_fit', 'reconv_model', 'synthetic_ptu',
]
