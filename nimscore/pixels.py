"""Pixel classes, sampling, and per-pixel spectra ready for fitting."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .cube import Cube
from .products import FIT_RANGE_UM, eligible_pixels

DAY_INCIDENCE_MAX = 80.0
EMISSION_MAX = 80.0


def pixel_class(cube: Cube) -> np.ndarray:
    """Class of every pixel, as strings (lines, samples).

    ``usable``    eligible, on the body, incidence and emission below 80 deg
    ``grazing``   eligible, on the body, incidence or emission of 80 deg or more
    ``off_limb``  eligible, line of sight misses the body
    ``no``        not eligible
    """
    elig = eligible_pixels(cube)
    hit = cube.on_target()
    inc = cube.plane("INCIDENCE_ANGLE")
    emi = cube.plane("EMISSION_ANGLE")
    good_geo = np.isfinite(inc) & np.isfinite(emi) & (inc < DAY_INCIDENCE_MAX) & (emi < EMISSION_MAX)
    out = np.full(elig.shape, "no", dtype=object)
    out[elig & ~hit] = "off_limb"
    out[elig & hit & ~good_geo] = "grazing"
    out[elig & hit & good_geo] = "usable"
    return out


def sample_pixels(mask: np.ndarray, n: int, seed: int) -> list[tuple[int, int]]:
    """Up to ``n`` (line, sample) positions drawn without replacement, sorted."""
    idx = np.argwhere(mask)
    if len(idx) > n:
        rng = np.random.default_rng(seed)
        idx = idx[np.sort(rng.choice(len(idx), size=n, replace=False))]
    return [(int(l), int(s)) for l, s in idx]


@dataclass
class Spectrum:
    line: int
    sample: int
    wl: np.ndarray  # valid bands inside the fit range, increasing wavelength
    y: np.ndarray  # I/F at those bands
    band: np.ndarray | None = None  # file-order band index of each entry


def spectrum(cube: Cube, line: int, sample: int, exclude=()) -> Spectrum:
    """Valid native bands of one pixel, sorted by wavelength.

    ``exclude`` is a sequence of (lo, hi) wavelength intervals to drop.
    """
    y = cube.core[:, line, sample].astype(float)
    wl = cube.wavelength
    keep = np.isfinite(y) & (wl >= FIT_RANGE_UM[0]) & (wl <= FIT_RANGE_UM[1])
    for lo, hi in exclude:
        keep &= ~((wl >= lo) & (wl < hi))
    order = np.argsort(wl[keep], kind="stable")
    idx = np.flatnonzero(keep)[order]
    return Spectrum(line, sample, wl[keep][order], y[keep][order], idx)
