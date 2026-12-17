"""Empirical per-band scatter from neighbouring samples.

For each band the second difference along the scan direction is taken,

    d = y[i] - (y[i-1] + y[i+1]) / 2,

which removes any locally linear change of the surface.  For independent
noise of standard deviation sigma, ``var(d) = 1.5 sigma^2``.  A robust scale
(1.4826 x median absolute deviation) is used so that a few sharp surface
boundaries do not set the result.

How to read it:

* In a tube (``ti``) the samples are the instrument's own, not resampled, so
  the value is noise plus whatever real contrast exists between adjacent
  footprints: an UPPER guide to the noise.
* In a mosaic (``ci``) neighbouring pixels share raw samples through the
  footprint averaging, so the value is biased LOW.
"""

from __future__ import annotations

import numpy as np

from .cube import Cube
from .products import eligible_pixels

MIN_TRIPLES = 30


def usable_mask(cube: Cube, max_angle: float = 80.0) -> np.ndarray:
    inc = cube.plane("INCIDENCE_ANGLE")
    emi = cube.plane("EMISSION_ANGLE")
    return (
        eligible_pixels(cube)
        & cube.on_target()
        & np.isfinite(inc)
        & np.isfinite(emi)
        & (inc < max_angle)
        & (emi < max_angle)
    )


def band_scatter(cube: Cube, mask: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Per-band robust scatter of second differences along the line axis.

    Returns arrays over bands in file order: ``sigma``, ``n`` (triples used)
    and ``signal`` (median core value over the pixels used).
    """
    mask = usable_mask(cube) if mask is None else mask
    core = np.where(mask[None], cube.core, np.nan).astype(float)
    d = core[:, 1:-1, :] - 0.5 * (core[:, :-2, :] + core[:, 2:, :])
    d = d.reshape(d.shape[0], -1)
    n = np.isfinite(d).sum(axis=1)
    sigma = np.full(d.shape[0], np.nan)
    ok = n >= MIN_TRIPLES
    if ok.any():
        with np.errstate(all="ignore"):
            med = np.nanmedian(d[ok], axis=1, keepdims=True)
            mad = np.nanmedian(np.abs(d[ok] - med), axis=1)
        sigma[ok] = 1.4826 * mad / np.sqrt(1.5)
    flat = core.reshape(core.shape[0], -1)
    signal = np.full(flat.shape[0], np.nan)
    has = np.isfinite(flat).any(axis=1)
    signal[has] = np.nanmedian(flat[has], axis=1)
    return {"sigma": sigma, "n": n, "signal": signal}


# ------------------------------------------------------------ noise model ---
def band_sigma_model(cube: Cube, frac: float = 0.05, floor: float = 0.005) -> np.ndarray:
    """Working scale per band (file order) for the v2 likelihood.

        sigma_b^2 = scatter_b^2 + (frac * signal_b)^2 + floor^2

    ``scatter_b`` is the second-difference scatter of :func:`band_scatter`
    (an upper guide in tubes, biased low in mosaics); bands with too few
    triples get zero there and rely on the other two terms.  ``signal_b`` is
    the product median I/F of the band, so ``frac`` is a relative calibration
    and model term (Cruz Mermy et al. bracket NIMS calibration at up to 10%).
    ``floor`` keeps the long-wavelength bands, where I/F is near zero, from
    receiving a near-infinite weight.  The scale depends on the band and the
    product, never on the pixel being fitted.
    """
    b = band_scatter(cube)
    scat = np.where(np.isfinite(b["sigma"]), b["sigma"], 0.0)
    sig = np.where(np.isfinite(b["signal"]), np.abs(b["signal"]), 0.0)
    return np.sqrt(scat**2 + (frac * sig) ** 2 + floor**2)
