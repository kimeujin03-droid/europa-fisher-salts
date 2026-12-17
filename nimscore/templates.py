"""Endmember templates and surrogate ("fake") templates.

The processed endmembers are CSV files with columns ``wavelength_um, value``
on a common 181-point grid (0.7-5.2 um, 0.025 um step).  They are evaluated at
the native NIMS band centres by linear interpolation; nothing is extrapolated.

Surrogates answer one question: is the improvement from adding a target
template larger than the improvement from adding *any* curve with the same
kind of structure?  Two families are built from the target itself.

``phase_randomized``  same amplitude spectrum (same smoothness and size),
                      random Fourier phases: the structure lands at random
                      wavelengths.
``circular_shifts``   the identical features, moved along the wavelength axis.

Both keep the target's straight-line part untouched; the fit has a free
intercept and slope, so only the detrended part carries information.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

H0_NAMES = (
    "ice",
    "ocean_salt",
    "sulfuric_acid_hydrate",
    "sulfur_so2",
    "h2o2",
    "rad_salt_proxy",
    "tholin_pah",
)
TARGET_NAME = "simple_organic"


@dataclass
class Library:
    grid: np.ndarray  # (n_grid,) micrometres, increasing
    values: dict[str, np.ndarray]  # name -> (n_grid,)

    def at(self, names, wavelengths: np.ndarray) -> np.ndarray:
        """Templates evaluated at ``wavelengths``; shape (n_wavelengths, n_names)."""
        wl = np.asarray(wavelengths, dtype=float)
        if wl.min() < self.grid[0] - 1e-9 or wl.max() > self.grid[-1] + 1e-9:
            raise ValueError("wavelengths outside the template grid; mask them first")
        return np.column_stack([np.interp(wl, self.grid, self.values[n]) for n in names])

    def curve_at(self, curve: np.ndarray, wavelengths: np.ndarray) -> np.ndarray:
        """Any curve defined on the grid, evaluated at ``wavelengths``."""
        return np.interp(np.asarray(wavelengths, dtype=float), self.grid, curve)


def load_library(folder: str | Path) -> Library:
    folder = Path(folder)
    grid = None
    values: dict[str, np.ndarray] = {}
    for f in sorted(folder.glob("*.csv")):
        df = pd.read_csv(f, usecols=["wavelength_um", "value"]).sort_values("wavelength_um")
        w = df["wavelength_um"].to_numpy(float)
        if grid is None:
            grid = w
        elif w.shape != grid.shape or not np.allclose(w, grid, atol=1e-9):
            raise ValueError(f"{f.name}: wavelength grid differs from the other endmembers")
        values[f.stem] = df["value"].to_numpy(float)
    if grid is None:
        raise FileNotFoundError(f"no endmember CSV files in {folder}")
    return Library(grid=grid, values=values)


# ------------------------------------------------------------ surrogates ----
def _detrend(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.arange(v.size, dtype=float)
    line = np.polyval(np.polyfit(x, v, 1), x)
    return line, v - line


def phase_randomized(v: np.ndarray, n: int, seed: int) -> np.ndarray:
    """``n`` surrogates with the amplitude spectrum of ``v``; shape (n, v.size)."""
    rng = np.random.default_rng(seed)
    line, d = _detrend(np.asarray(v, dtype=float))
    amp = np.abs(np.fft.rfft(d))
    out = np.empty((n, v.size))
    for i in range(n):
        phase = rng.uniform(0.0, 2.0 * np.pi, amp.size)
        phase[0] = 0.0
        spec = amp * np.exp(1j * phase)
        if v.size % 2 == 0:
            spec[-1] = amp[-1] * np.sign(np.cos(phase[-1]) or 1.0)
        out[i] = line + np.fft.irfft(spec, n=v.size)
    return out


def circular_shifts(v: np.ndarray, min_shift: int = 6) -> np.ndarray:
    """Every circular shift of the detrended curve by at least ``min_shift`` points."""
    line, d = _detrend(np.asarray(v, dtype=float))
    shifts = range(min_shift, v.size - min_shift + 1)
    return np.stack([line + np.roll(d, k) for k in shifts])
