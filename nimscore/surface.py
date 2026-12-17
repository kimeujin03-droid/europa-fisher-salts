"""Surface-state-marginalised profile MAP score.

For a hypothesis z (a family of endmember mixtures), a surface state j and a
bank vector w, the template on the 181-point grid is

    m   = sum_k w_k e_k                         e_k min-max normalised
    B   = clip(1 - m, 0, 0.95)
    U_j = 1 - clip(B [1 + 0.28 log(1 + d_j/20)] (1 - 0.45 phi_j), 1e-4, 0.97)
    F_j = clip(U_j (1 + rho_j x*), 1e-4, 1.5),  x* = clip((lam - 2.95)/2.25, -1, 1)

and the predicted I/F at the native bands is  mu = s T + a0 + a1 x,
x = (lam - 2.95)/2.25, with T the transformed curve interpolated linearly.

    V_zjw = max_{s>0,a0,a1} { log p(y | ...) + log p(s) + log p(a0) + log p(a1) }
    L_zj  = max_{w in bank_z} { V_zjw + log p(w | z) }
    Q_z   = log sum_j pi_j exp(L_zj)

The likelihood is a product of Student-t densities (nu = 4, scale 0.02 I/F).
Everything here stores V_zjw, so that the bank term, the state weights pi_j
and fixed-state baselines are all applied afterwards without refitting.

State index 0 is the untransformed linear mixture (T = m); it is a reference,
not one of the eight states.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import lgamma, log, pi

import numpy as np
from scipy.special import gammaln, logsumexp

from .templates import Library

NU = 4.0
SIGMA = 0.02
X_CENTER, X_HALF = 2.95, 2.25

# (d, phi, rho): the eight states, in this order.
STATES: tuple[tuple[float, float, float], ...] = tuple(
    (d, phi, rho) for d in (15.0, 60.0) for phi in (0.15, 0.45) for rho in (-0.04, 0.04)
)
STATE_LABELS = ("linear",) + tuple(f"d{int(d)}_phi{phi:.2f}_rho{rho:+.2f}" for d, phi, rho in STATES)
N_STATES = len(STATES)

# Component ranges of each hypothesis (fractions before normalisation).  These
# are the ranges of the forward model in the public June code.
HYPOTHESES: dict[str, dict[str, tuple[float, float]]] = {
    "z1_ocean_organic": {
        "ice": (0.35, 0.65),
        "ocean_salt": (0.18, 0.40),
        "simple_organic": (0.020, 0.090),
    },
    "z2_ocean_nonorganic": {
        "ice": (0.45, 0.72),
        "ocean_salt": (0.20, 0.45),
        "simple_organic": (0.0, 0.030),
    },
    "z3_radiation_mimic": {
        "ice": (0.35, 0.65),
        "ocean_salt": (0.16, 0.38),
        "simple_organic": (0.020, 0.090),
        "sulfuric_acid_hydrate": (0.12, 0.28),
        "sulfur_so2": (0.03, 0.13),
        "h2o2": (0.00, 0.08),
        "rad_salt_proxy": (0.08, 0.22),
    },
    "z4_exogenic_organic": {
        "ice": (0.38, 0.68),
        "tholin_pah": (0.14, 0.34),
        "ocean_salt": (0.04, 0.18),
        "simple_organic": (0.015, 0.070),
    },
    "z5_noise_artifact": {
        "ice": (0.55, 0.90),
        "ocean_salt": (0.00, 0.08),
        "simple_organic": (0.00, 0.035),
    },
    # Control 1: z3 with the ice range raised so that the normalised ice share
    # of the class mean equals that of z1 (0.592).  Separates "radiation
    # components present" from "less ice in the centre".
    "z3c_ice_matched": {
        "ice": (1.000, 1.304),
        "ocean_salt": (0.16, 0.38),
        "simple_organic": (0.020, 0.090),
        "sulfuric_acid_hydrate": (0.12, 0.28),
        "sulfur_so2": (0.03, 0.13),
        "h2o2": (0.00, 0.08),
        "rad_salt_proxy": (0.08, 0.22),
    },
    # Control 2: z3 with its four radiation components replaced by
    # phase-randomised surrogates of the same curves (same smoothness and
    # amplitude, features at random wavelengths).  Measures what four extra
    # curves of this kind buy without the specific spectral shapes.
    "z3s_surrogate": {
        "ice": (0.35, 0.65),
        "ocean_salt": (0.16, 0.38),
        "simple_organic": (0.020, 0.090),
        "sur_sulfuric_acid_hydrate": (0.12, 0.28),
        "sur_sulfur_so2": (0.03, 0.13),
        "sur_h2o2": (0.00, 0.08),
        "sur_rad_salt_proxy": (0.08, 0.22),
    },
}
Z_NAMES = tuple(HYPOTHESES)
Z_BASE = Z_NAMES[:5]
Z_CONTROLS = Z_NAMES[5:]
SURROGATE_SEED = 20261126
# Wider state grid for the edge test (state 5 sits on the corner of the base grid).
STATES_WIDE: tuple[tuple[float, float, float], ...] = tuple(
    (d, phi, rho) for d in (15.0, 60.0, 120.0, 240.0) for phi in (0.15, 0.45) for rho in (-0.04, 0.04)
)
CLIP_MAX = 0.97
BANK_SIZE = 25
CONCENTRATION = 30.0
BANK_SEED = 20261113


@dataclass(frozen=True)
class Prior:
    """Priors on the continuous parameters.  ``s_coordinate`` selects the
    coordinate in which the brightness density is written: ``"s"`` gives the
    log-normal density of s, ``"log_s"`` the normal density of ln s."""

    ln_s_mean: float = -2.323
    ln_s_sd: float = 0.70
    a0_sd: float = 0.010
    a1_sd: float = 0.003
    s_coordinate: str = "s"


PRIOR = Prior()


# ------------------------------------------------------------------ bank ----
def class_mean(z: str, center: str = "mid", ice_shift: float = 0.0) -> tuple[tuple[str, ...], np.ndarray]:
    """Component names and the normalised centre mixture of hypothesis z.

    ``center`` picks the point of each input range used before normalising:
    "mid" (the paper's default), "lo" or "hi" (all lower or all upper ends,
    a boundary shift), or "flat" (equal shares, i.e. the centre of the
    simplex, ignoring the ranges).  ``ice_shift`` is added to the ice input
    (both ends) before normalising.  The defaults reproduce the original bank.
    """
    names = tuple(HYPOTHESES[z])
    if center == "flat":
        return names, np.full(len(names), 1.0 / len(names))
    pick = {"mid": lambda lo, hi: 0.5 * (lo + hi), "lo": lambda lo, hi: lo, "hi": lambda lo, hi: hi}[center]
    mid = np.array([pick(lo, hi) + (ice_shift if n == "ice" else 0.0) for n, (lo, hi) in HYPOTHESES[z].items()])
    mid = np.clip(mid, 1e-3, None)  # "lo" puts some minor components at zero
    return names, mid / mid.sum()


def dirichlet_alpha(z: str, concentration: float = CONCENTRATION) -> np.ndarray:
    return concentration * class_mean(z)[1]


def log_dirichlet(w: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Normalised Dirichlet log-density at the rows of ``w`` (simplex coordinates)."""
    w = np.atleast_2d(w)
    return gammaln(alpha.sum()) - gammaln(alpha).sum() + ((alpha - 1.0) * np.log(w)).sum(axis=1)


@dataclass
class Bank:
    z: str
    names: tuple[str, ...]
    alpha: np.ndarray
    weights: np.ndarray  # (BANK_SIZE, n_components), rows sum to one
    log_prior: np.ndarray  # (BANK_SIZE,)


def make_bank(z: str, concentration: float = CONCENTRATION, seed: int = BANK_SEED, size: int = BANK_SIZE,
              center: str = "mid", ice_shift: float = 0.0) -> Bank:
    """The class mean followed by ``size - 1`` Dirichlet draws.  With
    ``center="flat"`` the draws come from the uniform Dirichlet(1, ..., 1)
    whatever ``concentration`` is."""
    names, mean = class_mean(z, center, ice_shift)
    alpha = np.ones(len(names)) if center == "flat" else concentration * mean
    rng = np.random.default_rng([seed, Z_NAMES.index(z)])
    draws = rng.dirichlet(alpha, size=size - 1)
    draws = np.clip(draws, 1e-12, None)
    draws /= draws.sum(axis=1, keepdims=True)
    w = np.vstack([mean, draws])
    return Bank(z, names, alpha, w, log_dirichlet(w, alpha))


# ------------------------------------------------------------- templates ----
def minmax(v: np.ndarray) -> np.ndarray:
    return (v - v.min()) / (v.max() - v.min())


def state_transform(
    m: np.ndarray, grid: np.ndarray, state: tuple[float, float, float], clip_max: float = CLIP_MAX
) -> np.ndarray:
    """Apply one surface state to mixture curves ``m`` (..., n_grid)."""
    d, phi, rho = state
    xs = np.clip((grid - X_CENTER) / X_HALF, -1.0, 1.0)
    b = np.clip(1.0 - m, 0.0, 0.95)
    u = 1.0 - np.clip(b * (1.0 + 0.28 * np.log(1.0 + d / 20.0)) * (1.0 - 0.45 * phi), 1e-4, clip_max)
    return np.clip(u * (1.0 + rho * xs), 1e-4, 1.5)


@dataclass
class TemplateSet:
    """All templates on the grid: (n_z, 1 + N_STATES, BANK_SIZE, n_grid)."""

    grid: np.ndarray
    curves: np.ndarray
    banks: tuple[Bank, ...]
    z_names: tuple[str, ...] = Z_BASE
    states: tuple[tuple[float, float, float], ...] = STATES

    @property
    def log_prior(self) -> np.ndarray:
        """Dirichlet log-density of the bank vectors, (n_z, BANK_SIZE)."""
        return np.stack([b.log_prior for b in self.banks])

    def at(self, wavelengths: np.ndarray) -> np.ndarray:
        """Flattened templates at the band centres: (n_templates, n_bands)."""
        wl = np.asarray(wavelengths, dtype=float)
        if wl.min() < self.grid[0] - 1e-9 or wl.max() > self.grid[-1] + 1e-9:
            raise ValueError("wavelengths outside the template grid; mask them first")
        i = np.clip(np.searchsorted(self.grid, wl, side="right") - 1, 0, self.grid.size - 2)
        f = (wl - self.grid[i]) / (self.grid[i + 1] - self.grid[i])
        flat = self.curves.reshape(-1, self.grid.size)
        return flat[:, i] * (1.0 - f) + flat[:, i + 1] * f

    @property
    def shape(self) -> tuple[int, int, int]:
        return self.curves.shape[:3]


def surrogate_components(lib: Library, seed: int = SURROGATE_SEED) -> dict[str, np.ndarray]:
    """Phase-randomised, min-max normalised copies of the four radiation curves."""
    from .templates import phase_randomized

    out = {}
    for k, name in enumerate(("sulfuric_acid_hydrate", "sulfur_so2", "h2o2", "rad_salt_proxy")):
        out["sur_" + name] = minmax(phase_randomized(minmax(lib.values[name]), 1, seed + k)[0])
    return out


def build_templates(
    lib: Library,
    concentration: float = CONCENTRATION,
    seed: int = BANK_SEED,
    z_names: tuple[str, ...] = Z_BASE,
    states: tuple[tuple[float, float, float], ...] = STATES,
    bank_size: int = BANK_SIZE,
    clip_max: float = CLIP_MAX,
    center: str = "mid",
    ice_shift: float = 0.0,
) -> TemplateSet:
    """Templates (n_z, 1 + n_states, bank_size, n_grid).  The defaults give the
    original five hypotheses, eight states and 25 bank vectors exactly."""
    e = {k: minmax(v) for k, v in lib.values.items()}
    if any(n.startswith("sur_") for z in z_names for n in HYPOTHESES[z]):
        e.update(surrogate_components(lib))
    banks = tuple(make_bank(z, concentration, seed, bank_size, center, ice_shift) for z in z_names)
    out = np.empty((len(banks), 1 + len(states), bank_size, lib.grid.size))
    for iz, bank in enumerate(banks):
        m = bank.weights @ np.stack([e[n] for n in bank.names])
        out[iz, 0] = m
        for j, st in enumerate(states, 1):
            out[iz, j] = state_transform(m, lib.grid, st, clip_max)
    return TemplateSet(lib.grid, out, banks, tuple(z_names), tuple(states))


# ------------------------------------------------------------ profile fit ---
_T_CONST = lgamma((NU + 1.0) / 2.0) - lgamma(NU / 2.0) - 0.5 * log(NU * pi)


def _solve_log_s(A, B, sigma, prior: Prior):
    """Maximiser over t = ln s of  -(A e^{2t}/2 - B e^t)/sigma^2 + log p(s).

    Bracketing bisection on the derivative; the bracket is chosen inside the
    region where the objective is concave whenever the data term dominates.
    """
    mu, tau2 = prior.ln_s_mean, prior.ln_s_sd**2
    jac = 1.0 if prior.s_coordinate == "s" else 0.0
    s2 = sigma * sigma

    def deriv(t):
        s = np.exp(t)
        return (B * s - A * s * s) / s2 - jac - (t - mu) / tau2

    pos = B > 0
    safe_B = np.where(pos, B, 1.0)
    t_peak = np.where(pos, np.log(safe_B / A), -np.inf)
    hi = np.maximum(t_peak, mu) + 5.0
    lo = np.full_like(hi, -30.0)
    t_half = t_peak - log(2.0)
    use = pos & (deriv(np.where(pos, t_half, 0.0)) > 0)
    lo = np.where(use, t_half, lo)
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        up = deriv(mid) > 0
        lo = np.where(up, mid, lo)
        hi = np.where(up, hi, mid)
    return 0.5 * (lo + hi)


def log_prior_continuous(s, a0, a1, prior: Prior = PRIOR):
    t = np.log(s)
    lp = -0.5 * ((t - prior.ln_s_mean) / prior.ln_s_sd) ** 2 - log(prior.ln_s_sd) - 0.5 * log(2 * pi)
    if prior.s_coordinate == "s":
        lp = lp - t
    lp = lp - 0.5 * (a0 / prior.a0_sd) ** 2 - log(prior.a0_sd) - 0.5 * log(2 * pi)
    lp = lp - 0.5 * (a1 / prior.a1_sd) ** 2 - log(prior.a1_sd) - 0.5 * log(2 * pi)
    return lp


def log_likelihood(y, x, T, s, a0, a1, sigma=SIGMA):
    """Student-t log-likelihood for each template row; also returns residuals.

    ``sigma`` is a scalar or one scale per band."""
    r = y[None, :] - s[:, None] * T - a0[:, None] - a1[:, None] * x[None, :]
    sig = np.broadcast_to(np.asarray(sigma, dtype=float), y.shape)
    ll = y.size * _T_CONST - np.log(sig).sum() - 0.5 * (NU + 1.0) * np.log1p((r / sig) ** 2 / NU).sum(axis=1)
    return ll, r


@dataclass
class ProfileFit:
    value: np.ndarray  # V: log-likelihood + log-priors at the maximum, (n_templates,)
    s: np.ndarray
    a0: np.ndarray
    a1: np.ndarray
    rmse: np.ndarray
    n_iter: np.ndarray


def profile_fit(
    y: np.ndarray,
    wl: np.ndarray,
    T: np.ndarray,
    prior: Prior = PRIOR,
    sigma=SIGMA,
    start: str | tuple = "gaussian",
    max_iter: int = 400,
    tol: float = 1e-9,
) -> ProfileFit:
    """Maximise over (s, a0, a1) for every row of ``T`` at once.

    EM for the Student-t scale mixture: given the band weights the problem is
    a penalised least squares in (a0, a1) for fixed s, and one-dimensional in
    s after eliminating them.  Each M-step is exact, so the objective cannot
    decrease.

    ``start`` is ``"gaussian"`` (all band weights one), ``"prior"`` (weights
    from the prior-median brightness with no continuum) or a tuple
    ``(s, a0, a1)`` of arrays.

    ``sigma`` is a scalar or one scale per band.  Internally every sum carries
    the band precision 1/sigma_b^2, so the s-step works on the unit scale.
    """
    y = np.asarray(y, dtype=float)
    x = (np.asarray(wl, dtype=float) - X_CENTER) / X_HALF
    M = T.shape[0]
    sig = np.broadcast_to(np.asarray(sigma, dtype=float), y.shape)
    prec = 1.0 / sig**2
    lam0 = 1.0 / prior.a0_sd**2
    lam1 = 1.0 / prior.a1_sd**2
    xx, xy = x * x, x * y

    if isinstance(start, str) and start == "gaussian":
        u_first = None
        s = np.full(M, np.exp(prior.ln_s_mean))
        a0 = np.zeros(M)
        a1 = np.zeros(M)
    elif isinstance(start, str) and start == "prior":
        u_first = False
        s = np.full(M, np.exp(prior.ln_s_mean))
        a0 = np.zeros(M)
        a1 = np.zeros(M)
    else:
        u_first = False
        s, a0, a1 = (np.array(v, dtype=float, copy=True) for v in start)

    n_iter = np.zeros(M, dtype=int)
    active = np.arange(M)
    Ta = T
    for it in range(max_iter):
        sa, a0a, a1a = s[active], a0[active], a1[active]
        if it == 0 and u_first is None:
            u = np.broadcast_to(prec, Ta.shape)
        else:
            r = y[None, :] - sa[:, None] * Ta - a0a[:, None] - a1a[:, None] * x[None, :]
            u = (NU + 1.0) / (NU + (r / sig) ** 2) * prec
        uT = u * Ta
        Su, Sux, Suxx = u.sum(axis=1), u @ x, u @ xx
        Suy, Suxy = u @ y, u @ xy
        SuT, SuTx, SuTy = uT.sum(axis=1), uT @ x, uT @ y
        SuTT = np.einsum("ij,ij->i", uT, Ta)
        # Eliminate (a0, a1): 2x2 system with ridge terms from their priors.
        h00, h01, h11 = Su + lam0, Sux, Suxx + lam1
        det = h00 * h11 - h01 * h01
        # a = P - s * R
        P0 = (h11 * Suy - h01 * Suxy) / det
        P1 = (h00 * Suxy - h01 * Suy) / det
        R0 = (h11 * SuT - h01 * SuTx) / det
        R1 = (h00 * SuTx - h01 * SuT) / det
        A = SuTT - SuT * R0 - SuTx * R1
        B = SuTy - SuT * P0 - SuTx * P1
        A = np.maximum(A, 1e-300)
        s_new = np.exp(_solve_log_s(A, B, 1.0, prior))
        a0_new = P0 - s_new * R0
        a1_new = P1 - s_new * R1
        step = np.maximum.reduce(
            [np.abs(s_new - sa) / (np.abs(s_new) + 1e-6), np.abs(a0_new - a0a), np.abs(a1_new - a1a)]
        )
        s[active], a0[active], a1[active] = s_new, a0_new, a1_new
        n_iter[active] = it + 1
        done = step < tol
        if it > 0 and done.any():
            keep = ~done
            if not keep.any():
                break
            # Compacting copies the template block, so do it only when it pays.
            if keep.sum() < 0.7 * active.size:
                active = active[keep]
                Ta = Ta[keep]

    ll, r = log_likelihood(y, x, T, s, a0, a1, sigma)
    value = ll + log_prior_continuous(s, a0, a1, prior)
    return ProfileFit(value, s, a0, a1, np.sqrt(np.mean(r * r, axis=1)), n_iter)


def start_point(kind: str, y: np.ndarray, T: np.ndarray, prior: Prior = PRIOR):
    """A named starting point for :func:`profile_fit`.

    ``gaussian`` and ``prior`` are passed through.  ``bright`` and ``dark``
    scale each template to the brightest fifth or the darker half of the
    bands, with no continuum.  ``random:<seed>`` draws s, a0, a1 at random.
    """
    if kind in ("gaussian", "prior"):
        return kind
    M = T.shape[0]
    zero = np.zeros(M)
    if kind in ("bright", "dark"):
        m = y >= np.quantile(y, 0.8) if kind == "bright" else y <= np.quantile(y, 0.5)
        s0 = np.maximum((T[:, m] * y[m]).sum(axis=1) / (T[:, m] ** 2).sum(axis=1), 1e-3)
        return s0, zero, zero
    if kind.startswith("random:"):
        rng = np.random.default_rng([int(kind.split(":")[1]), int(abs(y).sum() * 1e6) % (2**31)])
        return np.exp(rng.normal(-1.5, 1.2, M)), rng.normal(0, 0.05, M), rng.normal(0, 0.05, M)
    raise ValueError(f"unknown start {kind!r}")


def objective(theta, y, wl, T_row, prior: Prior = PRIOR, sigma: float = SIGMA) -> float:
    """The profiled objective for one template at theta = (ln s, a0, a1)."""
    x = (np.asarray(wl, dtype=float) - X_CENTER) / X_HALF
    s = np.exp(theta[0])
    ll, _ = log_likelihood(
        np.asarray(y, float), x, T_row[None, :], np.array([s]), np.array([theta[1]]), np.array([theta[2]]), sigma
    )
    return float(ll[0] + log_prior_continuous(np.array([s]), theta[1], theta[2], prior)[0])


# --------------------------------------------------------------- scoring ----
def state_scores(V: np.ndarray, log_prior_w: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """L_zj and the index of the maximising bank vector.

    ``V`` has shape (..., n_z, 1 + N_STATES, BANK_SIZE).  With
    ``log_prior_w`` (n_z, BANK_SIZE) the Dirichlet density is added before the
    maximum; with ``None`` every bank vector counts the same.
    """
    obj = V if log_prior_w is None else V + log_prior_w[:, None, :]
    return obj.max(axis=-1), obj.argmax(axis=-1)


def marginal_score(L: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """Q_z = log sum_j pi_j exp(L_zj) over the states (index 1.. of L; index 0
    is the untransformed mixture and is left out)."""
    Ls = L[..., 1:]
    n = Ls.shape[-1]
    if weights is None:
        weights = np.full(n, 1.0 / n)
    weights = np.asarray(weights, dtype=float)
    if weights.shape[-1] != n or not np.allclose(weights.sum(axis=-1), 1.0):
        raise ValueError(f"state weights must have {n} entries summing to one")
    return logsumexp(Ls, b=weights, axis=-1)


__all__ = [
    "BANK_SIZE",
    "CONCENTRATION",
    "HYPOTHESES",
    "N_STATES",
    "PRIOR",
    "Prior",
    "STATES",
    "STATE_LABELS",
    "TemplateSet",
    "Z_NAMES",
    "build_templates",
    "class_mean",
    "log_dirichlet",
    "make_bank",
    "marginal_score",
    "objective",
    "profile_fit",
    "start_point",
    "state_scores",
    "state_transform",
]
