"""Synthetic spectra with band-correlated Gaussian noise: Sigma = s_b s_b' [(1-eta) delta + eta exp(-|dl|/ell)]."""
import numpy as np
ETA, ELL = 0.55, 0.05


def corr_noise(wl, sigma, rng, eta=ETA, ell=ELL):
    wl = np.asarray(wl, float); C = (1 - eta) * np.eye(wl.size) + eta * np.exp(-np.abs(wl[:, None] - wl[None, :]) / ell)
    Lc = np.linalg.cholesky(C + 1e-10 * np.eye(wl.size))
    return np.asarray(sigma) * (Lc @ rng.standard_normal(wl.size))


def state_phi(P, w, T, Dice, Dnic, c, s=1.0, a0=0.0, a1=0.0, wmin=1e-6):
    """phi for Problem P from physical values (w over P.parts)."""
    w = np.maximum(np.asarray(w, float), wmin); w /= w.sum(); u = np.clip((T - P.Tlo) / (P.Thi - P.Tlo), 1e-4, 1 - 1e-4)
    c = np.clip(c, 1e-4, 1 - 1e-4)
    return np.r_[np.log(w[1:] / w[0]), np.log(u / (1 - u)), np.log(Dice), np.log(Dnic), np.log(c / (1 - c)), np.log(s), a0, a1]
