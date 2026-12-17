"""Forward model, priors and MAP for one pixel (E1), held-out-band gain (E2).

Theta = {w, T, D_ice, D_nic, c, eta=(s, a0, a1)}; w = [(1 - f) w_bg, f q] with w_bg over (ice, SAO),
f = total salt fraction (H1 only), q = composition inside the salts. "ice" = crystalline + amorphous with
crystalline fraction c. Environment = (T, D_ice, D_nic, c).
Absolute I/F: Hapke equivalent-slab SSA, intimate mixing with w/D weights, isotropic phase, H functions
(Hapke 2012), Gaussian line spread FWHM 0.025 um, then s * r + a0 + a1 x.
Priors: w_bg ~ Dir(1 + kappa m), f ~ Beta(1, 4), q ~ Dir(1), u_T ~ Beta(a, b) on [Tlo, Thi],
ln D_ice ~ N(ln 200, 1), ln D_nic ~ N(ln 50, 1), c ~ Beta(4, 2), ln s ~ N(0, .25), a0, a1 ~ N(0, .02)."""
from __future__ import annotations
import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln
from . import optics

L = optics.build()
GRID = L["grid"]; TS = L["TS"]
ICE_N, ICE_LK = L["ice"][0], np.log(L["ice"][1])
AM_N, AM_LK = L["amorph"][0], np.log(L["amorph"][1])
FIX = {k: (v[0], v[1]) for k, v in L["fixed"].items()}
BG = ("ice", "sao"); SALTS = optics.SALTS
PARTS = {"H0": BG, "H1": BG + SALTS}
FWHM = 0.025; NU = 4.0; XC, XH = 1.90, 0.60; BAND_MIN = optics.BAND_MIN
TLO, THI = TS[0], TS[-1]
F_AB = (1.0, 4.0)


def ssa(n, k, D_um):
    Se = ((n - 1) ** 2 + k**2) / ((n + 1) ** 2 + k**2) + 0.05
    Si = 1 - 4 / (n * (n + 1) ** 2)
    Deff = (2.0 / 3.0) * (n**2 - np.maximum(n**2 - 1, 0) ** 1.5 / n) * D_um
    Th = np.exp(-4 * np.pi * k / GRID * Deff)
    return np.clip(Se + (1 - Se) * (1 - Si) * Th / (1 - Si * Th), 0, 1 - 1e-9)


def ice_nk(T):
    x = np.clip((np.asarray(T, float) - TLO) / 10.0, 0, len(TS) - 1 - 1e-9); j = x.astype(int); f = (x - j)[:, None]
    n = (1 - f) * ICE_N[j] + f * ICE_N[j + 1]; lk = (1 - f) * ICE_LK[j] + f * ICE_LK[j + 1]
    nA = (1 - f) * AM_N[j] + f * AM_N[j + 1]; lkA = (1 - f) * AM_LK[j] + f * AM_LK[j + 1]
    return n, np.exp(lk), nA, np.exp(lkA)


def H(x, w):
    g = np.sqrt(1 - w); r0 = (1 - g) / (1 + g); x = np.maximum(x, 1e-6)
    return 1.0 / (1 - w * x * (r0 + (1 - 2 * r0 * x) / 2 * np.log((1 + x) / x)))


def radiance_factor(w, inc, emi):
    mu0, mu = np.cos(np.radians(inc)), np.cos(np.radians(emi))
    return w / 4 * mu0 / (mu0 + mu) * (H(mu0, w) * H(mu, w))  # isotropic phase: p + HH - 1 = HH


def reflectance(w_parts, parts, T, Dice, Dnic, c, inc, emi, ls=False, mix="intimate", kscale=None):
    """Batch over P parameter sets: w_parts (P, K) over parts. Returns r on GRID (P, L).
    mix="intimate": w/D-weighted single-scattering albedo, one H-function evaluation (eq. mix).
    mix="areal": linear (checkerboard) mixing, r = sum_k w_k r_k; the ice patch keeps crystalline/amorphous intimate.
    kscale: {component: factor} multiplying the absorption coefficient of fixed (non-ice) components."""
    P = w_parts.shape[0]
    n, k, nA, kA = ice_nk(T)
    wi = w_parts[:, [0]]; Di = Dice[:, None]; Dn = Dnic[:, None]
    ks = kscale or {}
    if mix == "areal":
        w_ice = c[:, None] * ssa(n, k, Di) + (1 - c[:, None]) * ssa(nA, kA, Di)
        r = wi * radiance_factor(w_ice, inc, emi)
        for j, p in enumerate(parts[1:], start=1):
            nn, kk = FIX[p]; r = r + w_parts[:, [j]] * radiance_factor(ssa(nn[None], kk[None] * ks.get(p, 1.0), Dn), inc, emi)
    else:
        num = (c[:, None] * wi / Di) * ssa(n, k, Di) + ((1 - c[:, None]) * wi / Di) * ssa(nA, kA, Di); den = wi / Di
        for j, p in enumerate(parts[1:], start=1):
            nn, kk = FIX[p]; wj = w_parts[:, [j]]
            num = num + (wj / Dn) * ssa(nn[None], kk[None] * ks.get(p, 1.0), Dn); den = den + wj / Dn
        r = radiance_factor(num / np.maximum(den, 1e-30), inc, emi)
    if ls:
        mu0, mu = np.cos(np.radians(inc)), np.cos(np.radians(emi)); r = r / (mu0 / (mu0 + mu))
    return r


def instrument(wl):
    s = FWHM / 2.3548; wl = np.asarray(wl, float)
    W = np.exp(-0.5 * ((wl[:, None] - GRID[None, :]) / s) ** 2)
    return W / W.sum(1, keepdims=True)


def _softmax0(z):
    z = np.concatenate([np.zeros((z.shape[0], 1)), z], 1); e = np.exp(z - z.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)


class Problem:
    """One spectrum, one hypothesis.  Composition with non-negative bounded weights so that MAP fractions can be
    exactly zero:  phi = [v_ice, v_sao, (H1: f, v_salt (Ks))] + [logit u_T, ln Dice, ln Dnic, logit c, ln s, a0, a1],
    w_bg = v_bg / sum v_bg, q = v_salt / sum v_salt (scale fixed by a quadratic penalty on the sums).
    Temperature prior: kernel density (bandwidth TBW) of thermal-model samples Tsamp, or Beta(Tab) on [Tlo, Thi]."""
    TBW = 2.0

    def __init__(self, wl, y, sigma, inc, emi, ls, h, Tsamp=None, Tlo=None, Thi=None, Tab=(1.0, 1.0), m_bg=(0.5, 0.5), kappa=0.0,
                 lnD=(np.log(200.0), 1.0, np.log(50.0), 1.0), c_ab=(4.0, 2.0), s_sd=0.25, a_sd=0.02, mix="intimate", kscale=None):
        wl = np.asarray(wl, float); keep = wl >= BAND_MIN
        self.wl, self.y, self.sg = wl[keep], np.asarray(y, float)[keep], np.asarray(sigma, float)[keep]
        self.inc, self.emi, self.ls, self.h = inc, emi, ls, h
        self.mix, self.kscale = mix, kscale
        self.parts = PARTS[h]; self.K = len(self.parts); self.salt = h == "H1"; self.Ks = len(SALTS)
        if Tsamp is not None:
            Ts = np.asarray(Tsamp, float); Ts = Ts[np.isfinite(Ts)]; self.Ts = Ts
            self.Tlo = max(TLO, Ts.min() - 3 * self.TBW); self.Thi = min(THI, Ts.max() + 3 * self.TBW)
            if self.Thi - self.Tlo < 4: self.Tlo, self.Thi = max(TLO, self.Thi - 4), min(THI, self.Tlo + 4)
        else:
            self.Ts = None; self.Tlo, self.Thi = Tlo, Thi
        self.Tab = Tab
        m = np.asarray(m_bg, float); self.alpha = 1.0 + kappa * m / m.sum()
        self.lnD, self.c_ab, self.s_sd, self.a_sd = lnD, c_ab, s_sd, a_sd
        self.M = instrument(self.wl); self.x = (self.wl - XC) / XH
        self.mask = np.isfinite(self.y) & np.isfinite(self.sg)
        self.cnu = gammaln((NU + 1) / 2) - gammaln(NU / 2) - 0.5 * np.log(NU * np.pi)
        self.nc = 2 + (1 + self.Ks if self.salt else 0)
        self.dim = self.nc + 7

    def unpack(self, Phi):
        Phi = np.atleast_2d(Phi); P = Phi.shape[0]
        vb = Phi[:, :2]; wbg = vb / np.maximum(vb.sum(1, keepdims=True), 1e-12); j = 2
        if self.salt:
            f = Phi[:, 2]; vq = Phi[:, 3:3 + self.Ks]; q = vq / np.maximum(vq.sum(1, keepdims=True), 1e-12); j = 3 + self.Ks
            w = np.concatenate([(1 - f)[:, None] * wbg, f[:, None] * q], 1)
        else:
            f = np.zeros(P); q = vq = None; w = wbg
        u = 1 / (1 + np.exp(-Phi[:, j])); T = self.Tlo + (self.Thi - self.Tlo) * u
        Dice, Dnic = np.exp(Phi[:, j + 1]), np.exp(Phi[:, j + 2]); c = 1 / (1 + np.exp(-Phi[:, j + 3]))
        s, a0, a1 = np.exp(Phi[:, j + 4]), Phi[:, j + 5], Phi[:, j + 6]
        return dict(w=w, wbg=wbg, f=f, q=q, vb=vb, vq=vq, u=u, T=T, Dice=Dice, Dnic=Dnic, c=c, s=s, a0=a0, a1=a1)

    def predict(self, Phi):
        p = self.unpack(Phi)
        r = reflectance(p["w"], self.parts, p["T"], p["Dice"], p["Dnic"], p["c"], self.inc, self.emi, self.ls, self.mix, self.kscale)
        return p["s"][:, None] * (r @ self.M.T) + p["a0"][:, None] + p["a1"][:, None] * self.x[None, :]

    def band_ll(self, Phi):
        r = (self.y[None, :] - self.predict(Phi)) / self.sg[None, :]
        return self.cnu - np.log(self.sg)[None, :] - (NU + 1) / 2 * np.log1p(r**2 / NU)

    def log_prior(self, Phi):
        p = self.unpack(Phi); ca, cb = self.c_ab; mI, sI, mN, sN = self.lnD
        lp = -0.5 * (p["vb"].sum(1) - 1) ** 2 * 100
        for k in range(2):
            if self.alpha[k] > 1: lp = lp + (self.alpha[k] - 1) * np.log(np.maximum(p["wbg"][:, k], 1e-300))
        if self.salt:
            lp = lp + (F_AB[1] - 1) * np.log(np.maximum(1 - p["f"], 1e-300)) - 0.5 * (p["vq"].sum(1) - 1) ** 2 * 100
        if self.Ts is not None:
            d = (p["T"][:, None] - self.Ts[None, :]) / self.TBW; mx = (-0.5 * d**2).max(1)
            lp = lp + mx + np.log(np.mean(np.exp(-0.5 * d**2 - mx[:, None]), 1))
        else:
            a, b = self.Tab; lp = lp + (a - 1) * np.log(p["u"] + 1e-300) + (b - 1) * np.log(1 - p["u"] + 1e-300)
        lp = lp - 0.5 * ((np.log(p["Dice"]) - mI) / sI) ** 2 - 0.5 * ((np.log(p["Dnic"]) - mN) / sN) ** 2
        lp = lp + (ca - 1) * np.log(p["c"] + 1e-300) + (cb - 1) * np.log(1 - p["c"] + 1e-300)
        lp = lp - 0.5 * (np.log(p["s"]) / self.s_sd) ** 2 - 0.5 * (p["a0"] / self.a_sd) ** 2 - 0.5 * (p["a1"] / self.a_sd) ** 2
        return lp

    def logpost(self, Phi, use):
        return self.band_ll(Phi)[:, use].sum(1) + self.log_prior(Phi)

    def _env_tail(self, T, lDi, lDn, c, ls=0.0):
        u = np.clip((T - self.Tlo) / (self.Thi - self.Tlo), 1e-4, 1 - 1e-4); c = np.clip(c, 1e-4, 1 - 1e-4)
        return np.r_[np.log(u / (1 - u)), lDi, lDn, np.log(c / (1 - c)), ls, 0, 0]

    def comp_phi(self, wbg, f=0.0, q=None):
        wbg = np.asarray(wbg, float); out = list(wbg / wbg.sum())
        if self.salt:
            q = np.ones(self.Ks) if q is None else np.asarray(q, float)
            out += [float(np.clip(f, 0, 0.95))] + list(q / max(q.sum(), 1e-12))
        return np.array(out)

    def _Tcenter(self):
        return float(np.median(self.Ts)) if self.Ts is not None else 0.5 * (self.Tlo + self.Thi)

    def prior_mode_phi(self):
        wbg = self.alpha - 1 if (self.alpha > 1).all() else np.ones(2)
        return np.r_[self.comp_phi(wbg, 0.02, None), self._env_tail(self._Tcenter(), self.lnD[0], self.lnD[2], 0.75)]

    def prior_draw(self, rng):
        T = rng.choice(self.Ts) if self.Ts is not None else rng.uniform(self.Tlo, self.Thi)
        comp = self.comp_phi(rng.dirichlet(self.alpha), np.clip(rng.beta(*F_AB), 0, 0.9), rng.dirichlet(np.ones(self.Ks)))
        return np.r_[comp, self._env_tail(T, rng.normal(self.lnD[0], self.lnD[1]), rng.normal(self.lnD[2], self.lnD[3]),
                                          np.clip(rng.beta(*self.c_ab), 0.02, 0.98), rng.normal(0, 0.1))]

    def bounds(self):
        # ice background always allowed (v_ice >= 0.01)
        lo = [0.01, 0.0] + ([0.0] + [0.0] * self.Ks if self.salt else []) + [-8, np.log(5.0), np.log(1.0), -8, -1.5, -0.3, -0.3]
        hi = [2.0, 2.0] + ([0.95] + [2.0] * self.Ks if self.salt else []) + [8, np.log(5000.0), np.log(2000.0), 8, 1.5, 0.3, 0.3]
        return np.array(lo), np.array(hi)

    def fit(self, use=None, starts=None, rng=None, nrand=1, maxiter=400):
        use = self.mask if use is None else (use & self.mask)
        eps = 1e-6; E = np.eye(self.dim) * eps; lo, hi = self.bounds()
        sgn = np.ones(self.dim)

        def f(phi):
            # one-sided differences pointing into the feasible box
            s = np.where(phi + eps > hi, -1.0, 1.0)
            v = -self.logpost(np.vstack([phi, phi[None, :] + E * s[None, :]]), use)
            return v[0], (v[1:] - v[0]) / (eps * s)

        rng = rng or np.random.default_rng(0)
        S = list(starts or []) + [self.prior_mode_phi()] + [self.prior_draw(rng) for _ in range(nrand)]
        best = None
        for s0 in S:
            r = minimize(f, np.clip(s0, lo, hi), jac=True, method="L-BFGS-B", bounds=list(zip(lo, hi)), options=dict(maxiter=maxiter))
            if best is None or r.fun < best.fun: best = r
        return best.x, -best.fun

    def zrms(self, phi, use=None):
        use = self.mask if use is None else (use & self.mask)
        r = (self.y - self.predict(phi)[0]) / self.sg; return float(np.sqrt(np.mean(r[use] ** 2)))

    def summary(self, phi):
        p = self.unpack(phi); d = {f"w_{q}": float(v) for q, v in zip(self.parts, p["w"][0])}
        d.update(f_salt=float(p["f"][0]), T=float(p["T"][0]), Dice=float(p["Dice"][0]), Dnic=float(p["Dnic"][0]), c=float(p["c"][0]),
                 s=float(p["s"][0]), a0=float(p["a0"][0]), a1=float(p["a1"][0]), rms=self.zrms(phi))
        return d

    def state(self, phi):
        p = self.unpack(phi); w = np.zeros(len(PARTS["H1"])); w[:self.K] = p["w"][0]
        return dict(w=w, T=float(p["T"][0]), Dice=float(p["Dice"][0]), Dnic=float(p["Dnic"][0]), c=float(p["c"][0]))


def embed(phi0, P0, P1, f=0.0):
    """H0 solution as an H1 starting point: salt fraction f (default exactly 0), uniform q."""
    return np.r_[phi0[:2], f, np.full(P1.Ks, 1.0 / P1.Ks), phi0[2:]]


def phi_from_state(P, w, T, Dice, Dnic, c, s=1.0):
    w = np.asarray(w, float); f = w[2:].sum() if P.salt else 0.0
    wbg = w[:2] / max(w[:2].sum(), 1e-12); q = w[2:] / f if f > 0 else np.ones(len(SALTS))
    return np.r_[P.comp_phi(wbg, f, q), P._env_tail(T, np.log(Dice), np.log(Dnic), c, np.log(s))]


BLOCKS = np.linspace(1.30, 2.50, 6)


def heldout_gain(P0, P1, rng, full0=None, full1=None):
    """E2: G = mean over bands of [ell_b(H1, fit without b's block) - ell_b(H0, same)]; held-out z RMS per hypothesis."""
    ok = P0.mask & P1.mask; g = np.full(P0.wl.size, np.nan); r0 = np.full(P0.wl.size, np.nan); r1 = r0.copy()
    for k in range(5):
        blk = (P0.wl >= BLOCKS[k]) & ((P0.wl < BLOCKS[k + 1]) if k < 4 else (P0.wl <= BLOCKS[5] + 1e-9))
        if not (blk & ok).any(): continue
        x0, _ = P0.fit(use=~blk, starts=[full0] if full0 is not None else None, rng=rng, nrand=0)
        s1 = [embed(x0, P0, P1)] + ([full1] if full1 is not None else [])
        x1, _ = P1.fit(use=~blk, starts=s1, rng=rng, nrand=0)
        g[blk] = P1.band_ll(x1)[0, blk] - P0.band_ll(x0)[0, blk]
        r0[blk] = ((P0.y - P0.predict(x0)[0]) / P0.sg)[blk]; r1[blk] = ((P1.y - P1.predict(x1)[0]) / P1.sg)[blk]
    m = ok & np.isfinite(g)
    return float(g[m].mean()), float(np.sqrt(np.mean(r0[m] ** 2))), float(np.sqrt(np.mean(r1[m] ** 2)))
