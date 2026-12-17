"""Structural mismatch as nuisance parameters in the fitted model (12/11 evening, structural-mismatch step 3-4).
  mu(theta, beta) = F(theta) * (1 + B beta),  B = E / sqrt(L) (E: relative H0 residuals of H0-material lab spectra under C_p,
  scripts/struct_basis.py),  beta ~ N(0, I_L)  (Lambda_delta set by the lab spectra themselves).
Both hypotheses get the same beta block.  Same spectra, seeds and held-out design as run_zomega.py
(synthetic cells f in {0, 0.1, 0.3} x tau in {0, 1}; lab: Hayes & Li ice, Berdis ices x4, Berdis ice-epsomite mixtures x6).
--basis ALL (Hayes 3 + Berdis 4) or HL (Hayes only: Berdis spectra are then out-of-lab).
    python scripts/run_struct.py --basis ALL --reps 4"""
import argparse, sys, pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd, scipy.io as sio
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from envd.model import PARTS, Problem, embed, phi_from_state  # noqa: E402
from envd.synth import corr_noise  # noqa: E402
from envd.ckpt import cmap  # noqa: E402
from run_labsalt import to_c0, LIB  # noqa: E402
from run_zomega import heldout_resid  # noqa: E402
import run_mismatch as RM  # noqa: E402
CP = None; BB = None


class ProblemS(Problem):
    def __init__(self, B, **k):
        super().__init__(**k); self.B = np.asarray(B, float); self.L = self.B.shape[1]; self.dim = self.nc + 7 + self.L

    def predict(self, Phi):
        Phi = np.atleast_2d(Phi); return super().predict(Phi) * (1 + Phi[:, -self.L:] @ self.B.T)

    def log_prior(self, Phi):
        Phi = np.atleast_2d(Phi); return super().log_prior(Phi) - 0.5 * np.sum(Phi[:, -self.L:] ** 2, 1)

    def bounds(self):
        lo, hi = super().bounds(); return np.r_[lo, np.full(self.L, -4.0)], np.r_[hi, np.full(self.L, 4.0)]

    def prior_mode_phi(self): return np.r_[super().prior_mode_phi(), np.zeros(self.L)]

    def prior_draw(self, rng): return np.r_[super().prior_draw(rng), np.zeros(self.L)]


def init(cp, B):
    global CP, BB
    CP, BB = cp, B; RM.init(cp)


def score(y, rng):
    P0, P1 = ProblemS(BB, h="H0", y=y, **RM.kw()), ProblemS(BB, h="H1", y=y, **RM.kw())
    x0, _ = P0.fit(rng=rng, nrand=1); x1, _ = P1.fit(rng=rng, starts=[embed(x0, P0, P1)], nrand=1)
    G, r0, r1, b = heldout_resid(P0, P1, rng, x0, x1)
    return dict(G=G, r0=r0, r1=r1, blk=b, f_hat=float(P1.unpack(x1)["f"][0]), beta0=x0[-P0.L:].tolist(), beta1=x1[-P1.L:].tolist())


def work(job):
    if job[0] == "cell":
        _, k, st, pair, f, tau, rho = job
        Pg = Problem(h="H1", y=np.zeros(len(CP["wl"])), **RM.kw())
        w = np.zeros(len(PARTS["H1"])); w[0], w[1] = st["w_ice"], st["w_sao"]; w[:2] /= w[:2].sum()
        if f > 0: w[:2] *= 1 - f; w[2 + np.asarray(pair)] = f / 2
        mu = Pg.predict(phi_from_state(Pg, w, T=st["T"], Dice=st["Dice"], Dnic=st["Dnic"], c=st["c"], s=st["s"]))[0]
        if tau: mu = mu * np.asarray(rho)
        y = mu + corr_noise(Pg.wl, Pg.sg, np.random.default_rng(7000 + k))
        return dict(kind="cell", k=k, f=f, tau=tau, **score(y, np.random.default_rng(9000 + k)))
    _, name, spec, rep = job
    y = spec + corr_noise(CP["wl"], CP["sigma"], np.random.default_rng(900_000 + 31 * rep + len(name)))
    return dict(kind="lab", X=name, rep=rep, **score(y, np.random.default_rng(rep + 3)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--basis", default="ALL"); ap.add_argument("--npix", type=int, default=20); ap.add_argument("--reps", type=int, default=4)
    ap.add_argument("--products", default="15e015ti,11e001ci")
    a = ap.parse_args(); out = ROOT / "outputs/struct" / f"fit_{a.basis}"; out.mkdir(parents=True, exist_ok=True)
    px = pd.read_csv(ROOT / "outputs/e12/pixels.csv"); m = sio.loadmat(RM.HL); hw = m["wvln"].ravel().astype(float); hw = hw / 1000.0 if hw.max() > 100 else hw
    bm = pd.read_csv(LIB / "Berdis2025_Fig3_Fig6_digitized.csv"); BZ = np.load(ROOT / "outputs/struct/basis.npz")
    for p in a.products.split(","):
        cp = pickle.load(open(ROOT / f"outputs/zomega/resid_{p}.pkl", "rb"))["cp"]; wl = cp["wl"]; d = px[px["product"] == p]
        E = BZ[f"{p}_{a.basis}"]; B = E / np.sqrt(E.shape[1])
        Z = np.load(ROOT / "outputs/mismatch" / f"rho_{p}.npz"); rhos = {n: Z[n] for n in RM.LABS}
        rng = np.random.default_rng(20261211); jobs = []
        for k, r in enumerate(d.sample(a.npix, random_state=11).itertuples()):
            st = dict(w_ice=r.H0_w_ice, w_sao=r.H0_w_sao, T=r.H0_T, Dice=r.H0_Dice, Dnic=r.H0_Dnic, c=r.H0_c, s=r.H0_s)
            pair = sorted(rng.choice(len(RM.SALTS), 2, replace=False).tolist()); rho = rhos[RM.LABS[k % len(RM.LABS)]]
            for f in (0.0, 0.1, 0.3):
                for tau in (0, 1): jobs.append(("cell", k, st, pair, f, tau, rho))
        spec = {"HL_ice": to_c0(hw, m["H2O_endmember"].ravel().astype(float), wl), **{c: to_c0(bm.wavelength_um.values, bm[c].values, wl) for c in bm.columns[1:]}}
        jobs += [("lab", n, s, rep) for n, s in spec.items() for rep in range(a.reps)]
        with ProcessPoolExecutor(4, initializer=init, initargs=(cp, B)) as ex:
            rows = cmap(ex, work, jobs, out / f"ckpt_{p}")
        pickle.dump(dict(cp=cp, B=B, rows=rows), open(out / f"rows_{p}.pkl", "wb")); print(p, "done", flush=True)
