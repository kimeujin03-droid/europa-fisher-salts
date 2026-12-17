"""Review round 4 (12/11 night): tests of the four supported low-channel observations (e6e002ci, c3e004ci, 14e005ci, g2e002ci).
Configurations (everything recomputed under each: observed G, pixel H0 synthetic baseline m0, own-condition pure-ice S_ice):
  base   paper settings
  kdn    kappa x0.8 of the digitized components (SAO, mirabilite, MgCl2 hydrates)
  kup    kappa x1.2
  wide   grain-size prior widths doubled (sd ln D 1 -> 2) and crystallinity prior flat (Beta(4,2) -> Beta(1,1))
Per observation: 20 observed pixels (px_low4.csv, fixed seed); each pixel also gives one H0 synthetic spectrum (truth = its
H0 MAP under the configuration, noise as in the validation runs) for m0; own-condition C_p (median sigma, geometry, pooled
temperature samples) scores Hayes & Li pure ice (12 noise draws) against 12 H0 synthetic C_p spectra.
base also scores Hayes & Li 10, 25, 80 wt% SAO mixtures and the SAO end member at C_p (H0-material negative controls).
D_p = (mean G_obs - m0) - S_ice; 95 % interval by resampling pixels, synthetic pixels and lab draws (pixel bootstrap, no blocks).
    python scripts/run_low4_sens.py --out outputs/rev_low4_sens"""
import argparse, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd, scipy.io as sio
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from envd.paths import DATA, HL as HL_PATH  # noqa: E402
from envd.model import Problem, embed, heldout_gain  # noqa: E402
from envd.synth import corr_noise  # noqa: E402
from envd.ckpt import cmap  # noqa: E402
from run_labsalt import to_c0  # noqa: E402
HL = HL_PATH
DIG = ("sao", "mirabilite", "magnesium_chloride_hexahydrate", "magnesium_chloride_tetrahydrate")
CFG = {"base": {}, "kdn": dict(kscale={k: 0.8 for k in DIG}), "kup": dict(kscale={k: 1.2 for k in DIG}),
       "wide": dict(lnD=(np.log(200.0), 2.0, np.log(50.0), 2.0), c_ab=(1.0, 1.0))}
D = TP = CP = None


def init(obs, tp, cps):
    global D, TP, CP
    D = np.load(obs, allow_pickle=True); TP = np.load(tp, allow_pickle=True)["Tsamp"]; CP = cps


def pair_score(kw, c, rng):
    P0, P1 = Problem(h="H0", **kw, **c), Problem(h="H1", **kw, **c)
    x0, _ = P0.fit(rng=rng, nrand=1); x1, _ = P1.fit(rng=rng, starts=[embed(x0, P0, P1)], nrand=1)
    G, z0, z1 = heldout_gain(P0, P1, rng, x0, x1)
    return G, z0, z1, P0, x0, P1, x1


def work(job):
    kind, cfg, p = job[:3]; c = CFG[cfg]
    if kind == "pix":
        i = job[3]; Ts = TP[i]; Ts = Ts[np.isfinite(Ts)]
        kw = dict(wl=D["wl"][i], y=D["y"][i], sigma=D["sigma"][i], inc=float(D["inc"][i]), emi=float(D["emi"][i]), ls=bool(D["ls"][i]), Tsamp=Ts)
        G, z0, z1, P0, x0, P1, x1 = pair_score(kw, c, np.random.default_rng(1000 + i))
        ys = P0.predict(x0)[0]; ysyn = D["y"][i].copy(); ok = np.isfinite(ysyn); keep = np.asarray(D["wl"][i]) >= 1.3
        full = np.full(len(D["wl"][i]), np.nan); full[keep] = ys; ysyn = full + corr_noise(D["wl"][i], D["sigma"][i], np.random.default_rng(77_000 + i)); ysyn[~ok] = np.nan
        Gs, _, _, _, _, _, _ = pair_score(dict(kw, y=ysyn), c, np.random.default_rng(2000 + i))
        return dict(kind=kind, cfg=cfg, product=p, i=i, G=G, z0=z0, z1=z1, f_hat=float(P1.unpack(x1)["f"][0]), G_syn=Gs)
    cp = CP[p]; kw = dict(wl=cp["wl"], sigma=cp["sigma"], inc=cp["inc"], emi=cp["emi"], ls=False, Tsamp=cp["Tsamp"])
    if kind == "base":
        k, st = job[3], job[4]; Pg = Problem(h="H0", y=np.zeros(cp["wl"].size), **kw, **c)
        from envd.model import phi_from_state
        mu = Pg.predict(phi_from_state(Pg, np.array([st["w_ice"], st["w_sao"]]), T=st["T"], Dice=st["Dice"], Dnic=st["Dnic"], c=st["c"]))[0]
        y = mu + corr_noise(cp["wl"], cp["sigma"], np.random.default_rng(500_000 + k))
        G, z0, z1, *_ = pair_score(dict(kw, y=y), c, np.random.default_rng(k + 11)); return dict(kind=kind, cfg=cfg, product=p, k=k, G=G, z0=z0, z1=z1)
    name, spec, rep = job[3], job[4], job[5]
    y = np.asarray(spec) + corr_noise(cp["wl"], cp["sigma"], np.random.default_rng(900_000 + 31 * rep + len(name)))
    G, z0, z1, P0, x0, P1, x1 = pair_score(dict(kw, y=y), c, np.random.default_rng(rep + 3))
    return dict(kind="lab", cfg=cfg, product=p, X=name, rep=rep, G=G, z0=z0, z1=z1, f_hat=float(P1.unpack(x1)["f"][0]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--npix", type=int, default=20); ap.add_argument("--reps", type=int, default=12)
    ap.add_argument("--cfgs", default="base,kdn,kup,wide")
    a = ap.parse_args(); out = ROOT / a.out; out.mkdir(parents=True, exist_ok=True)
    OBS, TPF = DATA + "/obs_low4.npz", DATA + "/tprior_low4.npz"
    Dd = np.load(OBS, allow_pickle=True); TPa = np.load(TPF, allow_pickle=True)["Tsamp"]; px = pd.read_csv(DATA + "/px_low4.csv")
    m = sio.loadmat(HL); hw = m["wvln"].ravel().astype(float); hw = hw / 1000.0 if hw.max() > 100 else hw
    cps, jobs = {}, []
    for p in ("e6e002ci", "c3e004ci", "14e005ci", "g2e002ci"):
        d = px[px["product"] == p]; lens = pd.Series([len(Dd["wl"][i]) for i in d["i"]]); ref = int(d["i"].values[int(np.flatnonzero(lens.values == lens.mode().iloc[0])[0])])
        wl = np.asarray(Dd["wl"][ref], float); wl = wl[wl >= 1.3]
        sg = np.median(np.vstack([np.interp(wl, Dd["wl"][i], Dd["sigma"][i]) for i in d["i"]]), 0)
        pool = np.random.default_rng(3).choice((lambda t: t[np.isfinite(t)])(TPa[d["i"].values].ravel()), 300, replace=False)
        cps[p] = dict(wl=wl, sigma=sg, inc=float(d["inc"].median()), emi=float(d["emi"].median()), Tsamp=pool)
        sub = d.sample(min(a.npix, len(d)), random_state=5); bs = d.sample(min(a.reps, len(d)), random_state=1)
        labs = {"H2O_endmember": to_c0(hw, m["H2O_endmember"].ravel().astype(float), wl)}
        for cfg in a.cfgs.split(","):
            jobs += [("pix", cfg, p, int(i)) for i in sub["i"]]
            jobs += [("base", cfg, p, k, dict(w_ice=r.H0_w_ice, w_sao=r.H0_w_sao, T=r.H0_T, Dice=r.H0_Dice, Dnic=r.H0_Dnic, c=r.H0_c)) for k, r in enumerate(bs.itertuples())]
            spec = dict(labs)
            if cfg == "base": spec.update({n: to_c0(hw, m[n].ravel().astype(float), wl) for n in ("Mix_10pcentSAO", "Mix_25pcentSAO", "Mix_80pcentSAO", "SAO_endmember")})
            jobs += [("lab", cfg, p, n, s.tolist(), rep) for n, s in spec.items() for rep in range(a.reps)]
    print(len(jobs), "jobs", flush=True)
    with ProcessPoolExecutor(4, initializer=init, initargs=(OBS, TPF, cps)) as ex:
        rows = cmap(ex, work, jobs, out / "ckpt")
    R = pd.DataFrame(rows); R.to_csv(out / "cells.csv", index=False, float_format="%.5g"); res = []
    rng = np.random.default_rng(0)
    for (cfg, p), g in R.groupby(["cfg", "product"]):
        pix = g[g.kind == "pix"]; base = g[g.kind == "base"].G.values; G, Gs = pix.G.values, pix.G_syn.values
        ice = g[(g.kind == "lab") & (g.X == "H2O_endmember")].G.values
        S = G.mean() - Gs.mean(); Sice = ice.mean() - base.mean()
        bD = [rng.choice(G, G.size).mean() - rng.choice(Gs, Gs.size).mean() - (rng.choice(ice, ice.size).mean() - rng.choice(base, base.size).mean()) for _ in range(4000)]
        rec = dict(cfg=cfg, product=p, Gbar=G.mean(), m0=Gs.mean(), S=S, S_ice=Sice, D=S - Sice, D_lo95=np.percentile(bD, 2.5), D_hi95=np.percentile(bD, 97.5),
                   z0=float(np.median(pix.z0)), z1=float(np.median(pix.z1)), f_hat=float(np.median(pix.f_hat)))
        for X, h in g[(g.kind == "lab") & (g.X != "H2O_endmember")].groupby("X"):
            v = h.G.values; rec[f"S_{X}"] = v.mean() - base.mean()
            b = [rng.choice(v, v.size).mean() - rng.choice(ice, ice.size).mean() for _ in range(4000)]; rec[f"Dlo_{X}"] = np.percentile(b, 2.5)
        res.append(rec)
    O = pd.DataFrame(res); O.to_csv(out / "summary.csv", index=False, float_format="%.4f"); pd.set_option("display.width", 250); print(O.round(3).to_string(index=False))
