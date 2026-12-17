"""Paper numbers for the old states (c ~ Beta(4,2)) and the refit states (c ~ U(0,1), suffix _cu), same code.
    python scripts/summ_cu.py  ->  outputs/fisher_all{,_cu}/obs_summary_v2.csv and printed comparison"""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
O = Path(__file__).resolve().parents[1] / "outputs"
for sfx in ("", "_cu"):
    K = pd.read_csv(O / f"fisher_all{sfx}/obs_info.csv"); K = K[K.noise == "diag-t"].copy()
    K["eff"] = K.tr_eff / K.tr_raw * 100; K["bg"] = K.tr_bg / K.tr_raw * 100; K["errloss"] = (K.tr_bg - K.tr_eff) / K.tr_bg * 100
    K["sul"] = K.sul_eff / K.sul_raw * 100; K["chl"] = K.chl_eff / K.chl_raw * 100
    for g in ("comp", "phys", "nuis"): K[f"rec_{g}"] = K[f"tr_eff_wo_{g}"] / K.tr_eff
    P = pd.read_csv(O / f"fisher_prior{sfx}/obs_prior.csv"); P = P[(P.tprior == "gauss") & (P["info"] == "lik+prior")]
    S = K.groupby("product")[["eff", "sul", "chl", "errloss", "top3", "rec_comp", "rec_phys", "rec_nuis"]].median()
    S["prior"] = P.groupby("product").remain.median() * 100; S["top3"] *= 100
    S.to_csv(O / f"fisher_all{sfx}/obs_summary_v2.csv", float_format="%.4g")
    pd.set_option("display.width", 220)
    print(f"==== states{sfx or ' (Beta(4,2))'}"); print(S.round(2).to_string())
    print("median of 18:", S.median().round(3).to_dict())
    print("ranges:", {c: (round(S[c].min(), 2), round(S[c].max(), 2)) for c in S})
    PP = pd.read_csv(O / f"fisher_prior{sfx}/obs_prior.csv")
    print("pixel-pooled medians lik / lik+prior(gauss) / kde:", round(PP[(PP.tprior == 'gauss') & (PP['info'] == 'lik')].remain.median() * 100, 3),
          round(PP[(PP.tprior == 'gauss') & (PP['info'] == 'lik+prior')].remain.median() * 100, 3))
    for tag in ("gauss",):
        Q = PP[(PP.tprior == tag)]; M = Q.groupby(["product", "info"])[["remain", "sul", "chl"]].median().unstack()
        print("obs-median of medians lik/prior remain, sul, chl:", (M.median() * 100).round(3).to_dict())
        Z = Q[Q["info"] == "lik+prior"]; print("prior: remain_wo_phys / remain (median of obs)", (Z.groupby("product").remain_wo_phys.median() / Z.groupby("product").remain.median()).median().round(2))
    R = pd.read_csv(O / f"fisher_review5{sfx}/pixels.csv")
    ko = R[R.in_paper].groupby("product")[["wo_Dice", "wo_Dnic"]].median()
    print("knockouts wo_Dice/wo_Dnic median, range:", ko.median().round(2).to_dict(), ko.min().round(2).to_dict(), ko.max().round(2).to_dict())
    a = R.groupby("product")[["lik_remain", "prior_remain"]].median().median() * 100; b = R[R.in_paper].groupby("product")[["lik_remain", "prior_remain"]].median().median() * 100
    rng = np.random.default_rng(5); bs = []
    for _ in range(200):
        s = pd.concat([d.sample(min(20, len(d)), random_state=int(rng.integers(1e9))) for _, d in R.groupby("product")])
        bs.append(s.groupby("product").lik_remain.median().median() * 100)
    rho = spearmanr(R.groupby("product").lik_remain.median(), R[R.in_paper].groupby("product").lik_remain.median())[0]
    print("B3 all px lik/prior", a.round(2).to_dict(), "20px", b.round(2).to_dict(), "resample 5-95", np.percentile(bs, [5, 95]).round(2), "rho", round(rho, 2))
    T = pd.read_csv(O / f"fisher_review5{sfx}/tri.csv")
    print("triangle:", T.groupby("product")[["lik_remain", "prior_remain", "lik_top3", "rms_diff_sigma", "max_diff_sigma"]].median().round(4).to_string())
    print("gauss paper subsample (reps):", R[R.in_paper & R["product"].isin(["11e001ci", "15e015ti"])].groupby("product")[["lik_remain", "prior_remain", "lik_top3"]].median().round(4).to_string())
