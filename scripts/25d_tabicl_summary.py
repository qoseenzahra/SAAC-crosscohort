"""REVISION: summarise TabICL-v1 on NACC from the caches written by 25c (frozen metrics and adaptation)."""
import os, sys, importlib.util
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scripts")); os.chdir(ROOT)
sys.argv = [sys.argv[0], "NONE"]
spec = importlib.util.spec_from_file_location("rev", "scripts/25b_revision.py"); rv = importlib.util.module_from_spec(spec); spec.loader.exec_module(rv)
import numpy as np, pandas as pd
from braintab_xc.metrics import all_metrics
from braintab_xc.evaluate import target_split
rows, recs = [], []
for task in ("cn_vs_mci", "cn_vs_ci"):
    T = rv.td(rv.raw["NACC"], task); y = T.dx.to_numpy()
    for s in ("ADNI", "OASIS1"):
        cf = f"{rv.OUT}/cache/{task}_{s}_NACC_TabICL-v1.npz"
        if not os.path.exists(cf):
            continue
        z = np.load(cf); lam, lam_s = z["lam"], z["lam_s"]; pi_s = float(rv.td(rv.raw[s], task).dx.mean()); p = rv.sig(lam)
        base = all_metrics(y, p, pi_s); rng = np.random.default_rng(0); bs = []
        for _ in range(500):
            i = rng.integers(0, len(y), len(y)); bs.append([all_metrics(y[i], p[i], pi_s)[c] for c in ("auc",)])
        bs = np.array(bs)
        rows.append(dict(task=task, direction=f"{s} -> NACC", model="TabICL-v1", n=len(y), auc=base["auc"], auc_lo=np.percentile(bs[:, 0], 2.5), auc_hi=np.percentile(bs[:, 0], 97.5),
                         bacc=base["bacc"], brier=base["brier"], ece=base["ece"], cal_itl=base["cal_itl"], cal_slope=base["cal_slope"]))
        recs += rv.run_target(task, s, "NACC", T, {"TabICL-v1": (lam, lam_s)}, pi_s, strats=["none", "SAAC", "full (w=1)", "fixed w=0.5", "Platt (ridge)", "Bayes Platt (Laplace)"])
F = pd.DataFrame(rows); F.to_csv(f"{rv.OUT}/R7_tabicl_nacc_frozen.csv", index=False); print(F.round(3).to_string(index=False))
R = pd.DataFrame(recs); R.to_csv(f"{rv.OUT}/R7_tabicl_records.csv", index=False)
S, P = rv.summarise(R, ["task"], tag="R7"); print(S[["task", "strategy", "harm", "harm_lo", "harm_hi", "d_bacc", "d_brier"]].round(3).to_string(index=False))
print(P[["task", "comparison", "harm", "harm_lo", "harm_hi", "bacc", "bacc_lo", "bacc_hi"]].round(3).to_string(index=False))
