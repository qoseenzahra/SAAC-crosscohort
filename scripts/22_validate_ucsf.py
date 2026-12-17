"""Frozen external validation on UCSF (second held-out cohort): AUC with bootstrap 95% CI, BAcc at the
frozen threshold, ECE, for every main model, CN vs MCI and CN vs CI, ADNI- and OASIS-1-trained.
SAAC lock verified first (nothing tuned). Adaptive-vs-fixed comparison, feature panels and
abnormality detection for UCSF run in scripts/18_prof_experiments.py (parts A, C, D).
python scripts/22_validate_ucsf.py"""
import hashlib, json, os, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE); os.chdir(HERE)
import numpy as np, pandas as pd, yaml
from braintab_xc import protocol as pc
from braintab_xc.evaluate import Prep, fit_predict
from braintab_xc.metrics import all_metrics, bootstrap_auc
from braintab_xc.models import available
from braintab_xc.tasks import make_task
lock = json.load(open("results/saac/protocol_saac.json"))
for f, h in lock["code_sha256"].items():
    if hashlib.sha256(open(f, "rb").read()).hexdigest() != h:
        sys.exit(f"SAAC code changed: {f} - refused")
P0 = yaml.safe_load(open("configs/paths.yaml")); res = P0["out"]
pc.verify_source(f"{res}/protocol_source", HERE)
P = pc.verify(f"{res}/protocol", {"A": P0["adni"], "B": "data/oasis1.csv"})
feats, (lo, hi) = P["features"], P["age_range"]
models = available(P["main_models"])
raw = {"ADNI": pd.read_csv(P0["adni"]), "OASIS1": pd.read_csv("data/oasis1.csv"), "UCSF": pd.read_csv("data/ucsf.csv")}
def tdf(df, task):
    d = make_task(df, "cn_vs_ci") if task == "cn_vs_ci" else df[df.dx3.isin([0, 1])].copy()
    if task == "cn_vs_mci":
        d["dx"] = d.dx3.astype(int)
    d = d[(d.age >= lo) & (d.age <= hi)].reset_index(drop=True)
    for f in feats:
        if f not in d:
            d[f] = np.nan
    return d
rows = []
for task in ("cn_vs_mci", "cn_vs_ci"):
    T = tdf(raw["UCSF"], task); yT = T.dx.to_numpy()
    for s in ("ADNI", "OASIS1"):
        S = tdf(raw[s], task); ys = S.dx.to_numpy(); pi = float(ys.mean())
        pr = Prep(feats, transform="w").fit(S); Xs, Xt = pr.transform(S), pr.transform(T)
        for m in models:
            p = fit_predict(m, Xs, ys, Xt); mt = all_metrics(yT, p, pi); lo_, hi_ = bootstrap_auc(yT, p, n=2000)
            rows.append(dict(task=task, direction=f"{s} -> UCSF", model=m, n=len(yT), n_cn=int((yT == 0).sum()), n_ci=int((yT == 1).sum()),
                             auc=mt["auc"], auc_lo=lo_, auc_hi=hi_, bacc=mt["bacc"], ece=mt["ece"], mean_p=float(p.mean())))
            print(rows[-1], flush=True)
os.makedirs("results/ucsf", exist_ok=True)
E = pd.DataFrame(rows); E.to_csv("results/ucsf/UCSF_external.csv", index=False)
open("results/ucsf/UCSF_SUMMARY.txt", "w").write(E.round(3).to_string(index=False) + "\n"); print(E.round(3).to_string(index=False))
print("UCSF EXTERNAL DONE")
