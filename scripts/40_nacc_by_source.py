"""Reviewer comment 7: NACC results reported separately by source cohort (ADNI-trained vs OASIS-1-trained).

ADNI-NACC participant overlap cannot affect OASIS-1-trained models, so their rows are the sensitivity analysis.
Nothing is refitted: the script only reads results/revision/R1_records.csv written by 25b_revision.py (part R1).
Harm = balanced accuracy at least 0.02 below the frozen model. 95% CIs resample the reference-draw clusters (k, draw),
which keep all models of one draw together; they are conditional on the single pool/test split.

python scripts/40_nacc_by_source.py [records.csv] [output folder]"""
import os, sys
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results/revision/R1_records.csv")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "results/revision3")
NEG, B = 0.02, 1000
MODELS = ["LR", "RF", "XGBoost"]                      # as in the NACC columns of Table II
STRATEGIES = ["SAAC", "full (w=1)", "fixed w=0.5", "Platt (ridge)", "Bayes Platt (Laplace)"]
KEY = ["task", "direction", "model", "k", "draw"]


def boot(g, col, seed=0):
    """Mean and percentile 95% CI over (k, draw) clusters; every record counts once."""
    c = g.groupby(["k", "draw"])[col].agg(["sum", "size"]).to_numpy(float)
    i = np.random.default_rng(seed).integers(0, len(c), (B, len(c)))
    b = c[i, 0].sum(1) / c[i, 1].sum(1)
    return g[col].mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


def main():
    R = pd.read_csv(REC)
    R = R[R.direction.str.endswith("-> NACC") & R.model.isin(MODELS)]
    if R.empty:
        sys.exit("no NACC records found - run scripts/25b_revision.py R1 first")
    base = R[R.strategy == "none"][KEY + ["bacc", "brier"]]
    M = R[R.strategy.isin(STRATEGIES)].merge(base, on=KEY, suffixes=("", "_0"), validate="many_to_one")
    M["d_bacc"] = M.bacc - M.bacc_0; M["d_brier"] = M.brier - M.brier_0
    M["harm"] = (M.d_bacc <= -NEG + 1e-12).astype(float)
    rows, pairs = [], []
    for (task, d), G in M.groupby(["task", "direction"]):
        sa = G[G.strategy == "SAAC"]
        for st in STRATEGIES:
            g = G[G.strategy == st]; r = dict(task=task, direction=d, strategy=st, events=int(g.harm.sum()), n=len(g))
            for c in ("harm", "d_bacc", "d_brier"):
                r[c], r[c + "_lo"], r[c + "_hi"] = boot(g, c)
            rows.append(r)
            if st != "SAAC":
                j = sa.merge(g, on=KEY, suffixes=("_s", "_o"), validate="one_to_one")
                p = dict(task=task, direction=d, comparison=f"SAAC - {st}", n=len(j))
                for c in ("harm", "d_bacc", "d_brier"):
                    j["dd"] = j[c + "_s"] - j[c + "_o"]; p[c], p[c + "_lo"], p[c + "_hi"] = boot(j, "dd")
                pairs.append(p)
    os.makedirs(OUT, exist_ok=True)
    S, P = pd.DataFrame(rows), pd.DataFrame(pairs)
    S.to_csv(os.path.join(OUT, "NACC_by_source.csv"), index=False); P.to_csv(os.path.join(OUT, "NACC_by_source_paired.csv"), index=False)
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
    print(S.round(3).to_string(index=False)); print(); print(P.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
