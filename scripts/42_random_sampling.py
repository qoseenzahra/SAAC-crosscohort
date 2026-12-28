"""Reviewer comments 6 and 8, and C. Zhang's points 1 and 2 (post hoc, exploratory).

The locked analysis draws every reference set with the class proportions of the adaptation pool, so the estimated
prevalence never varies between draws of one size. Here the k reference participants are drawn completely at random,
without using any label, and the results are compared with the locked type of draw.

 A  Locked pool-test split. "stratified" = draw_k as in the paper, "random" = simple random sampling (default 200 draws
    each). In a random draw the prevalence is unknown and is estimated from the k labels alone.
 B  Random draws grouped by the error of the estimated prevalence (|estimate - pool prevalence| up to 0.1, or more).
 C  Repeated stratified pool-test splits (default 50 split seeds, 10 draws each), because the paper uses one fixed split.
Harm alone favours methods that move little, so the rate of helpful updates (balanced accuracy at least 0.02 higher) and
the mean changes in balanced accuracy and Brier score are reported next to it, also for fixed weights 0.25, 0.5 and 0.75.

A random draw with one class only cannot be used for recalibration: every method then keeps the frozen model, and these
draws are counted. Nothing is refitted or retuned: the frozen predictions and the locked SAAC code are only read. The
script first repeats the locked draws and stops if they do not reproduce results/revision/R1_records.csv.
Only the cached frozen scores and labels are read (results/prof/cache, results/nacc/cache; no identifiers or features),
and only group-level results are written.

Run 18_prof_experiments.py, 24_nacc_heldout.py and 25b_revision.py R1 first.   python scripts/42_random_sampling.py [draws] [splits]"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scripts")); os.chdir(ROOT)
import numpy as np, pandas as pd
from braintab_xc.evaluate import target_split, draw_k
from saac_lib import SAAC, sig, label_free_shift, fit_platt, LAM_CLIP

DRAWS = int(sys.argv[1]) if len(sys.argv) > 1 else 200
SPLITS = int(sys.argv[2]) if len(sys.argv) > 2 else 50
OUT = "results/revision4"; os.makedirs(OUT, exist_ok=True)
NEG, B, EPS = 0.02, 1000, 1e-12
JOBS = [("cn_vs_mci", "ADNI", "Aarhus"), ("cn_vs_mci", "OASIS1", "Aarhus"), ("cn_vs_mci", "ADNI", "NACC"),
        ("cn_vs_mci", "OASIS1", "NACC"), ("cn_vs_ci", "ADNI", "NACC"), ("cn_vs_ci", "OASIS1", "NACC")]
R1NAME = {"SAAC": "SAAC", "full (w=1)": "full (w=1)", "fixed w=0.5": "fixed w=0.5", "ridge Platt": "Platt (ridge)",
          "Bayes Platt": "Bayes Platt (Laplace)"}


# LR, RF, XGBoost (and TabICL on Aarhus), as in Table II; TabM is excluded from all strategy summaries
MODELS = {"Aarhus": ["LR", "RF", "XGBoost", "TabICL-v1"], "NACC": ["LR", "RF", "XGBoost"]}


def load(task, s, t):
    """Labels, frozen scores (target, source out-of-fold) per model and source prevalence, from the locked caches."""
    lam, y, ys = {}, None, None
    for m in MODELS[t]:
        z = np.load(f"results/{'nacc' if t == 'NACC' else 'prof'}/cache/{task}_{s}_{t}_{m}.npz")
        if y is not None and not (np.array_equal(y, z["yT"]) and np.array_equal(ys, z["ys"])):
            sys.exit(f"cached labels differ between models: {task} {s} {t} {m}")
        y, ys = z["yT"], z["ys"]; lam[m] = (z["lam"], z["lam_s"])
    return pd.DataFrame({"dx": y.astype(int)}), lam, float(ys.mean())


# ---- Bayesian Platt recalibration: the two functions of 25b_revision.py, unchanged
def bayes_platt(lam, y, prior_mu=(0.0, 1.0), prior_sd=(1.0, 0.5)):
    """Bayesian logistic recalibration (intercept, slope) with Gaussian priors; MAP + Laplace,
    posterior predictive by the probit approximation (MacKay)."""
    lam = np.clip(lam, -LAM_CLIP, LAM_CLIP); X = np.column_stack([np.ones_like(lam), lam])
    mu0, P0 = np.array(prior_mu), np.diag(1 / np.square(prior_sd)); b = mu0.copy()
    for _ in range(200):
        q = sig(X @ b); g = X.T @ (y - q) - P0 @ (b - mu0); H = (X * (q * (1 - q))[:, None]).T @ X + P0
        st = np.clip(np.linalg.solve(H, g), -1, 1); b = b + st
        if np.abs(st).max() < 1e-8:
            break
    q = sig(X @ b); H = (X * (q * (1 - q))[:, None]).T @ X + P0
    return b, np.linalg.inv(H)


def bayes_platt_predict(b, Sig, lam):
    lam = np.clip(lam, -LAM_CLIP, LAM_CLIP); X = np.column_stack([np.ones_like(lam), lam])
    mu = X @ b; v = np.einsum("ij,jk,ik->i", X, Sig, X)
    return mu / np.sqrt(1 + np.pi * v / 8)


def draw_random(pool, k, draw):
    return np.sort(np.random.default_rng(500000 + 1009 * k + draw).choice(pool, k, replace=False))


def updates(lam_R, y_R, lam_te, pi_s, kap, kap_pool):
    """Predictor and threshold of every method, or {} if the reference set has a single class."""
    if len(np.unique(y_R)) < 2:
        return {}
    c = np.clip(lam_te, -LAM_CLIP, LAM_CLIP); sa = SAAC(pi_s, kap).fit(lam_R, y_R); sp = SAAC(pi_s, kap_pool).fit(lam_R, y_R)
    st = {"SAAC": (sa.lam(lam_te), sa.tau()), "SAAC, pool-only shift": (sp.lam(lam_te), sp.tau())}
    for w in (0.25, 0.5, 0.75, 1.0):
        st["full (w=1)" if w == 1 else f"fixed w={w:g}"] = (sa.lam(lam_te, w), sa.tau(w))
    a, b = fit_platt(lam_R, y_R); st["ridge Platt"] = (a + b * c, sa.pi_t_)
    bm, Sg = bayes_platt(lam_R, y_R)
    st["Bayes Platt"] = (bayes_platt_predict(bm, Sg, lam_te), (y_R.sum() + 1) / (len(y_R) + 2))
    return st


NAMES = ["SAAC", "SAAC, pool-only shift", "fixed w=0.25", "fixed w=0.5", "fixed w=0.75", "full (w=1)", "ridge Platt", "Bayes Platt"]


def score(lt, tau, y):
    p = sig(lt); d = p >= tau
    return 0.5 * (d[y == 1].mean() + (~d[y == 0]).mean()), float(np.mean((p - y) ** 2))


def run(T, lam_by_model, pi_s, sampling, draws, split_seed=7):
    y = T.dx.to_numpy(); pool, test = target_split(T, seed=split_seed); yt = y[test]; rec = []
    for m, (lam, lam_s) in lam_by_model.items():
        kap, kp = label_free_shift(lam, lam_s), label_free_shift(lam[pool], lam_s)
        b0, r0 = score(np.clip(lam[test], -LAM_CLIP, LAM_CLIP), pi_s, yt)
        for k in (10, 25):
            for d in range(draws):
                R = draw_k(T, pool, k, d) if sampling == "stratified" else draw_random(pool, k, d)
                st = updates(lam[R], y[R], lam[test], pi_s, kap, kp)
                for n in NAMES:
                    b, r = score(*st[n], yt) if st else (b0, r0)
                    rec.append((m, k, d, split_seed, n, b, b - b0, r - r0, y[R].mean(), y[pool].mean(), not st))
    return pd.DataFrame(rec, columns=["model", "k", "draw", "split", "method", "bacc", "d_bacc", "d_brier", "prev_hat", "prev_pool", "single"])


def boot(g, cols, cl):
    """Means and percentile 95% CIs over whole clusters; every record counts once."""
    a = g.groupby(cl)[cols].agg(["sum", "size"]); s = np.column_stack([a[(c, "sum")] for c in cols]); n = a[(cols[0], "size")].to_numpy(float)
    i = np.random.default_rng(0).integers(0, len(n), (B, len(n))); bs = s[i].sum(1) / n[i].sum(1)[:, None]
    return {k_: v for j, c in enumerate(cols) for k_, v in ((c, s[:, j].sum() / n.sum()), (c + "_lo", np.percentile(bs[:, j], 2.5)), (c + "_hi", np.percentile(bs[:, j], 97.5)))}


def table(R, by, cl):
    """Summary per method, and paired SAAC - method differences on the same draws."""
    R = R.assign(harm=(R.d_bacc <= -NEG + EPS).astype(float), helped=(R.d_bacc >= NEG - EPS).astype(float))
    V = ["harm", "helped", "d_bacc", "d_brier"]; key = ["task", "source", "model", "k", "draw", "split"]; S, P = [], []
    for g, G in R.groupby(by, observed=True):
        g = dict(zip(by, g)); sa = G[G.method == "SAAC"].set_index(key)[V]
        for n in NAMES:
            q = G[G.method == n]
            S.append({**g, "method": n, "updates": len(q), "harmful": int(q.harm.sum()), **boot(q, V, cl)})
            if n != "SAAC":
                P.append({**g, "comparison": f"SAAC - {n}", **boot((sa - q.set_index(key)[V]).reset_index(), V, cl)})
    return pd.DataFrame(S), pd.DataFrame(P)


def check_locked(L):
    """The ten locked draws must give the balanced accuracies already reported in the paper."""
    f = "results/revision/R1_records.csv"
    if not os.path.exists(f):
        sys.exit(f"{f} not found: run scripts/25b_revision.py R1 first")
    Q = pd.read_csv(f); worst = n = 0
    for new, old in R1NAME.items():
        a = L[L.method == new]; a = a.assign(direction=a.source + " -> " + a.target)
        j = a.merge(Q[Q.strategy == old], on=["task", "direction", "model", "k", "draw"], suffixes=("", "_old"))
        if len(j) != len(a):
            sys.exit(f"locked records incomplete for {old}: {len(j)} of {len(a)}")
        n += len(j); worst = max(worst, float((j.bacc - j.bacc_old).abs().max()))
    if worst > 1e-9:
        sys.exit(f"locked draws are NOT reproduced (largest difference {worst:.6f}): stop and check the cached predictions")
    return f"locked draws reproduced: {n} balanced accuracies, largest difference {worst:.1e}"


def main():
    A, C, L = [], [], []
    for task, s, t in JOBS:
        T, lam, pi_s = load(task, s, t)
        tag = lambda d, smp: d.assign(task=task, source=s, target=t, sampling=smp)
        L.append(tag(run(T, lam, pi_s, "stratified", 10), "locked"))
        for smp in ("stratified", "random"):
            A.append(tag(run(T, lam, pi_s, smp, DRAWS), smp))
            C += [tag(run(T, lam, pi_s, smp, 10, sd), smp) for sd in range(100, 100 + SPLITS)]
        print("done", task, s, t, flush=True)
    msg = check_locked(pd.concat(L)); print(msg, flush=True)
    A, C = pd.concat(A, ignore_index=True), pd.concat(C, ignore_index=True)
    by = ["target", "task", "sampling"]
    SA, PA = table(A, by, ["k", "draw"]); SC, PC = table(C, by, ["split"])
    r = A[A.sampling == "random"]; r = r.assign(prev_error=np.where((r.prev_hat - r.prev_pool).abs() <= 0.1 + EPS, "<=0.1", ">0.1"))
    SB, PB = table(r, ["target", "task", "prev_error"], ["k", "draw"])
    one = A[(A.method == "SAAC")].drop_duplicates(["target", "task", "sampling", "k", "draw"])
    prev = one.groupby(["target", "task", "sampling", "k"]).agg(pool_prevalence=("prev_pool", "first"), estimate_mean=("prev_hat", "mean"),
            estimate_sd=("prev_hat", "std"), estimate_min=("prev_hat", "min"), estimate_max=("prev_hat", "max"), single_class_draws=("single", "sum"), draws=("draw", "size")).reset_index()
    for n, d in dict(A_summary=SA, A_paired=PA, B_summary=SB, B_paired=PB, C_summary=SC, C_paired=PC, prevalence=prev).items():
        d.to_csv(f"{OUT}/{n}.csv", index=False)
    pd.set_option("display.width", 220, "display.max_columns", 40, "display.max_rows", 500)
    txt = [msg, f"{DRAWS} draws per type; {SPLITS} splits x 10 draws", "\nESTIMATED PREVALENCE\n" + prev.round(3).to_string(index=False)]
    for n, d in (("A locked split", SA), ("A paired", PA), ("B random draws by prevalence error", SB), ("B paired", PB), ("C repeated splits", SC), ("C paired", PC)):
        txt.append(f"\n{n}\n" + d.round(3).to_string(index=False))
    open(f"{OUT}/RANDOM_SAMPLING_SUMMARY.txt", "w", encoding="utf-8").write("\n".join(txt) + "\n")
    print("\n".join(txt)); print("RANDOM SAMPLING DONE")


if __name__ == "__main__":
    main()
