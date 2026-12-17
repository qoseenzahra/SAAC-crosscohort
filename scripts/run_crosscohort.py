"""BrainTab-XC: cross-cohort validation of FreeSurfer-based CN vs CI classifiers.

The run is split into stages that must be executed IN ORDER, so that every analysis
choice is fixed before any external (target-cohort) result is seen:

  1. freeze        fix the common feature dictionary, diagnosis rules, tasks, models,
                   threshold rule and settings -> <out>/protocol/  (feature names and
                   missingness only; no diagnosis, no model is used)
  2. source        internal repeated CV inside each cohort (the source-only protocol);
                   writes a lock file. Only internal results are produced.
  3. external      MAIN ANALYSIS: train on the whole source cohort, test once on the
                   whole target cohort, both directions; AUC, balanced accuracy,
                   sensitivity, specificity, calibration, all with bootstrap 95% CIs;
                   internal-vs-external gap; E8 analysis of WHY performance changes.
  4. supplementary analyses that use unlabelled target data or extra models
                   (E3 target z-scoring, E3b ComBat, ensemble), plus E4 few-shot,
                   E6 selective prediction and E7 feature groups.

usage (real data, primary task first):
  python scripts/run_crosscohort.py freeze        --a data/adni.csv --b data/oasis3.csv --out results
  python scripts/run_crosscohort.py source        --a data/adni.csv --b data/oasis3.csv --out results
  python scripts/run_crosscohort.py external      --a data/adni.csv --b data/oasis3.csv --out results
  python scripts/run_crosscohort.py supplementary --a data/adni.csv --b data/oasis3.csv --out results
  ... then the same three last stages with --task cn_vs_dem (secondary sensitivity analysis)
  python scripts/03_report.py results
pipeline test only:  add --synthetic instead of --a/--b
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, pandas as pd

from braintab_xc.schema import feature_cols, validate, summary, assert_no_label_inputs
from braintab_xc.mapper import common_space
from braintab_xc.models import available
from braintab_xc.metrics import bootstrap_metrics, bootstrap_auc, bootstrap_auc_diff, all_metrics
from braintab_xc.tasks import make_task, TASKS
from braintab_xc import evaluate as ev, protocol as pc, shift as sh

PREP = dict(transform="w")
NAMES = {}


def load(a_):
    if a_.synthetic:
        from braintab_xc.synthetic import make_cohort
        A = make_cohort("ADNI", 700, prev=0.55, age=(74, 7), shift=0.0, seed=1, dem_frac=0.35)
        B = make_cohort("OASIS3", 800, prev=0.30, age=(70, 8), shift=1.0, seed=2, dem_frac=0.55,
                        drop=("thk_lh_frontalpole", "vol_rh_choroidplexus"))
    else:
        A, B = pd.read_csv(a_.a), pd.read_csv(a_.b)
    validate(A, "A"); validate(B, "B")
    NAMES.update(A=A.cohort.iloc[0], B=B.cohort.iloc[0])
    return A, B


def files(a_):
    return {} if a_.synthetic else {"A": a_.a, "B": a_.b}


def restrict(A, B, P):
    lo, hi = P["age_range"]
    return (A[(A.age >= lo) & (A.age <= hi)].reset_index(drop=True),
            B[(B.age >= lo) & (B.age <= hi)].reset_index(drop=True))


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def stage_freeze(a_, A, B, pdir):
    from braintab_xc.cohorts import age_overlap
    SP = pc.verify_source(f"{a_.out}/protocol_source", ROOT)   # ADNI protocol frozen earlier
    if SP is None and not a_.synthetic:
        raise RuntimeError("Freeze the source (ADNI) protocol first: scripts/00_freeze_source.py")
    if SP is not None and SP["source_data"]["sha256"] != pc.sha256_file(a_.a):
        raise RuntimeError("cohort A file differs from the one frozen in the source protocol.")
    A2, B2, (lo, hi) = age_overlap(A, B)
    fa = SP["source_eligible_features"] if SP else feature_cols(A2)
    feats, rep = common_space(A2, B2, [f for f in fa if f in A2], feature_cols(B2), pc.SETTINGS["min_feature_coverage"])
    maps = {}
    for k, f in files(a_).items():
        mj = f.replace(".csv", "_mapping.json")
        if os.path.exists(mj):
            maps[NAMES[k]] = json.load(open(mj)).get("map", {})
    cfgs = {}
    cdir = os.path.join(ROOT, "configs")
    for c in sorted(os.listdir(cdir)):
        if c.endswith(".yaml"):
            cfgs[c[:-5]] = open(os.path.join(cdir, c)).read()
    cov = rep.rename(columns={"cov_a": f"coverage_{NAMES['A']}", "cov_b": f"coverage_{NAMES['B']}"})
    P = pc.freeze(pdir, files(a_), feats, cov, maps=maps, cfgs=cfgs,
                  extra=dict(cohort_A=NAMES["A"], cohort_B=NAMES["B"], age_range=[float(lo), float(hi)],
                             features_only_in_A=rep.attrs["only_a"], features_only_in_B=rep.attrs["only_b"],
                             features_low_coverage=rep.index[~rep.kept].tolist(),
                             source_protocol_fingerprint=SP["fingerprint"] if SP else None))
    print(f"protocol frozen: {P['n_features']} common features, age {lo:.1f}-{hi:.1f} y, "
          f"fingerprint {P['fingerprint'][:12]}\n -> {pdir}/protocol.json, {pdir}/feature_dictionary.csv")


def stage_source(a_, A, B, P, out, models):
    with open(f"{out}/cohorts.txt", "w") as f:
        for n, d in (("A", A), ("B", B)):
            f.write(f"{n} = {NAMES[n]}  N={len(d)}\n{summary(d).round(2)}\n\n")
    print(open(f"{out}/cohorts.txt").read())
    lock = {"models": models, "e1": {}}
    for name, D in (("A", A), ("B", B)):
        f = f"{out}/E1_internal_{name}.csv"
        if not os.path.exists(f):
            res, oof = ev.internal_cv(D, P["features"], models, PREP)
            res.to_csv(f, index=False)
            pd.DataFrame(oof).assign(dx=D.dx.values).to_csv(f"{out}/E1_oof_{name}.csv", index=False)
        lock["e1"][name] = pc.sha256_file(f)
        r = pd.read_csv(f).groupby("model")[["auc", "bacc", "brier", "ece"]].mean().round(3)
        print(f"internal CV, {NAMES[name]}:\n{r}\n")
    lock["protocol_fingerprint"] = P["fingerprint"]
    lock["locked_utc"] = pd.Timestamp.now("UTC").isoformat()
    json.dump(lock, open(f"{out}/source_lock.json", "w"), indent=1)
    print("source-only protocol locked ->", f"{out}/source_lock.json")


def stage_external(a_, A, B, P, out, models, nboot):
    lock = f"{out}/source_lock.json"
    if not os.path.exists(lock):
        raise RuntimeError("Run the 'source' stage first (source-only protocol must be locked).")
    L = json.load(open(lock))
    if L["protocol_fingerprint"] != P["fingerprint"] or L["models"] != models:
        raise RuntimeError("source lock does not match the protocol or the model list.")
    feats = P["features"]; D = {"A": A, "B": B}
    for sn, tn in P["directions"]:
        S, T = D[sn], D[tn]; tag = f"{sn}to{tn}"; f = f"{out}/E2_external_{tag}.csv"
        if os.path.exists(f):
            continue
        Pr = ev.external(S, T, feats, models, PREP)
        oof = pd.read_csv(f"{out}/E1_oof_{tn}.csv"); y = T.dx.to_numpy()
        assert (oof.dx.to_numpy() == y).all()
        thr = float(S.dx.mean()); rows, e8 = [], []
        for m in models:
            r = dict(direction=f"{NAMES[sn]} -> {NAMES[tn]}", model=m, **bootstrap_metrics(y, Pr[m], thr, n=nboot))
            ilo, ihi = bootstrap_auc(y, oof[m].to_numpy(), n=nboot)
            d, dlo, dhi, p = bootstrap_auc_diff(y, oof[m].to_numpy(), Pr[m], n=nboot)
            r.update(internal_auc_target=all_metrics(y, oof[m].to_numpy())["auc"], internal_auc_lo=ilo,
                     internal_auc_hi=ihi, gap=d, gap_lo=dlo, gap_hi=dhi, gap_p=p)
            rows.append(r)
            e8.append(dict(direction=r["direction"], model=m, **sh.prior_shift(S.dx, y, Pr[m]), **sh.case_mix(T, Pr[m], S)))
        pd.DataFrame(rows).to_csv(f, index=False)
        pd.DataFrame(Pr).assign(dx=y, dx3=T.get("dx3")).to_csv(f.replace(".csv", "_pred.csv"), index=False)
        pd.DataFrame(e8).to_csv(f"{out}/E8_calibration_casemix_{tag}.csv", index=False)
        print(pd.DataFrame(rows)[["direction", "model", "auc", "auc_lo", "auc_hi", "bacc", "cal_slope", "cal_itl", "gap"]].round(3))
    f = f"{out}/E8_shift_summary.csv"
    if not os.path.exists(f):
        pop = sh.population(A, B).assign(cohort=[NAMES["A"], NAMES["B"]])
        dom = pd.DataFrame([dict(domain_auc_all=sh.domain_auc(A, B, feats), domain_auc_cn_only=sh.domain_auc(A, B, feats, cn_only=True))])
        pop.to_csv(f"{out}/E8_population.csv", index=False); dom.to_csv(f, index=False)
        fs = sh.feature_shift(A, B, feats); fs.to_csv(f"{out}/E8_feature_shift.csv", index=False)
        print(pop.round(2)); print(dom.round(3)); print("largest CN feature shifts:\n", fs.head(10).round(2))


def stage_supplementary(a_, A, B, P, out, models, nboot):
    if not os.path.exists(f"{out}/E2_external_AtoB.csv"):
        raise RuntimeError("Run the 'external' stage first; supplementary analyses come after the main analysis.")
    feats = P["features"]; D = {"A": A, "B": B}
    ks = tuple(int(k) for k in os.environ.get("XC_KS", "10,25,50,100").split(","))
    draws = int(os.environ.get("XC_DRAWS", "10"))
    sup = [m for m in available(P["supplementary_models"])]
    for sn, tn in P["directions"]:
        S, T = D[sn], D[tn]; tag = f"{sn}to{tn}"; thr = float(S.dx.mean()); y = T.dx.to_numpy()
        for name, adapt, ms in (("S1_target_z", True, models), ("S2_combat", "combat", models), ("S3_ensemble", False, sup)):
            f = f"{out}/{name}_{tag}.csv"
            if os.path.exists(f) or not ms:
                continue
            Pr = ev.external(S, T, feats, ms, PREP, target_adapt=adapt)
            pd.DataFrame([dict(direction=f"{NAMES[sn]} -> {NAMES[tn]}", model=m, analysis=name,
                               **bootstrap_metrics(y, p, thr, n=nboot)) for m, p in Pr.items()]).to_csv(f, index=False)
            pd.DataFrame(Pr).assign(dx=y).to_csv(f.replace(".csv", "_pred.csv"), index=False)
        f = f"{out}/S4_fewshot_{tag}.csv"
        if not os.path.exists(f):
            ev.fewshot(S, T, feats, models, PREP, ks=ks, draws=draws).to_csv(f, index=False)
        f = f"{out}/S5_uncertainty_{tag}.csv"
        if not os.path.exists(f):
            s5, per = ev.uncertainty_eval(S, T, feats, models, PREP, n_members=int(os.environ.get("XC_MEMBERS", "10")))
            s5.to_csv(f, index=False); per.to_csv(f.replace(".csv", "_per.csv"), index=False)
        f = f"{out}/S6_groups_{tag}.csv"
        if not os.path.exists(f):
            ev.group_external(S, T, feats, models, PREP).to_csv(f, index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["freeze", "source", "external", "supplementary", "all"])
    ap.add_argument("--a"); ap.add_argument("--b"); ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--out", default="results"); ap.add_argument("--task", default="cn_vs_ci", choices=list(TASKS))
    ap.add_argument("--nboot", type=int, default=2000)
    a_ = ap.parse_args(); t0 = time.time()
    pdir = f"{a_.out}/protocol"; os.makedirs(a_.out, exist_ok=True)
    pc.verify_source(f"{a_.out}/protocol_source", ROOT)      # stops if analysis code changed
    A, B = load(a_)
    stages = ["freeze", "source", "external", "supplementary"] if a_.stage == "all" else [a_.stage]
    if "freeze" in stages:
        if a_.task != "cn_vs_ci":
            raise SystemExit("freeze uses the primary task (cn_vs_ci) only")
        stage_freeze(a_, A, B, pdir); stages.remove("freeze")
    if not stages:
        return
    P = pc.verify(pdir, files(a_))
    A, B = restrict(make_task(A, a_.task), make_task(B, a_.task), P)
    assert_no_label_inputs(P["features"])
    models = available(P["main_models"])
    if set(models) != set(P["main_models"]):
        print("WARNING: not installed:", sorted(set(P["main_models"]) - set(models)))
    P = pc.verify(pdir, files(a_), P["features"], models)
    out = f"{a_.out}/{a_.task}"; os.makedirs(out, exist_ok=True)
    for s in stages:
        print(f"\n===== {s} | task {a_.task}: {TASKS[a_.task]} =====")
        {"source": lambda: stage_source(a_, A, B, P, out, models),
         "external": lambda: stage_external(a_, A, B, P, out, models, a_.nboot),
         "supplementary": lambda: stage_supplementary(a_, A, B, P, out, models, a_.nboot)}[s]()
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
