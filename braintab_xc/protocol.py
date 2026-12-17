"""Frozen analysis protocol.

`freeze` is run ONCE, before any model is trained. It fixes, from feature NAMES and their
missingness only (no diagnosis, no model output), the common feature dictionary, plus the
tasks, diagnosis rules, models, preprocessing, threshold rule, seeds and bootstrap settings.
Everything is written to protocol/ with a SHA-256 fingerprint. Every later stage calls
`verify`, which stops the run if the data files, feature list or settings differ from the
frozen protocol, so nothing can be changed after external results have been seen.
"""
import datetime, hashlib, json, os
import pandas as pd
from .schema import assert_no_label_inputs
from .mapper import feature_group

MAIN_MODELS = ["LR", "RF", "XGBoost", "TabM", "TabICL-v1"]          # reported in the main paper
SUPPLEMENTARY_MODELS = ["Ensemble"]                                   # additional analysis only
SETTINGS = dict(
    version="BrainTab-XC protocol 1.0",
    primary_task="cn_vs_ci", secondary_tasks=["cn_vs_dem"],
    main_analysis="pure external validation, source-only training, both directions",
    directions=[["A", "B"], ["B", "A"]],
    main_models=MAIN_MODELS, supplementary_models=SUPPLEMENTARY_MODELS,
    supplementary_analyses=["E3 target z-scoring (unlabelled target)", "E3b ComBat (unlabelled target)",
                            "E4 few-shot", "E5 conformal", "E6 selective prediction", "E7 feature groups",
                            "ensemble"],
    preprocessing="median imputation + normative W-scores (age, sex, eTIV) fitted on training CN only",
    threshold_rule="probability >= CI prevalence of the training (source) cohort",
    metrics=["AUC", "balanced accuracy", "sensitivity", "specificity", "Brier", "ECE",
             "calibration slope", "calibration-in-the-large"],
    ci="stratified bootstrap over target participants, 2000 resamples, percentile 95% CI",
    internal_cv="5-fold x 3 repeats, stratified, seed 2026",
    age_overlap="both cohorts restricted to their common 2nd-98th age percentile range",
    min_feature_coverage=0.9,
    label_defining_variables_excluded=["MMSE", "CDR", "CDR-SB", "ADAS", "MoCA", "FAQ", "ECog",
                                       "RAVLT", "logical memory", "APOE", "amyloid/tau PET", "CSF"],
)


def sha256_file(path, block=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(block), b""):
            h.update(b)
    return h.hexdigest()


def _sha(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def feature_dictionary(feats, maps=None):
    """One row per common feature: canonical name, measure, hemisphere, region, lobar group,
    and the original column name in each cohort's release (when the mapping report exists)."""
    maps = maps or {}
    inv = {k: {v: s for s, v in m.items()} for k, m in maps.items()}
    rows = []
    for f in feats:
        pre, hemi, reg = (f.split("_", 2) + ["", ""])[:3]
        grp = next((g for g in ("temporal", "frontal", "parietal", "occipital", "cingulate")
                    if f in feature_group([f], g)), "subcortical" if pre == "vol" else "other")
        r = dict(feature=f, measure={"thk": "cortical thickness (mm)", "area": "surface area (mm2)",
                                     "gmv": "grey-matter volume (mm3)", "vol": "volume (mm3)",
                                     "eng": "engineered"}.get(pre, pre),
                 hemisphere=hemi, region=reg, group=grp)
        for k, m in inv.items():
            r[f"source_column_{k}"] = m.get(f, "")
        rows.append(r)
    return pd.DataFrame(rows)


def freeze(out_dir, files, feats, coverage, extra=None, maps=None, cfgs=None):
    os.makedirs(out_dir, exist_ok=True)
    assert_no_label_inputs(feats)
    if os.path.exists(f"{out_dir}/protocol.json"):
        raise FileExistsError(f"{out_dir}/protocol.json exists: a protocol is frozen once. "
                              "Delete the folder only if NO model has been run yet.")
    fd = feature_dictionary(feats, maps).merge(coverage, left_on="feature", right_index=True, how="left")
    fd.to_csv(f"{out_dir}/feature_dictionary.csv", index=False)
    P = dict(SETTINGS, **(extra or {}))
    P["created_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    P["data_files"] = {k: dict(path=os.path.basename(v), sha256=sha256_file(v)) for k, v in files.items() if v}
    P["n_features"] = len(feats); P["features"] = list(feats); P["features_sha256"] = _sha(list(feats))
    P["cohort_configs"] = cfgs or {}
    P["fingerprint"] = _sha({k: v for k, v in P.items() if k not in ("created_utc", "fingerprint")})
    json.dump(P, open(f"{out_dir}/protocol.json", "w"), indent=1)
    return P


def verify(out_dir, files=None, feats=None, models=None):
    """Stop if the run differs from the frozen protocol. Returns the protocol dict."""
    path = f"{out_dir}/protocol.json"
    if not os.path.exists(path):
        raise RuntimeError("No frozen protocol. Run the 'freeze' stage first.")
    P = json.load(open(path))
    fp = _sha({k: v for k, v in P.items() if k not in ("created_utc", "fingerprint")})
    if fp != P["fingerprint"]:
        raise RuntimeError("protocol.json was edited after freezing (fingerprint mismatch).")
    for k, v in (files or {}).items():
        if v and k in P["data_files"] and sha256_file(v) != P["data_files"][k]["sha256"]:
            raise RuntimeError(f"data file '{k}' changed after the protocol was frozen.")
    if feats is not None and list(feats) != P["features"]:
        raise RuntimeError("feature list differs from the frozen feature dictionary.")
    if models is not None and not set(models) <= set(P["main_models"]) | set(P["supplementary_models"]):
        raise RuntimeError(f"models {models} are not in the frozen protocol.")
    return P


# --------------------------------------------------------------------------------------
# Stage 0: SOURCE (ADNI) protocol lock, made before any second cohort is available.
# It fixes labels, QC rules, the ADNI-eligible feature list, covariate handling, model
# settings and the exact analysis CODE (SHA-256 of every file that trains or scores a
# model). The joint freeze with the second cohort may then only intersect features by the
# pre-specified coverage rule; it cannot add models, change settings or edit code.
# --------------------------------------------------------------------------------------
CODE_FILES = ["braintab_xc/models.py", "braintab_xc/evaluate.py", "braintab_xc/harmonize.py",
              "braintab_xc/metrics.py", "braintab_xc/calibrate.py", "braintab_xc/schema.py",
              "braintab_xc/tasks.py", "braintab_xc/shift.py", "braintab_xc/protocol.py",
              "scripts/run_crosscohort.py"]

SOURCE_RULES = dict(
    labels=dict(
        source="ADNI DXSUM.DIAGNOSIS at the scan visit (RID + VISCODE2), else nearest DXSUM exam "
               "within 90 days; TEAM_NODX and missing are excluded",
        dx3={"CN": 0, "MCI": 1, "Dementia": 2},
        primary_task="cn_vs_ci: CN = 0 vs CI = MCI + dementia = 1",
        secondary_task="cn_vs_dem: CN = 0 vs dementia = 1 (MCI excluded); sensitivity analysis only"),
    qc="UCSF FreeSurfer 7.x cross-sectional table (UCSFFSX7); OVERALLQC in {Pass, Partial}; "
       "Fail, 'hippocampus only' and un-QC'd scans excluded; earliest eligible scan per participant",
    feature_rule="ADNI-eligible = mapped Desikan-Killiany thickness / area / grey-matter volume and "
                 "aseg volumes with >= 90% non-missing values in ADNI; final common set = ADNI-eligible "
                 "features that also have >= 90% non-missing values in the second cohort after the age "
                 "overlap (computed from missingness only, never from diagnoses or model outputs)",
    imputation="median, fitted inside each training fold / on the training cohort only",
    covariates="normative W-scores: each feature regressed on age, sex and intracranial volume in the "
               "cognitively normal participants of the TRAINING data only; age, sex and ICV are not "
               "model inputs themselves",
    age_overlap="both cohorts restricted to their common 2nd-98th age percentile range",
    model_settings=dict(
        LR="L2 logistic regression, C = 1.0, standardised inputs",
        RF="500 trees, min_samples_leaf = 3, max_features = sqrt",
        XGBoost="300 trees, max_depth 3, learning rate 0.05, subsample 0.8, colsample 0.8",
        TabM="k = 32 heads, AdamW lr 1e-3, wd 3e-4, batch 128, <= 100 epochs, early stopping on 15% of training data",
        **{"TabICL-v1": "official checkpoint tabicl-classifier-v1-20250208, 32 estimators, no fine-tuning"}),
    no_tuning_on_target="no hyperparameter, feature or threshold choice uses target-cohort labels or results",
    second_cohort_label_rules=dict(
        NACC="UDS NACCUDSD at the visit nearest the MRI (<= 365 days): 1 normal cognition -> CN, 3 MCI -> MCI, "
             "4 dementia -> dementia; 2 impaired-not-MCI excluded",
        AIBL="DXCURREN at the MRI visit: 1 HC -> CN, 2 MCI -> MCI, 3 AD -> dementia",
        OASIS12="global CDR at the MRI session: 0 -> CN, 0.5 -> MCI-equivalent, >= 1 -> dementia"),
)


def adni_eligible(df, min_cov=0.9):
    from .schema import feature_cols
    f = feature_cols(df)
    cov = df[f].notna().mean()
    sd = df[f].std(numeric_only=True)
    keep = [c for c in f if cov[c] >= min_cov and sd.get(c, 0) > 0]
    return keep, cov


def freeze_source(out_dir, data_file, df, root, cfg_texts=None, report_file=None):
    os.makedirs(out_dir, exist_ok=True)
    path = f"{out_dir}/protocol_source.json"
    if os.path.exists(path):
        raise FileExistsError(f"{path} exists: the source protocol is frozen once.")
    keep, cov = adni_eligible(df, SETTINGS["min_feature_coverage"])
    assert_no_label_inputs(keep)
    fd = feature_dictionary(keep).merge(cov.rename("coverage_source"), left_on="feature", right_index=True)
    fd.to_csv(f"{out_dir}/source_feature_dictionary.csv", index=False)
    P = dict(SETTINGS, **SOURCE_RULES)
    P["stage"] = "source protocol (ADNI), frozen before any second-cohort data or external result"
    P["created_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    P["source_cohort"] = str(df["cohort"].iloc[0])
    P["source_data"] = dict(path=os.path.basename(data_file), sha256=sha256_file(data_file), n=int(len(df)),
                            dx3_counts={str(k): int(v) for k, v in df["dx3"].value_counts().sort_index().items()})
    if report_file and os.path.exists(report_file):
        P["source_build_report_sha256"] = sha256_file(report_file)
    P["source_eligible_features"] = keep; P["n_source_eligible"] = len(keep)
    P["source_excluded_low_coverage"] = [c for c in cov.index if c not in keep]
    P["code_sha256"] = {f: sha256_file(os.path.join(root, f)) for f in CODE_FILES}
    P["cohort_configs"] = cfg_texts or {}
    P["fingerprint"] = _sha({k: v for k, v in P.items() if k not in ("created_utc", "fingerprint")})
    json.dump(P, open(path, "w"), indent=1)
    return P


def verify_source(out_dir, root):
    """Stop if the source protocol was edited or any analysis code changed since freezing."""
    path = f"{out_dir}/protocol_source.json"
    if not os.path.exists(path):
        return None
    P = json.load(open(path))
    if _sha({k: v for k, v in P.items() if k not in ("created_utc", "fingerprint")}) != P["fingerprint"]:
        raise RuntimeError("protocol_source.json was edited after freezing.")
    for f, h in P["code_sha256"].items():
        if sha256_file(os.path.join(root, f)) != h:
            raise RuntimeError(f"analysis code changed after the source protocol was frozen: {f}")
    return P
