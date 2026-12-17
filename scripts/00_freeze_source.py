"""Freeze the SOURCE (ADNI) protocol before any second cohort or external result exists.

python scripts/00_freeze_source.py            -> results/protocol_source/
  protocol_source.json          labels, QC rules, ADNI-eligible features, covariate handling,
                                model settings, second-cohort label rules, SHA-256 of the ADNI
                                cohort file and of every analysis-code file, fingerprint
  source_feature_dictionary.csv one row per ADNI-eligible feature with its coverage
  PROTOCOL_SOURCE.md            the same in plain words (for the supervisor)
Run once. Afterwards the analysis code cannot change without the run stopping.
"""
import json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); os.chdir(ROOT)
import pandas as pd, yaml
from braintab_xc import protocol as pc
from braintab_xc.schema import validate

P_ = yaml.safe_load(open("configs/paths.yaml"))
out = os.path.join(P_["out"], "protocol_source")
df = pd.read_csv(P_["adni"]); validate(df, "ADNI")
cfg = {"adni": open("configs/adni.yaml").read()}
P = pc.freeze_source(out, P_["adni"], df, ROOT, cfg, report_file="data/ADNI_BUILD_REPORT.txt")
L = [f"# Frozen source protocol (ADNI)", "",
     f"Frozen (UTC): {P['created_utc']}  ", f"Fingerprint (SHA-256): `{P['fingerprint']}`  ",
     f"ADNI cohort file: {P['source_data']['path']} (SHA-256 `{P['source_data']['sha256'][:16]}...`), "
     f"N = {P['source_data']['n']}, dx3 counts (0 CN / 1 MCI / 2 dementia) = {P['source_data']['dx3_counts']}", "",
     "## Labels", f"- {P['labels']['source']}", f"- Primary: {P['labels']['primary_task']}",
     f"- Secondary: {P['labels']['secondary_task']}", "", "## QC", f"- {P['qc']}", "",
     "## Features", f"- Rule: {P['feature_rule']}",
     f"- ADNI-eligible features: {P['n_source_eligible']} (excluded for coverage < 90%: {len(P['source_excluded_low_coverage'])})", "",
     "## Age, sex, ICV and missing values", f"- {P['covariates']}", f"- Imputation: {P['imputation']}",
     f"- Age overlap with the second cohort: {P['age_overlap']}", "",
     "## Models (fixed settings, no tuning on the target)"] + \
    [f"- {k}: {v}" for k, v in P["model_settings"].items()] + \
    [f"- Threshold: {P['threshold_rule']}", f"- Main analysis: {P['main_analysis']}",
     f"- Metrics: {', '.join(P['metrics'])}; CI: {P['ci']}", f"- Internal CV: {P['internal_cv']}", "",
     "## Second-cohort label rules (pre-specified)"] + \
    [f"- {k}: {v}" for k, v in P["second_cohort_label_rules"].items()] + \
    ["", "## Locked analysis code (SHA-256)"] + [f"- {k}: `{v[:16]}...`" for k, v in P["code_sha256"].items()]
open(os.path.join(out, "PROTOCOL_SOURCE.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L)); print(f"\nwritten {out}")
