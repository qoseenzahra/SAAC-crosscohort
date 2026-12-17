"""Build data/adni.csv from the ADNIMERGE2-era files and write data/ADNI_BUILD_REPORT.txt
(counts and variable names only - no participant-level values).

python scripts/01b_build_adni2.py
"""
import json, os, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE)
import pandas as pd, yaml
from braintab_xc.cohorts import load_adni2
from braintab_xc.schema import feature_cols

R = os.path.join(HERE, "data", "raw", "adni")
cfg = yaml.safe_load(open(os.path.join(HERE, "configs", "adni.yaml")))
files = dict(fs=os.path.join(R, "UCSFFSX7_13Nov2026.csv"), dxsum=os.path.join(R, "csv", "DXSUM.csv"),
             demog=os.path.join(R, "csv", "PTDEMOG.csv"), dic=os.path.join(R, "DATADIC_13Nov2026.csv"))
for k, p in files.items():
    if not os.path.exists(p):
        import glob
        alt = sorted(glob.glob(os.path.join(R, "**", {"fs": "UCSFFSX7*.csv", "dxsum": "DXSUM*.csv",
                                                       "demog": "PTDEMOG*.csv", "dic": "DATADIC*.csv"}[k]), recursive=True))
        if not alt:
            sys.exit(f"missing {k}: {p}")
        files[k] = alt[0]
df, rep = load_adni2(files["fs"], files["dxsum"], files["demog"], files["dic"], cfg)
out = os.path.join(HERE, "data", "adni.csv"); df.to_csv(out, index=False)
dic = pd.read_csv(files["dic"], low_memory=False)
etiv_txt = dic.loc[dic.FLDNAME.astype(str) == cfg["fs_etiv"], "TEXT"].astype(str).unique().tolist()
f = feature_cols(df); kinds = pd.Series([c.split("_")[0] for c in f]).value_counts().to_dict()
lines = ["ADNI BUILD REPORT (aggregate counts and variable names only)",
         f"files: { {k: os.path.basename(v) for k, v in files.items()} }",
         f"FreeSurfer rows / participants in file: {rep['n_fs_rows']} / {rep['n_fs_subjects']}",
         f"OVERALLQC counts (all rows): {rep['qc_counts']}  -> kept: {cfg['fs_qc_pass']}",
         f"DXSUM DIAGNOSIS value counts (all visits): {rep['dxsum_diagnosis_values']}",
         f"scans with diagnosis at same visit: {rep['dx_matched_same_visit']}; filled from nearest exam (<= {cfg['max_dx_gap_days']} d): {rep['dx_matched_nearest']}",
         f"STATUS counts: {rep.get('status_counts')}",
         f"PTGENDER values: {rep.get('ptgender_values')} | parsed sex rows: {rep.get('sex_parsed')}",
         f"PTDOB formats (digits shown as 9): {rep.get('ptdob_formats')} | PTDOBYY non-missing: {rep.get('ptdobyy_nonmissing')} | parsed DOB rows: {rep.get('dob_parsed')}",
         f"participants dropped for missing age/sex: {rep['missing_age_or_sex']}",
         f"FINAL participants (one baseline scan each): {rep['n_final']}",
         f"dx3 counts (0 CN, 1 MCI, 2 dementia): {rep['dx3_counts']}",
         f"age mean (SD), range: {df.age.mean():.1f} ({df.age.std():.1f}), {df.age.min():.1f}-{df.age.max():.1f}",
         f"female %: {100*df.sex.mean():.1f}",
         f"field strength counts: {df.field_strength.astype(str).value_counts().to_dict()}",
         f"eTIV column {cfg['fs_etiv']} described as: {etiv_txt}; missing eTIV: {int(df.etiv.isna().sum())}",
         f"features mapped: {len(f)} {kinds}",
         f"FreeSurfer columns not mapped ({len(rep['unmapped'])}): {rep['unmapped'][:80]}",
         f"feature missingness: max {df[f].isna().mean().max():.3f}, features with >10% missing: {int((df[f].isna().mean() > 0.1).sum())}"]
txt = "\n".join(lines); print(txt)
open(os.path.join(HERE, "data", "ADNI_BUILD_REPORT.txt"), "w", encoding="utf-8").write(txt + "\n")
json.dump({"map": rep["map"]}, open(os.path.join(HERE, "data", "adni_mapping.json"), "w"), indent=1)
print("\nwritten data/adni.csv and data/ADNI_BUILD_REPORT.txt")
