"""REVISION (Dec 2026) copy of 23_build_nacc.py with the scan-visit window as argument. Build data/nacc.csv (common schema) from NACC SCAN MRI (FreeSurfer v7.2, 3T) + UDS diagnoses.
Rules fixed in results/nacc/NACC_PREREGISTRATION.txt before any diagnosis was linked:
earliest SBM scan per NACCID; UDS visit closest to the scan, |gap| <= 180 days;
NACCUDSD 1 = CN (0), 3 = MCI (1), 4 = dementia (2); 2 excluded. NACCSEX 2 = female -> 1 (checked against GENWOMAN).
python scripts/23_build_nacc.py [path/to/investigator_nacc75.csv]"""
import os, re, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE); os.chdir(HERE)
import numpy as np, pandas as pd
from braintab_xc.schema import validate, feature_cols
SBM = "data/raw/nacc/investigator_scan_clariti_mrisbm_nacc75.csv"
UDS = "data/raw/nacc/derived/uds_min.csv"; WIN = int(sys.argv[1]) if len(sys.argv) > 1 else 180
s = pd.read_csv(SBM, low_memory=False)
s["scandt"] = pd.to_datetime(s.SCANDT, errors="coerce")
s = s.dropna(subset=["scandt"]).sort_values(["NACCID", "scandt"]).groupby("NACCID", as_index=False).first()
# --- feature mapping to canonical names
SUB = {"LEFTLATERALVENTRICLE": "vol_lh_latvent", "RIGHTLATERALVENTRICLE": "vol_rh_latvent", "LEFTINFLATVENT": "vol_lh_inflatvent",
       "RIGHTINFLATVENT": "vol_rh_inflatvent", "LEFTCEREBELLUMWHITEMATTER": "vol_lh_cerebellumwm", "RIGHTCEREBELLUMWHITEMATTER": "vol_rh_cerebellumwm",
       "LEFTCEREBELLUMCORTEX": "vol_lh_cerebellumcortex", "RIGHTCEREBELLUMCORTEX": "vol_rh_cerebellumcortex", "LEFTTHALAMUSPROPER": "vol_lh_thalamus",
       "RIGHTTHALAMUSPROPER": "vol_rh_thalamus", "LEFTCAUDATE": "vol_lh_caudate", "RIGHTCAUDATE": "vol_rh_caudate", "LEFTPUTAMEN": "vol_lh_putamen",
       "RIGHTPUTAMEN": "vol_rh_putamen", "LEFTPALLIDUM": "vol_lh_pallidum", "RIGHTPALLIDUM": "vol_rh_pallidum", "3RDVENTRICLE": "vol_mid_3rdventricle",
       "4THVENTRICLE": "vol_mid_4thventricle", "BRAINSTEM": "vol_mid_brainstem", "LEFTHIPPOCAMPUS": "vol_lh_hippocampus", "RIGHTHIPPOCAMPUS": "vol_rh_hippocampus",
       "LEFTAMYGDALA": "vol_lh_amygdala", "RIGHTAMYGDALA": "vol_rh_amygdala", "CSF": "vol_mid_csf", "LEFTACCUMBENSAREA": "vol_lh_accumbens",
       "RIGHTACCUMBENSAREA": "vol_rh_accumbens", "LEFTVENTRALDC": "vol_lh_ventraldc", "RIGHTVENTRALDC": "vol_rh_ventraldc",
       "LEFTCHOROIDPLEXUS": "vol_lh_choroidplexus", "RIGHTCHOROIDPLEXUS": "vol_rh_choroidplexus", "CCPOSTERIOR": "vol_mid_ccposterior",
       "CCMIDPOSTERIOR": "vol_mid_ccmidposterior", "CCCENTRAL": "vol_mid_cccentral", "CCMIDANTERIOR": "vol_mid_ccmidanterior", "CCANTERIOR": "vol_mid_ccanterior"}
ren = dict(SUB)
for c in s.columns:
    m = re.fullmatch(r"(LH|RH)([A-Z]+)(GVOL|SAREA|AVGTH)", c)
    if m:
        ren[c] = {"GVOL": "gmv", "SAREA": "area", "AVGTH": "thk"}[m.group(3)] + f"_{m.group(1).lower()}_{m.group(2).lower()}"
F = s[list(ren)].rename(columns=ren).apply(pd.to_numeric, errors="coerce")
F[F < 0] = np.nan
# --- UDS diagnosis
u = pd.read_csv(UDS, usecols=["NACCID", "VISITDATE", "NACCUDSD", "NACCAGE", "NACCSEX"], low_memory=False)
u["vdate"] = pd.to_datetime(u.VISITDATE, errors="coerce"); u["SEX"] = u.NACCSEX
u = u.dropna(subset=["vdate"])
m = s[["NACCID", "scandt"]].merge(u, on="NACCID", how="inner")
m["gap"] = (m.vdate - m.scandt).dt.days.abs()
m = m.sort_values(["NACCID", "gap"]).groupby("NACCID", as_index=False).first()
n_scan = len(s); n_link = len(m)
m = m[m.gap <= WIN]; n_win = len(m)
DX = {1: 0, 3: 1, 4: 2}
m = m[m.NACCUDSD.isin(DX)]; n_dx = len(m)
m = m[m.NACCAGE.between(18, 120) & m.SEX.isin([1, 2])]
S = s.set_index("NACCID"); Fi = F.set_index(s.NACCID)
out = pd.DataFrame({"subject": "nacc_" + m.NACCID.astype(str), "cohort": "NACC", "age": m.NACCAGE.astype(float).to_numpy(),
                    "sex": (m.SEX == 2).astype(int).to_numpy(), "dx3": m.NACCUDSD.map(DX).astype(int).to_numpy(),
                    "field_strength": "3T", "etiv": pd.to_numeric(S.loc[m.NACCID, "ESTIMATEDTOTALINTRACRANIALVOL"], errors="coerce").to_numpy()})
out["dx"] = (out.dx3 > 0).astype(int)
out = pd.concat([out.reset_index(drop=True), Fi.loc[m.NACCID].reset_index(drop=True)], axis=1)
out = out.dropna(subset=["etiv"])
try:
    validate(out, "NACC")
except Exception as e:
    print("schema note:", e)

out.to_csv(f"data/raw/nacc/derived/nacc_win{WIN}.csv", index=False)
f = feature_cols(out)
L = ["NACC BUILD REPORT (aggregate counts only; second held-out cohort)",
     f"participants with SCAN FreeSurfer: {n_scan} | with any UDS visit: {n_link} | visit within 180 d: {n_win} | CN/MCI/dementia: {n_dx} | final: {len(out)}",
     f"CN / MCI / dementia: {int((out.dx3 == 0).sum())} / {int((out.dx3 == 1).sum())} / {int((out.dx3 == 2).sum())}",
     f"age mean (SD): {out.age.mean():.1f} ({out.age.std():.1f}); female %: {100 * out.sex.mean():.1f}; median scan-visit gap (d): {m.gap.median():.0f}",
     f"features mapped: {len(f)}"]
print("\n".join(L))
