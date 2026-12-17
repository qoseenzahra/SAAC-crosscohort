"""Engineered FreeSurfer features (deterministic: no parameters are fitted, so they cannot
leak information between training and test rows).

Added on top of the regional features when XC_FEATURES=plus:
  * AD-signature cortical thickness (Jack et al., 2015, Alzheimers Dement 11:740):
    surface-weighted mean of entorhinal, inferior temporal, middle temporal and fusiform
    thickness, both hemispheres; equal weights when areas are not available.
  * bilateral means of every region (noise of single-hemisphere estimates is halved)
  * hemispheric asymmetry |L - R| / ((L + R)/2) for the medial temporal structures
  * ventricle-to-hippocampus volume ratio (combines atrophy and CSF expansion)
"""
import numpy as np
import pandas as pd

AD_SIG = ["entorhinal", "inferiortemporal", "middletemporal", "fusiform"]
MTL = ["hippocampus", "amygdala", "entorhinal", "parahippocampal"]


def add_engineered(df, feats):
    out = {}
    have = set(feats)
    # AD-signature thickness
    cols = [f"thk_{h}_{r}" for h in ("lh", "rh") for r in AD_SIG if f"thk_{h}_{r}" in have]
    if len(cols) >= 4:
        w = []
        for c in cols:
            a = c.replace("thk_", "area_")
            w.append(df[a] if a in df else pd.Series(1.0, index=df.index))
        W = pd.concat(w, axis=1).to_numpy(float); T = df[cols].to_numpy(float)
        out["eng_adsig_thk"] = np.nansum(T * W, 1) / np.nansum(np.where(np.isnan(T), 0, W), 1)
    # bilateral means
    for c in feats:
        if "_lh_" in c:
            r = c.replace("_lh_", "_rh_")
            if r in have:
                out["eng_bi_" + c.replace("_lh_", "_")] = (df[c] + df[r]) / 2
    # asymmetry of medial temporal structures
    for s in MTL:
        for pre in ("vol", "thk", "gmv"):
            l, r = f"{pre}_lh_{s}", f"{pre}_rh_{s}"
            if l in have and r in have:
                out[f"eng_asym_{pre}_{s}"] = (df[l] - df[r]).abs() / ((df[l] + df[r]) / 2 + 1e-8)
    # ventricle / hippocampus
    v = [c for c in ("vol_lh_latvent", "vol_rh_latvent", "vol_lh_inflatvent", "vol_rh_inflatvent") if c in have]
    h = [c for c in ("vol_lh_hippocampus", "vol_rh_hippocampus") if c in have]
    if v and h:
        out["eng_vent_hipp_ratio"] = df[v].sum(1) / (df[h].sum(1) + 1e-8)
    E = pd.DataFrame(out, index=df.index)
    return pd.concat([df, E], axis=1), list(feats) + list(E.columns)
