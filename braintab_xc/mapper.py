"""Common Brain Phenotype Space (CBPS).

Maps cohort-specific FreeSurfer variable names onto one canonical vocabulary so that a
model trained on one cohort can be applied, column by column, to another.

Canonical names
  thk_<hemi>_<region>   mean cortical thickness (mm), Desikan-Killiany parcel
  area_<hemi>_<region>  white-surface area (mm^2)
  gmv_<hemi>_<region>   cortical grey-matter volume (mm^3)
  vol_<hemi>_<struct>   subcortical (aseg) volume (mm^3); hemi = lh | rh | mid
Supported inputs
  * FreeSurfer stats tables (aparcstats2table / asegstats2table) as used by OASIS-3:
      lh_superiorfrontal_thickness, lh_superiorfrontal_area, lh_superiorfrontal_volume,
      Left-Hippocampus, Left-Hippocampus_volume, 3rd-Ventricle ...
  * Dictionary-coded tables such as ADNI UCSFFSX (columns ST##CV, ST##TA, ...), mapped
    through the cohort's data dictionary text, e.g.
      "Cortical Thickness Average of LeftSuperiorFrontal",
      "Volume (WM Parcellation) of LeftHippocampus".
Names that do not resolve to a known region are dropped and reported, never guessed.
"""
import re
import pandas as pd

DK = ["bankssts", "caudalanteriorcingulate", "caudalmiddlefrontal", "cuneus", "entorhinal",
      "fusiform", "inferiorparietal", "inferiortemporal", "isthmuscingulate", "lateraloccipital",
      "lateralorbitofrontal", "lingual", "medialorbitofrontal", "middletemporal",
      "parahippocampal", "paracentral", "parsopercularis", "parsorbitalis", "parstriangularis",
      "pericalcarine", "postcentral", "posteriorcingulate", "precentral", "precuneus",
      "rostralanteriorcingulate", "rostralmiddlefrontal", "superiorfrontal", "superiorparietal",
      "superiortemporal", "supramarginal", "frontalpole", "temporalpole", "transversetemporal",
      "insula"]
ASEG_BI = {"hippocampus": "hippocampus", "amygdala": "amygdala", "thalamus": "thalamus",
           "thalamusproper": "thalamus", "caudate": "caudate", "putamen": "putamen",
           "pallidum": "pallidum", "accumbensarea": "accumbens", "accumbens": "accumbens",
           "ventraldc": "ventraldc", "lateralventricle": "latvent",
           "inflatvent": "inflatvent", "inferiorlateralventricle": "inflatvent",
           "cerebellumcortex": "cerebellumcortex",
           "cerebellumwhitematter": "cerebellumwm", "cerebellumwm": "cerebellumwm",
           "choroidplexus": "choroidplexus", "vessel": "vessel"}
ASEG_MID = {"3rdventricle": "3rdventricle", "thirdventricle": "3rdventricle",
            "4thventricle": "4thventricle", "fourthventricle": "4thventricle",
            "brainstem": "brainstem", "csf": "csf", "ccposterior": "ccposterior",
            "ccmidposterior": "ccmidposterior", "cccentral": "cccentral",
            "ccmidanterior": "ccmidanterior", "ccanterior": "ccanterior",
            "corpuscallosumposterior": "ccposterior", "corpuscallosummidposterior": "ccmidposterior",
            "corpuscallosumcentral": "cccentral", "corpuscallosummidanterior": "ccmidanterior",
            "corpuscallosumanterior": "ccanterior"}
DK_GROUPS = {  # lobar grouping used for feature-group analyses (Desikan et al., 2006)
    "frontal": ["superiorfrontal", "rostralmiddlefrontal", "caudalmiddlefrontal",
                "parsopercularis", "parstriangularis", "parsorbitalis", "lateralorbitofrontal",
                "medialorbitofrontal", "precentral", "paracentral", "frontalpole"],
    "temporal": ["superiortemporal", "middletemporal", "inferiortemporal", "bankssts",
                 "fusiform", "transversetemporal", "entorhinal", "temporalpole",
                 "parahippocampal"],
    "parietal": ["superiorparietal", "inferiorparietal", "supramarginal", "postcentral",
                 "precuneus"],
    "occipital": ["lateraloccipital", "lingual", "cuneus", "pericalcarine"],
    "cingulate": ["rostralanteriorcingulate", "caudalanteriorcingulate", "posteriorcingulate",
                  "isthmuscingulate"],
    "insula": ["insula"],
}
MEASURE = {"thickness": "thk", "thickavg": "thk", "thick": "thk", "area": "area",
           "surfarea": "area", "volume": "gmv", "grayvol": "gmv", "vol": "gmv"}


def _tok(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _hemi(s):
    s = s.lower()
    if s in ("lh", "left", "l"):
        return "lh"
    if s in ("rh", "right", "r"):
        return "rh"
    return None


def parse_fs_name(name):
    """Return canonical name for a FreeSurfer-table column, or None."""
    n = name.strip()
    # cortical: lh_region_measure | lh.region.measure
    m = re.match(r"^(lh|rh)[._]([A-Za-z]+)[._]([A-Za-z]+)$", n)
    if m and _tok(m.group(2)) in DK and _tok(m.group(3)) in MEASURE:
        return f"{MEASURE[_tok(m.group(3))]}_{m.group(1)}_{_tok(m.group(2))}"
    # aseg bilateral: Left-Hippocampus[_volume]
    m = re.match(r"^(Left|Right)[-_]([A-Za-z0-9_-]+?)(?:_volume|_Volume_mm3)?$", n)
    if m:
        t = _tok(m.group(2))
        if t in ASEG_BI:
            return f"vol_{_hemi(m.group(1))}_{ASEG_BI[t]}"
    # aseg midline
    t = _tok(re.sub(r"(_volume|_Volume_mm3)$", "", n))
    if t in ASEG_MID:
        return f"vol_mid_{ASEG_MID[t]}"
    return None


def parse_dictionary_text(text):
    """Map data-dictionary descriptions (e.g. ADNI UCSFFSX) to canonical names."""
    s = text.strip()
    pats = [(r"(?:Cortical )?Thickness Average(?: \(aparc\.stats\))? of (Left|Right)(\w+)", "thk"),
            (r"Surface Area(?: \(aparc\.stats\))? of (Left|Right)(\w+)", "area"),
            (r"(?:Volume \(Cortical Parcellation\)|Cortical Volume \(aparc\.stats\)) of (Left|Right)(\w+)", "gmv")]
    for p, meas in pats:
        m = re.search(p, s)
        if m and _tok(m.group(2)) in DK:
            return f"{meas}_{_hemi(m.group(1))}_{_tok(m.group(2))}"
    m = re.search(r"(?:Volume \((?:WM|Subcortical) Parcellation\)|Subcortical Volume \(aseg\.stats\)) of (Left|Right)?(\w+)", s)
    if m:
        t = _tok(m.group(2))
        if m.group(1) and t in ASEG_BI:
            return f"vol_{_hemi(m.group(1))}_{ASEG_BI[t]}"
        if not m.group(1) and t in ASEG_MID:
            return f"vol_mid_{ASEG_MID[t]}"
    return None


def rename_fs_table(df, keep=()):
    """Rename FreeSurfer-table columns to canonical names; returns (df, report)."""
    ren, dropped = {}, []
    for c in df.columns:
        if c in keep:
            continue
        cn = parse_fs_name(c)
        (ren.__setitem__(c, cn) if cn else dropped.append(c))
    out = df[list(keep) + list(ren)].rename(columns=ren)
    return out, {"mapped": len(ren), "unmapped": dropped, "map": ren}


def rename_by_dictionary(df, dictionary, code_col, text_col, keep=()):
    """Rename coded columns (e.g. ST12CV) using a data dictionary table."""
    d = dict(zip(dictionary[code_col].astype(str), dictionary[text_col].astype(str)))
    ren, dropped = {}, []
    for c in df.columns:
        if c in keep:
            continue
        cn = parse_dictionary_text(d.get(c, ""))
        (ren.__setitem__(c, cn) if cn else dropped.append(c))
    out = df[list(keep) + list(ren)].rename(columns=ren)
    return out, {"mapped": len(ren), "unmapped": dropped, "map": ren,
                 "text": {c: d.get(c, "") for c in ren}}


def common_space(a, b, feats_a, feats_b, min_coverage=0.9):
    """Shared canonical features observed in at least `min_coverage` of rows of BOTH cohorts.
    Returns (feature list, coverage report DataFrame)."""
    shared = sorted(set(feats_a) & set(feats_b))
    rep = pd.DataFrame({"cov_a": a[shared].notna().mean(), "cov_b": b[shared].notna().mean()})
    rep["kept"] = (rep.cov_a >= min_coverage) & (rep.cov_b >= min_coverage)
    only_a = sorted(set(feats_a) - set(feats_b))
    only_b = sorted(set(feats_b) - set(feats_a))
    rep.attrs.update(only_a=only_a, only_b=only_b)
    return rep.index[rep.kept].tolist(), rep


def feature_group(cols, group):
    """Columns of a lobar group ('frontal', ..., 'subcortical', 'thickness', 'volume', 'all')."""
    if group == "all":
        return list(cols)
    if group == "subcortical":
        return [c for c in cols if c.startswith("vol_")]
    if group in ("thickness", "area", "gmv"):
        pre = {"thickness": "thk_", "area": "area_", "gmv": "gmv_"}[group]
        return [c for c in cols if c.startswith(pre)]
    regs = set(DK_GROUPS[group])
    return [c for c in cols if c.split("_")[-1] in regs and not c.startswith("vol_")]
