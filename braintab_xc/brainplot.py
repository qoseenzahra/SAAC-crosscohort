"""2-D brain atlas drawing for figures (Desikan-Killiany cortex and FreeSurfer aseg).

The region outlines in brain_atlas_ggseg.json are the SVG paths of the ggseg project
(MIT licence, LCBC University of Oslo; the licence text is stored in the same file). Only
matplotlib and numpy are needed, so it runs on any computer without extra installs.
"""
import json, os, re
import numpy as np
from matplotlib.path import Path
import matplotlib.patches as patches

_A = json.load(open(os.path.join(os.path.dirname(__file__), "brain_atlas_ggseg.json")))
_CMD = {"M": Path.MOVETO, "L": Path.LINETO, "Q": Path.CURVE3, "C": Path.CURVE4, "Z": Path.CLOSEPOLY}
OUTLINE = {"dk": ["lateral_left", "medial_left", "lateral_right", "medial_right"], "aseg": ["Coronal", "Sagittal"]}
ASEG_NAME = {"hippocampus": "Hippocampus", "amygdala": "Amygdala", "thalamus": "Thalamus", "caudate": "Caudate",
             "putamen": "Putamen", "pallidum": "Pallidum", "latvent": "Lateral-Ventricle", "ventraldc": "VentralDC"}


def _parse(txt):
    codes, verts = [], []
    parts = re.split("([A-Za-z])", txt)[1:]
    for cmd, vals in zip(parts[::2], parts[1::2]):
        if cmd.upper() in "MLQC":
            pts = np.reshape([list(map(float, e.split(","))) for e in vals.split(" ") if e], (-1, 2))
        else:
            pts = np.zeros((1, 2))
        codes += [_CMD[cmd.upper()]] * len(pts); verts.append(pts)
    return np.array(codes), np.concatenate(verts)


def _patch(ax, names, atlas, **kw):
    txt = " ".join(_A[atlas][n] for n in names if n in _A[atlas])
    if txt:
        c, v = _parse(txt); ax.add_patch(patches.PathPatch(Path(v, c), **kw))


def draw(ax, colors, atlas="dk", edge="white", missing="#d9d9d9", lw=0.6):
    """colors: {region_file_name: matplotlib colour}, e.g. 'entorhinal_left' or 'Left-Hippocampus'."""
    files = [f for f in _A[atlas] if f not in OUTLINE[atlas]]
    c, v = _parse(" ".join(_A[atlas][n] for n in OUTLINE[atlas]))
    _patch(ax, OUTLINE[atlas], atlas, facecolor="#f2f2f2", edgecolor="#9a9a9a", lw=lw)
    for f in files:
        _patch(ax, [f], atlas, facecolor=colors.get(f, missing), edgecolor=edge, lw=lw)
    (xmin, ymin), (xmax, ymax) = v.min(0) - 2, v.max(0) + 2
    ax.set_xlim(xmin, xmax); ax.set_ylim(ymax, ymin); ax.set_aspect("equal"); ax.axis("off")


def feature_to_region(feature):
    """thk_lh_entorhinal -> ('dk', 'entorhinal_left'); vol_rh_hippocampus -> ('aseg', 'Right-Hippocampus')."""
    pre, hemi, reg = (feature.split("_", 2) + ["", ""])[:3]
    side = {"lh": "left", "rh": "right"}.get(hemi)
    if pre in ("thk", "area", "gmv") and side:
        return "dk", f"{reg}_{side}"
    if pre == "vol" and side and reg in ASEG_NAME:
        return "aseg", f"{side.capitalize()}-{ASEG_NAME[reg]}"
    return None, None
