"""Figure 1 (revision v6e): full methodology in the staged style of the earlier method figure; no results.
Rows: (1) multi-cohort MRI data, (2) FreeSurfer processing and features, (3) frozen classifiers with architecture and
loss, (4) SAAC with inputs, losses and outputs. Brain images: open data only (MiND raw T1, CC0; Aarhus T1/FreeSurfer,
CC BY-NC-SA 4.0). The atlas map uses the real z-scored features of one MiND participant; small plots in row 4 are
schematic illustrations of the equations.
python scripts/37_fig1_method_full.py <figure_brains_dir> <out.pdf> <feature_dictionary.csv> <mind.csv>"""
import sys, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle, Polygon, Arc
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from braintab_xc import brainplot

B, OUT, FD, MD = sys.argv[1:5]
mind = np.load(B + "/raw_mind_o311.npz")
f4, f5 = np.load(B + "/fs_aarhus0004.npz"), np.load(B + "/fs_aarhus0005.npz")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 5.8, "mathtext.fontset": "dejavusans", "axes.linewidth": 0.5})
W, H = 7.16, 7.45
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
GREEN, LGREEN, DASH, TXT, GREY = "#2E7D32", "#B5DFB5", "#9AA5B1", "#1A202C", "#4A5568"
NAVY, RED, ORANGE = "#2B5C8A", "#B03A2E", "#D9822B"
LOBE = {"frontal": "#4C72B0", "temporal": "#DD8452", "parietal": "#55A868", "occipital": "#C44E52",
        "cingulate": "#8172B3", "insula": "#937860", "hippocampus": "#E8C15A", "amygdala": "#E0694B", "ventricles": "#2A6BBF"}
DKL = {1: "temporal", 2: "cingulate", 3: "frontal", 5: "occipital", 6: "temporal", 7: "temporal", 8: "parietal",
       9: "temporal", 10: "cingulate", 11: "occipital", 12: "frontal", 13: "occipital", 14: "frontal", 15: "temporal",
       16: "temporal", 17: "frontal", 18: "frontal", 19: "frontal", 20: "frontal", 21: "occipital", 22: "parietal",
       23: "cingulate", 24: "frontal", 25: "parietal", 26: "cingulate", 27: "frontal", 28: "frontal", 29: "parietal",
       30: "temporal", 31: "parietal", 32: "frontal", 33: "temporal", 34: "temporal", 35: "insula"}


def lobe_rgba(seg, alpha=0.75):
    out = np.zeros(seg.shape + (4,)); hexrgb = lambda h: tuple(int(h[i:i + 2], 16) / 255 for i in (1, 3, 5))
    for lab in np.unique(seg):
        key = None
        if lab in (17, 53): key = "hippocampus"
        elif lab in (18, 54): key = "amygdala"
        elif lab in (4, 5, 43, 44, 14, 15): key = "ventricles"
        elif 1000 < lab < 1036 or 2000 < lab < 2036: key = DKL.get(lab % 1000)
        if key: out[seg == lab] = (*hexrgb(LOBE[key]), alpha)
    return out


def sub(x, y, w, h):
    return fig.add_axes([x / W, y / H, w / W, h / H])


def img(x, y, w, h, im, overlay=None, frame="#DDDDDD"):
    a = sub(x, y, w, h); a.imshow(im, cmap="gray", interpolation="bilinear"); a.set_xticks([]); a.set_yticks([])
    if overlay is not None: a.imshow(overlay, interpolation="nearest")
    for s in a.spines.values(): s.set_color(frame); s.set_linewidth(0.6)
    return a


def stack(x, y, w, h, ims, dx=0.07, dy=0.06):
    for i, im in enumerate(ims):
        img(x + i * dx, y + (len(ims) - 1 - i) * dy, w, h, im, frame="#CCCCCC")


def frame_row(y, h):
    ax.add_patch(FancyBboxPatch((1.02, y), W - 1.06, h, boxstyle="round,pad=0,rounding_size=0.08", fc="white", ec=DASH, lw=0.9, ls=(0, (4, 2))))


def stage(y_top, y_bot, label):
    ax.add_patch(FancyBboxPatch((0.06, y_top - 0.36), 0.86, 0.34, boxstyle="round,pad=0,rounding_size=0.04", fc=GREEN, ec="#1B5E20", lw=0.6))
    ax.text(0.49, y_top - 0.19, label, ha="center", va="center", color="white", fontsize=6.4, weight="bold", linespacing=1.15)
    ax.add_patch(Polygon([[0.34, y_top - 0.44], [0.64, y_top - 0.44], [0.64, y_bot + 0.24], [0.76, y_bot + 0.24],
                          [0.49, y_bot + 0.02], [0.22, y_bot + 0.24], [0.34, y_bot + 0.24]], closed=True, fc=LGREEN, ec="none"))


def arrow(x0, y0, x1, y1, c=GREY, lw=0.9):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7, lw=lw, color=c))


def t(x, y, s, size=5.8, ha="center", va="top", c=TXT, **k):
    ax.text(x, y, s, fontsize=size, ha=ha, va=va, color=c, linespacing=1.3, **k)


def card(x, y, w, h, title, lines, c, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.05", fc=fc, ec=c, lw=0.9))
    for i in range(4):
        for j in range(4):
            ax.add_patch(Rectangle((x + 0.07 + j * 0.055, y + h - 0.12 - i * 0.055), 0.045, 0.045, fc=c, alpha=0.18 + 0.12 * ((i * 3 + j) % 4), ec="none"))
    t(x + w * 0.62, y + h - 0.06, title, 6.3, c=c, weight="bold")
    t(x + w * 0.62, y + h - 0.20, lines, 5.2, c="#2D3748")


# =========================== row 1: data =========================================================
R1, R1h = 5.70, 1.68
frame_row(R1, R1h); stage(R1 + R1h, R1, "Multi-cohort\nMRI data")
t(1.12, R1 + R1h - 0.05, "MR volumetric data", 6.6, ha="left", weight="bold")
img(1.14, R1 + 0.62, 0.92, 0.82, np.rot90(f4["x"], 0))
img(1.14, R1 + 0.20, 0.44, 0.40, np.rot90(f4["z"], 3)); img(1.62, R1 + 0.20, 0.44, 0.40, np.rot90(f4["y"], 3))
t(1.60, R1 + 0.17, "Aarhus 0004, conformed T1", 5.2, c=GREY)
t(2.62, R1 + R1h - 0.20, "MiND: sagittal", 6.2, c="#43A047", weight="bold")
stack(2.20, R1 + 0.42, 0.66, 0.66, [mind["a0_35"], mind["a0_40"], mind["a0_45"]])
t(2.62, R1 + 0.34, "OpenNeuro ds007857\n3T GE, raw T1\n187 (136 CN / 51 MCI)", 5.2, c=GREY)
t(3.60, R1 + R1h - 0.20, "Aarhus: coronal", 6.2, c="#8E5BB0", weight="bold")
stack(3.18, R1 + 0.42, 0.66, 0.66, [np.rot90(f5["z"], 3), np.rot90(f4["z"], 3), np.rot90(f5["z"], 3)])
t(3.60, R1 + 0.34, "Aarhus University Hospital\n3T, skull-stripped release\n65 (23 CN / 42 MCI), held out", 5.2, c=GREY)
t(4.60, R1 + R1h - 0.20, "Aarhus: axial", 6.2, c="#8E5BB0", weight="bold")
stack(4.18, R1 + 0.42, 0.66, 0.66, [np.rot90(f4["y"], 3), np.rot90(f5["y"], 3), np.rot90(f5["y"], 3)])
t(4.60, R1 + 0.34, "second participant\n(Aarhus 0005)\nFreeSurfer 7.4.1", 5.2, c=GREY)
t(6.30, R1 + R1h - 0.05, "Released FreeSurfer measures", 6.6, weight="bold")
card(5.50, R1 + 1.03, 1.56, 0.44, "ADNI", "multi-site, N. America\n956 (580 CN / 376 CI)", "#2B5C8A", "#EEF3F9")
card(5.50, R1 + 0.55, 1.56, 0.44, "OASIS-1", "Washington Univ., 1.5T\n183 (95 CN / 88 CI)", "#A63D40", "#FBEFEF")
card(5.50, R1 + 0.07, 1.56, 0.44, "NACC (held out)", "SCAN 3T, 37 centers\n5,017 (3,178 CN / 1,839 CI)", "#B7862C", "#FBF5EA")

# =========================== row 2: FreeSurfer and features ======================================
R2, R2h = 3.96, 1.64
frame_row(R2, R2h); stage(R2 + R2h, R2, "FreeSurfer 7\nprocessing")
x0 = 1.14
for i, (k, c) in enumerate(LOBE.items()):
    ax.add_patch(Rectangle((x0, R2 + R2h - 0.15), 0.07, 0.07, fc=c, ec="none"))
    ax.text(x0 + 0.09, R2 + R2h - 0.115, k, fontsize=5.2, va="center"); x0 += 0.13 + 0.042 * len(k)
yi = R2 + 0.36
img(1.14, yi, 0.80, 0.98, mind["a2_50"]); t(1.54, yi - 0.04, "input T1", 5.4)
arrow(1.97, yi + 0.49, 2.10, yi + 0.49)
img(2.13, yi, 0.80, 0.98, np.rot90(f5["y"], 3)); t(2.53, yi - 0.04, "skull-stripped,\nintensity-normalized", 5.4)
arrow(2.96, yi + 0.49, 3.09, yi + 0.49)
img(3.12, yi, 0.80, 0.98, np.rot90(f5["y"], 3), lobe_rgba(np.rot90(f5["sy"], 3)))
t(3.52, yi - 0.04, "cortical parcellation +\nsubcortical segmentation", 5.4)
arrow(3.95, yi + 0.49, 4.08, yi + 0.49)
zc = np.rot90(f5["z"], 3); zs = np.rot90(f5["sz"], 3); n = zc.shape[0]
hy, hx = np.where(np.isin(zs, [17, 53, 18, 54]))
cy, cx = (int(hy.mean()), int(hx.mean())) if len(hy) else (n // 2, n // 2)
crop = (slice(max(cy - int(n * 0.17), 0), cy + int(n * 0.17)), slice(max(cx - int(n * 0.28), 0), cx + int(n * 0.28)))
img(4.11, yi + 0.25, 0.82, 0.50, zc[crop], lobe_rgba(zs[crop])); t(4.52, yi + 0.20, "hippocampus /\namygdala / ventricles", 5.4)
arrow(4.96, yi + 0.49, 5.09, yi + 0.49)
# atlas map coloured by real z-scores of one MiND participant
fd = pd.read_csv(FD); fd = fd[fd["kept"]]
d = pd.read_csv(MD); feats = [f for f in fd["feature"] if f in d.columns]
z = ((d[feats] - d[feats].mean()) / d[feats].std()).loc[d["subject"] == "sub-mindo311"].iloc[0]
cm = plt.get_cmap("RdBu_r"); col = lambda v: cm(0.5 + np.clip(v, -2.5, 2.5) / 5)
dk = {}
for f in feats:
    at, reg = brainplot.feature_to_region(f)
    if at == "dk" and (f.startswith("thk") or reg not in dk): dk[reg] = col(z[f])
t(6.35, R2 + R2h - 0.05, "Common feature space", 6.6, weight="bold")
a1 = sub(5.12, R2 + 0.86, 1.10, 0.56); brainplot.draw(a1, dk, "dk", lw=0.2)
t(6.62, R2 + 1.36, "150 measures\n38 thickness\n38 area\n38 GM volume\n36 subcortical", 5.2, ha="center")
t(6.08, R2 + 0.78, r"$w_{ij}=(x_{ij}-\hat\beta_{0j}-\mathbf{z}_i^{\top}\hat{\boldsymbol{\beta}}_j)/\hat\sigma_j$", 6.0)
t(6.08, R2 + 0.52, r"W-scores vs source CN ($\mathbf{z}$: age, sex, eTIV)" + "\n" + r"model input $\mathbf{w}_i\in\mathbb{R}^{150}$", 5.3)

# =========================== row 3: frozen classifiers ===========================================
R3, R3h = 2.15, 1.71
frame_row(R3, R3h); stage(R3 + R3h, R3, "Frozen\nclassifiers")
t(1.12, R3 + R3h - 0.05, r"Input $\mathbf{w}_i\in\mathbb{R}^{150}$  $\rightarrow$  score $\lambda_i=\mathrm{logit}\,\hat p_i$,  threshold $\tau_s=\pi_s$", 6.2, ha="left", weight="bold")
mw, mx0 = 1.16, 1.12
ys = R3 + 0.08; mh = R3h - 0.34


def mcard(i, title, loss, sub_):
    x = mx0 + i * (mw + 0.04)
    ax.add_patch(FancyBboxPatch((x, ys), mw, mh, boxstyle="round,pad=0,rounding_size=0.04", fc="#F4F1FA", ec="#7E57C2", lw=0.7))
    t(x + mw / 2, ys + mh - 0.05, title, 6.1, weight="bold", c="#4A2C82")
    t(x + mw / 2, ys + 0.40, sub_, 5.0, c=GREY)
    t(x + mw / 2, ys + 0.17, loss, 5.3)
    return x


def node(x, y, r=0.028, fc="white", ec=GREY):
    ax.add_patch(Circle((x, y), r, fc=fc, ec=ec, lw=0.5))


# LR
x = mcard(0, "Logistic regression", r"loss: $-\Sigma\log p+\frac{1}{2}\Vert\theta\Vert^2$", "C = 1, standardized")
for k in range(5): node(x + 0.22, ys + 0.62 + k * 0.10); ax.plot([x + 0.25, x + 0.72], [ys + 0.62 + k * 0.10, ys + 0.82], color="#AAA", lw=0.4)
node(x + 0.76, ys + 0.82, 0.05, fc="#D1C4E9"); t(x + 0.76, ys + 0.85, "σ", 6.0, va="center"); arrow(x + 0.82, ys + 0.82, x + 0.98, ys + 0.82); t(x + 1.04, ys + 0.86, "p", 5.6, va="center")
# RF


def tree(x, y, s=1.0, c="#7E57C2"):
    pts = [(x, y + 0.20 * s), (x - 0.08 * s, y + 0.10 * s), (x + 0.08 * s, y + 0.10 * s), (x - 0.12 * s, y), (x - 0.04 * s, y), (x + 0.04 * s, y), (x + 0.12 * s, y)]
    for a_, b_ in ((0, 1), (0, 2), (1, 3), (1, 4), (2, 5), (2, 6)):
        ax.plot([pts[a_][0], pts[b_][0]], [pts[a_][1], pts[b_][1]], color=c, lw=0.5)
    for p in pts: ax.add_patch(Circle(p, 0.016, fc="white", ec=c, lw=0.4))


x = mcard(1, "Random forest", "split: Gini; p = mean vote", "500 trees, leaf ≥ 3")
for k in range(3): tree(x + 0.22 + k * 0.30, ys + 0.66)
t(x + 0.58, ys + 0.62, "· · ·  average", 5.2)
x = mcard(2, "XGBoost", "loss: logistic (cross-entropy)", "300 trees, depth 3, η = 0.05")
for k in range(3):
    tree(x + 0.20 + k * 0.32, ys + 0.66, 0.9)
    if k < 2: t(x + 0.36 + k * 0.32, ys + 0.80, "+", 7.0, va="center")
t(x + 0.58, ys + 0.62, r"$F_m=F_{m-1}+\eta f_m$ (boosting)", 5.0)
x = mcard(3, "TabM (neural)", "loss: cross-entropy (AdamW)", "MLP, 32 ensemble heads")
L = [5, 4, 4]
for li, nn in enumerate(L):
    for k in range(nn):
        node(x + 0.18 + li * 0.26, ys + 0.66 + k * 0.08 + (5 - nn) * 0.04, 0.022)
for k in range(4):
    node(x + 0.96, ys + 0.70 + k * 0.07, 0.020, fc="#D1C4E9")
for li in range(2):
    for a_ in range(L[li]):
        for b_ in range(L[li + 1]):
            ax.plot([x + 0.18 + li * 0.26, x + 0.44 + li * 0.26], [ys + 0.66 + a_ * 0.08 + (5 - L[li]) * 0.04, ys + 0.66 + b_ * 0.08 + (5 - L[li + 1]) * 0.04], color="#CCC", lw=0.25)
t(x + 0.96, ys + 1.03, "32 heads", 4.8, va="center")
x = mcard(4, "TabICL (neural)", "pretrained; no training", "source rows = context")
for k in range(4):
    ax.add_patch(Rectangle((x + 0.10, ys + 0.64 + k * 0.08), 0.26, 0.06, fc="#E3DCF2", ec="#7E57C2", lw=0.4))
ax.add_patch(Rectangle((x + 0.10, ys + 0.56), 0.26, 0.06, fc="#FFE0B2", ec=ORANGE, lw=0.4))
ax.add_patch(FancyBboxPatch((x + 0.48, ys + 0.62), 0.38, 0.32, boxstyle="round,pad=0,rounding_size=0.03", fc="#D1C4E9", ec="#7E57C2", lw=0.5))
t(x + 0.67, ys + 0.86, "trans-\nformer\nattention", 4.7)
arrow(x + 0.38, ys + 0.78, x + 0.47, ys + 0.78); arrow(x + 0.87, ys + 0.78, x + 1.00, ys + 0.78); t(x + 1.06, ys + 0.82, "p", 5.6, va="center")
t(x + 0.23, ys + 1.02, "context", 4.8); t(x + 0.23, ys + 0.555, "query", 4.6, c=ORANGE)

# =========================== row 4: SAAC =========================================================
R4, R4h = 0.06, 1.99
frame_row(R4, R4h); stage(R4 + R4h, R4, "SAAC in a\ntarget cohort")
t(1.12, R4 + R4h - 0.05, r"Frozen scores $\lambda_i$  $\rightarrow$  adapted probability and threshold", 6.2, ha="left", weight="bold")
bw, by, bh = 1.12, R4 + 0.10, R4h - 0.34


def sbox(i, title):
    x = 1.12 + i * (bw + 0.08)
    ax.add_patch(FancyBboxPatch((x, by), bw, bh, boxstyle="round,pad=0,rounding_size=0.04", fc="#EEF7F0", ec=GREEN, lw=0.7))
    t(x + bw / 2, by + bh - 0.05, title, 6.0, weight="bold", c="#1B5E20")
    if i < 4: arrow(x + bw + 0.005, by + bh / 2, x + bw + 0.075, by + bh / 2, c=GREEN)
    return x


x = sbox(0, "Inputs")
t(x + 0.07, by + bh - 0.24, r"$\lambda_i$: unlabeled target" + "\n" + r"$\lambda_i^{(s)}$: source out-of-" + "\nfold scores\n"
  r"$\mathcal{S}_k$: $k$ = 10 or 25" + "\nlabeled target cases\n" + r"($\geq$2 per class)" + "\n" + r"$\pi_s$: frozen threshold", 5.3, ha="left")
x = sbox(1, "Label-free shift")
p = sub(x + 0.08, by + 0.58, bw - 0.16, 0.70); xg = np.linspace(-6, 8, 200); g = lambda m, s: np.exp(-0.5 * ((xg - m) / s) ** 2)
p.fill_between(xg, g(-0.6, 1.6), color="#A9A9A9", alpha=0.7, lw=0); p.fill_between(xg, g(1.7, 1.7), color="#9ABCE8", alpha=0.85, lw=0)
p.annotate("", (1.7, 1.08), (-0.6, 1.08), arrowprops=dict(arrowstyle="-|>", lw=0.6)); p.text(0.55, 1.13, r"$\kappa_U$", ha="center", fontsize=5.8)
p.text(-5.8, 0.5, "source", fontsize=4.8, color=GREY); p.text(4.2, 0.5, "target", fontsize=4.8, color=NAVY)
p.set_ylim(0, 1.35); p.axis("off")
t(x + bw / 2, by + 0.48, r"$\kappa_U=\bar\lambda_t-\bar\lambda^{(s)}_s$", 6.0)
x = sbox(2, "Stage 1: loss")
t(x + 0.06, by + bh - 0.25, r"$\hat a=\mathrm{argmax}_a\,[\ell(a)-\frac{a^2}{2\sigma_a^2}]$" + "\n" + r"$\ell(a)=\Sigma_i\,y_i\log p_i+$" + "\n"
  r"$\quad(1-y_i)\log(1-p_i)$" + "\n" + r"$p_i=\sigma(a+\lambda_i)$, $\sigma_a=5$" + "\n" + r"$\widehat{\mathrm{SE}}^2=[\Sigma_i p_i(1-p_i)+\sigma_a^{-2}]^{-1}$", 5.0, ha="left")
p = sub(x + 0.10, by + 0.06, bw - 0.20, 0.36); r = np.random.default_rng(4)
p.scatter(r.normal(-1.3, 0.8, 6), np.full(6, 0.15), s=5, color="#3B78C4"); p.scatter(r.normal(1.2, 0.8, 6), np.full(6, 0.15), s=5, color=RED)
p.errorbar([0.6], [0.65], xerr=[[1.0]], fmt="o", ms=2.6, color=ORANGE, capsize=1.5, lw=0.8); p.set_xlim(-3.5, 3.5); p.set_ylim(0, 1); p.axis("off")
x = sbox(3, "Stage 2: shrinkage")
t(x + bw / 2, by + bh - 0.26, r"$w=\dfrac{\kappa_U^2}{\kappa_U^2+\widehat{\mathrm{SE}}^2}$", 6.4)
p = sub(x + 0.24, by + 0.20, bw - 0.32, 0.68); se2 = np.logspace(-2, 1.2, 100)
for kk, c in ((0.3, "#9ABCE8"), (1, "#3B78C4"), (3, "#173E73")):
    p.plot(se2, kk ** 2 / (kk ** 2 + se2), color=c, lw=0.9, label=rf"$|\kappa_U|$={kk}")
p.set_xscale("log"); p.set_ylim(0, 1.02); p.tick_params(labelsize=4.4, length=1.2, pad=0.5)
p.set_xlabel(r"$\widehat{\mathrm{SE}}^2$", fontsize=5, labelpad=0); p.set_ylabel("w", fontsize=5, labelpad=0)
p.legend(fontsize=4.0, frameon=False, loc="lower left", handlelength=1)
x = sbox(4, "Outputs")
p = sub(x + 0.16, by + 0.84, bw - 0.24, 0.46); s = np.linspace(-6, 6, 100); sg = lambda q: 1 / (1 + np.exp(-q))
p.plot(s, sg(s), color="#A9A9A9", ls="--", lw=0.8); p.plot(s, sg(s - 1.4), color=GREEN, lw=1.0)
p.axhline(0.39, color="#A9A9A9", lw=0.5, ls=":"); p.axhline(0.55, color=GREEN, lw=0.5, ls=":"); p.set_xticks([]); p.set_yticks([])
p.text(6.3, 0.55, r"$\tau'$", fontsize=5, va="center", color=GREEN); p.text(6.3, 0.36, r"$\tau_s$", fontsize=5, va="center", color=GREY)
t(x + 0.06, by + 0.78, r"$\lambda_i'=\lambda_i+w\hat a$" + "\n" + r"$\tau'=\sigma((1-w)\mathrm{logit}\,\pi_s$" + "\n" + r"$\quad+w\,\mathrm{logit}\,\hat\pi_t)$" + "\n"
  r"$\hat y_i=\mathbf{1}[\sigma(\lambda_i')\geq\tau']$" + "\nCN vs CI", 5.1, ha="left")

fig.savefig(OUT, bbox_inches="tight", pad_inches=0.01)
fig.savefig(OUT.replace(".pdf", ".png"), dpi=220, bbox_inches="tight", pad_inches=0.01)
print("written", OUT)
