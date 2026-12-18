"""Figure 1 (revision v6d): complete methodology in the numbered-card style of the earlier Fig. 1; no results.
Brain images: open data only (MiND raw T1, CC0; Aarhus T1/FreeSurfer, CC BY-NC-SA 4.0). Atlas maps coloured by the
real z-scored features of one MiND participant. Panels 5-8 are schematic illustrations of the equations.
python scripts/36_fig1_cards.py <figure_brains_dir> <out.pdf> <feature_dictionary.csv> <mind.csv>"""
import sys, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from braintab_xc import brainplot

B, OUT, FD, MD = sys.argv[1:5]
mind = np.load(B + "/raw_mind_o311.npz"); aar = np.load(B + "/raw_aarhus_0004.npz"); fs = np.load(B + "/fs_aarhus0004.npz")
plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 6.2,
                     "mathtext.fontset": "dejavuserif", "axes.linewidth": 0.6, "xtick.labelsize": 5.2, "ytick.labelsize": 5.2})
W, H = 7.16, 4.62
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
NAVY, CARD, EDGE, GREY, ORANGE = "#1F3B5C", "#EEF3F9", "#B8C6D8", "#4A5568", "#D9822B"
BL1, BL2, BL3 = "#9ABCE8", "#3B78C4", "#173E73"


def card(x, y, w, h, num, title, foot):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.07", fc=CARD, ec=EDGE, lw=0.8))
    ax.text(x + 0.08, y + h - 0.13, f"{num}  {title}", fontsize=7.2, weight="bold", color=NAVY, va="center")
    ax.text(x + 0.08, y + 0.07, foot, fontsize=5.4, style="italic", color="#2D3748", va="bottom", linespacing=1.25)


def sub(x, y, w, h):
    return fig.add_axes([x / W, y / H, w / W, h / H])


def arrow(x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=8, lw=0.9, color=NAVY))


def img(x, y, w, h, im, overlay=None):
    a = sub(x, y, w, h); a.imshow(im, cmap="gray"); a.set_xticks([]); a.set_yticks([])
    if overlay is not None: a.imshow(overlay, interpolation="nearest")
    for s in a.spines.values(): s.set_color("#888"); s.set_linewidth(0.5)


def seg_rgba(seg, alpha=0.6):
    rng = np.random.default_rng(11); out = np.zeros(seg.shape + (4,))
    for lab in np.unique(seg):
        if lab in (0, 2, 41, 7, 46): continue
        if lab in (17, 53): c = (0.98, 0.80, 0.10)
        elif lab in (18, 54): c = (0.95, 0.40, 0.25)
        elif lab in (4, 5, 43, 44, 14, 15): c = (0.15, 0.45, 0.85)
        elif lab >= 1000: c = tuple(0.30 + 0.65 * rng.random(3))
        else: c = tuple(0.45 + 0.4 * rng.random(3))
        out[seg == lab] = (*c, alpha)
    return out


def tx(x, y, s, size=5.9, ha="left", **k):
    ax.text(x, y, s, fontsize=size, ha=ha, va="top", color="#1A202C", linespacing=1.32, **k)


cw, ch, gap = 1.66, 2.18, 0.14
xs = [0.06 + i * (cw + gap) for i in range(4)]
yt, yb = 2.38, 0.08

# ---------------- row 1: development -------------------------------------------------------------
card(xs[0], yt, cw, ch, "1", "MRI input", "T1-weighted scans from five cohorts;\nMiND and Aarhus shown (open data)")
img(xs[0] + 0.10, yt + 1.12, 0.70, 0.78, mind["a0_40"]); img(xs[0] + 0.86, yt + 1.12, 0.70, 0.78, mind["a2_50"])
img(xs[0] + 0.10, yt + 0.32, 0.70, 0.76, aar["a0_50"]); img(xs[0] + 0.86, yt + 0.32, 0.70, 0.76, np.rot90(fs["y"], 3))

card(xs[1], yt, cw, ch, "2", "FreeSurfer 7", "skull stripping, normalization,\nDesikan–Killiany and aseg labels")
img(xs[1] + 0.12, yt + 0.40, 1.42, 1.52, fs["x"], seg_rgba(fs["sx"]))

fd = pd.read_csv(FD); fd = fd[fd["kept"]]
d = pd.read_csv(MD); feats = [f for f in fd["feature"] if f in d.columns]
z = ((d[feats] - d[feats].mean()) / d[feats].std()).loc[d["subject"] == "sub-mindo311"].iloc[0]
cmap = plt.get_cmap("RdBu_r"); col = lambda v: cmap(0.5 + np.clip(v, -2.5, 2.5) / 5)
dk, aseg = {}, {}
for f in feats:
    at, reg = brainplot.feature_to_region(f)
    if at == "dk" and (f.startswith("thk") or reg not in dk): dk[reg] = col(z[f])
    if at == "aseg": aseg[reg] = col(z[f])
card(xs[2], yt, cw, ch, "3", "Features and W-scores", "W-scores fitted on source CN only\n(age, sex, eTIV); input to all models")
a1 = sub(xs[2] + 0.08, yt + 1.38, 1.10, 0.56); brainplot.draw(a1, dk, "dk", lw=0.22)
a2 = sub(xs[2] + 1.12, yt + 1.40, 0.48, 0.50); brainplot.draw(a2, aseg, "aseg", lw=0.22)
tx(xs[2] + 0.10, yt + 1.32, "150 measures: 38 thickness, 38 area,\n38 gray-matter vol., 36 subcortical vol.", 5.5)
tx(xs[2] + 0.10, yt + 0.95, r"$w_{ij}=\dfrac{x_{ij}-\hat\beta_{0j}-\mathbf{z}_i^{\top}\hat{\boldsymbol{\beta}}_j}{\hat\sigma_j}$", 6.6)
tx(xs[2] + 0.10, yt + 0.52, r"input $\mathbf{w}_i\in\mathbb{R}^{150}$; label $y_i\in\{$CN, CI$\}$", 5.7)

card(xs[3], yt, cw, ch, "4", "Frozen classifiers", "trained once on the source, then frozen;\nprotocol and code hashed (SHA-256)")
mods = [("LR", "σ(θᵀw+b); log-loss + L2"), ("RF", "500 trees, Gini"), ("XGBoost", "300 trees, depth 3, log-loss"),
        ("TabM", "MLP ensemble, cross-entr."), ("TabICL", "pretrained transformer")]
for i, (m, s) in enumerate(mods):
    yy = yt + 1.74 - i * 0.235
    ax.add_patch(FancyBboxPatch((xs[3] + 0.08, yy), 0.46, 0.18, boxstyle="round,pad=0,rounding_size=0.03", fc="white", ec=NAVY, lw=0.6))
    ax.text(xs[3] + 0.31, yy + 0.09, m, ha="center", va="center", fontsize=5.8)
    ax.text(xs[3] + 0.58, yy + 0.09, s, ha="left", va="center", fontsize=4.9)
tx(xs[3] + 0.10, yt + 0.52, r"output $\lambda_i=\mathrm{logit}\,\hat p_i$, threshold $\tau_s=\pi_s$", 5.7)
for i in range(3):
    arrow(xs[i] + cw + 0.01, yt + ch / 2, xs[i + 1] - 0.01, yt + ch / 2)

# connector from row 1 to row 2
ax.plot([xs[3] + cw / 2, xs[3] + cw / 2], [yt - 0.005, yt - 0.05], color=NAVY, lw=0.9)
ax.plot([xs[3] + cw / 2, xs[0] + cw / 2], [yt - 0.05, yt - 0.05], color=NAVY, lw=0.9)
arrow(xs[0] + cw / 2, yt - 0.05, xs[0] + cw / 2, yb + ch - 0.14 + 0.005)
ax.text(3.58, yt - 0.065, "new target cohort: same preprocessing, frozen model applied unchanged",
        ha="center", va="top", fontsize=5.5, style="italic", color=NAVY)

# ---------------- row 2: SAAC --------------------------------------------------------------------
xg = np.linspace(-6, 8, 300)
g = lambda m, s: np.exp(-0.5 * ((xg - m) / s) ** 2)
card(xs[0], yb, cw, ch - 0.14, "5", "Label-free shift", "mean shift of unlabeled target scores;\nevidence of a possible need to adapt")
p = sub(xs[0] + 0.14, yb + 0.80, 1.40, 0.92)
p.fill_between(xg, g(-0.6, 1.6), color="#A9A9A9", alpha=0.75, lw=0, label="source (OOF)")
p.fill_between(xg, g(1.6, 1.7), color=BL1, alpha=0.85, lw=0, label="target, unlabelled")
p.annotate("", (1.6, 1.05), (-0.6, 1.05), arrowprops=dict(arrowstyle="-|>", lw=0.7, color="k"))
p.text(0.5, 1.10, r"$\kappa_U$", ha="center", fontsize=6.2)
p.set_ylim(0, 1.75); p.set_yticks([]); p.set_xticks([]); p.set_xlabel(r"frozen score $\lambda$", fontsize=5.4, labelpad=1)
p.legend(fontsize=4.8, frameon=False, loc="upper left", handlelength=1.0, ncol=2, columnspacing=0.6)
for s in ("top", "right", "left"): p.spines[s].set_visible(False)
tx(xs[0] + 0.10, yb + 0.56, r"$\kappa_U=\bar\lambda_t-\bar\lambda^{(s)}_s$", 6.2)

card(xs[1], yb, cw, ch - 0.14, "6", "Few-shot intercept", r"Stage 1: $k$ = 10 or 25 labeled cases," + "\n" + r"$\geq$2 per class; SE by Laplace")
tx(xs[1] + 0.10, yb + 1.70, r"$\hat a=\arg\max_a\,\ell(a)-\dfrac{a^2}{2\sigma_a^2}$,  $\sigma_a=5$", 6.0)
tx(xs[1] + 0.10, yb + 1.30, r"$\ell(a)=\Sigma_i\,[y_i\log p_i+(1-y_i)\log(1-p_i)]$", 5.4)
tx(xs[1] + 0.10, yb + 1.12, r"$p_i=\sigma(a+\lambda_i)$;  $\widehat{\mathrm{SE}}^2=[\Sigma_i p_i(1-p_i)+\sigma_a^{-2}]^{-1}$", 5.2)
p = sub(xs[1] + 0.20, yb + 0.44, 1.30, 0.56)
r = np.random.default_rng(4)
p.scatter(r.normal(-1.3, 0.8, 7), np.full(7, 0.2), s=7, color="#3B78C4"); p.scatter(r.normal(1.2, 0.8, 7), np.full(7, 0.2), s=7, color="#C0392B")
p.errorbar([0.6], [0.72], xerr=[[1.0]], fmt="o", ms=3, color=ORANGE, capsize=2, lw=0.9)
p.text(0.6, 0.86, r"$\hat a\pm1.96\,\widehat{\mathrm{SE}}$", ha="center", fontsize=5.4, color=ORANGE)
p.text(-3.3, 0.33, "CN", fontsize=5, color="#3B78C4"); p.text(2.6, 0.33, "CI", fontsize=5, color="#C0392B")
p.set_xlim(-3.6, 3.6); p.set_ylim(0, 1.05); p.axis("off")

card(xs[2], yb, cw, ch - 0.14, "7", "Adaptive shrinkage", "Stage 2: probability and threshold\nshifts both scaled by $w$")
p = sub(xs[2] + 0.34, yb + 0.86, 1.20, 0.80)
se2 = np.logspace(-2, 1.2, 200)
for kk, c in ((0.3, BL1), (1, BL2), (3, BL3)):
    p.plot(se2, kk ** 2 / (kk ** 2 + se2), color=c, lw=1.1, label=rf"$|\kappa_U|$={kk}")
p.set_xscale("log"); p.set_ylim(0, 1.03); p.set_ylabel("weight $w$", fontsize=5.4, labelpad=1)
p.set_xlabel(r"$\widehat{\mathrm{SE}}^2$", fontsize=5.4, labelpad=0); p.legend(fontsize=4.6, frameon=False, loc="lower left")
p.tick_params(length=1.5, pad=1)
tx(xs[2] + 0.10, yb + 0.56, r"$w=\kappa_U^2/(\kappa_U^2+\widehat{\mathrm{SE}}^2)$", 6.2)

card(xs[3], yb, cw, ch - 0.14, "8", "Adapted decision", "closed form: no retraining, model\nweights unchanged; CN vs CI output")
p = sub(xs[3] + 0.30, yb + 0.96, 1.22, 0.62)
s = np.linspace(-6, 6, 200); sig = lambda t: 1 / (1 + np.exp(-t))
p.plot(s, sig(s), color="#A9A9A9", lw=1, ls="--", label="frozen"); p.plot(s, sig(s - 1.4), color=BL2, lw=1.2, label="SAAC")
p.axhline(0.39, color="#A9A9A9", lw=0.6, ls=":"); p.axhline(0.55, color=BL2, lw=0.6, ls=":")
p.set_xticks([]); p.set_yticks([0, 1]); p.set_ylabel("P(CI)", fontsize=5.2, labelpad=0); p.tick_params(length=1.5, pad=1)
p.legend(fontsize=4.6, frameon=False, loc="upper left", handlelength=1.2)
for sp in ("top", "right"): p.spines[sp].set_visible(False)
tx(xs[3] + 0.10, yb + 0.88, r"$\lambda_i'=\lambda_i+w\hat a$", 6.0)
tx(xs[3] + 0.10, yb + 0.70, r"$\tau'=\sigma((1-w)\,\mathrm{logit}\,\pi_s+w\,\mathrm{logit}\,\hat\pi_t)$", 5.4)
tx(xs[3] + 0.10, yb + 0.52, r"$\hat y_i=\mathbf{1}[\sigma(\lambda_i')\geq\tau']$", 5.8)
for i in range(3):
    arrow(xs[i] + cw + 0.01, yb + (ch - 0.14) / 2, xs[i + 1] - 0.01, yb + (ch - 0.14) / 2)

fig.savefig(OUT, bbox_inches="tight", pad_inches=0.01)
fig.savefig(OUT.replace(".pdf", ".png"), dpi=220, bbox_inches="tight", pad_inches=0.01)
print("written", OUT)
