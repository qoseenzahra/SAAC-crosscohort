"""Figure 1 (revision v7): methodology overview in the PaperDraw reference style (Roboto Serif, layered muted palette,
dashed panels, italic underlined panel titles). No results are shown.
Brain images: open data only (MiND raw T1, CC0; Aarhus T1/FreeSurfer, CC BY-NC-SA 4.0); the atlas map uses the real
z-scored features of one MiND participant. The risk curve in 'Why shrink' is the analytic Bayes risk of Proposition 1.
python scripts/38_fig1_paperdraw.py <figure_brains_dir> <out.pdf> <feature_dictionary.csv> <mind.csv> <fonts_dir>"""
import sys, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from braintab_xc import brainplot

B, OUT, FD, MD, FONTS = sys.argv[1:6]
for f in ("Regular", "Italic", "Bold", "BoldItalic", "SemiBold"):
    font_manager.fontManager.addfont(os.path.join(FONTS, f"RobotoSerif-{f}.ttf"))
FAM = font_manager.FontProperties(fname=os.path.join(FONTS, "RobotoSerif-Regular.ttf")).get_name()
plt.rcParams.update({"font.family": FAM, "font.size": 6.4, "mathtext.fontset": "custom", "mathtext.rm": FAM,
                     "mathtext.it": f"{FAM}:italic", "mathtext.bf": f"{FAM}:bold", "pdf.fonttype": 42, "axes.linewidth": 0.5})

INK, MUTE = "#2B2B2B", "#6B6B6B"
BUR, BUR2, BUR3 = "#8E2C3A", "#E7B9BC", "#F8E9E9"      # burgundy
TEA, TEA2, TEA3 = "#2E6B6F", "#A9CBCB", "#E6F0F0"      # teal
GOL, GOL2, GOL3 = "#94701A", "#E3CB8A", "#F8F0DA"      # ochre
PUR, PUR2, PUR3 = "#57487F", "#BDB3D6", "#EEEBF5"      # violet
GRN, GRN2, GRN3 = "#3D6E4E", "#AFCDB8", "#E7F1EA"      # green
DASH = "#A8A29E"

mind = np.load(B + "/raw_mind_o311.npz"); f4 = np.load(B + "/fs_aarhus0004.npz"); f5 = np.load(B + "/fs_aarhus0005.npz")
W, H = 7.16, 4.70
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")


def sub(x, y, w, h):
    return fig.add_axes([x / W, y / H, w / W, h / H])


def panel(x, y, w, h, title, c):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.06", fc="none", ec=DASH, lw=0.8, ls=(0, (3.5, 2))))
    tt = ax.text(x + w / 2, y + h - 0.05, title, ha="center", va="top", fontsize=8.0, weight="bold", style="italic", color=c)
    fig.canvas.draw(); bb = tt.get_window_extent().transformed(ax.transData.inverted())
    ax.plot([bb.x0, bb.x1], [bb.y0 + 0.005, bb.y0 + 0.005], color=c, lw=0.8)


def rbox(x, y, w, h, fc, ec, r=0.05, lw=0.8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw))


def T(x, y, s, size=6.4, c=INK, ha="center", va="center", **k):
    return ax.text(x, y, s, fontsize=size, color=c, ha=ha, va=va, linespacing=1.18, **k)


def arr(x0, y0, x1, y1, c="#4A4A4A", lw=0.8, cs="arc3"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=6.5, lw=lw, color=c, connectionstyle=cs, shrinkA=0, shrinkB=0))


def brain(x, y, w, h, im, seg=None):
    a = sub(x, y, w, h); a.imshow(im, cmap="gray"); a.set_xticks([]); a.set_yticks([])
    if seg is not None:
        rng = np.random.default_rng(7); o = np.zeros(seg.shape + (4,))
        pal = [BUR2, TEA2, GOL2, PUR2, GRN2, "#D9A5A0", "#9DBFC9", "#D8C27A"]
        for lab in np.unique(seg):
            if lab in (0, 2, 41, 7, 46): continue
            if lab in (17, 53): c = GOL
            elif lab in (18, 54): c = BUR
            elif lab in (4, 5, 43, 44, 14, 15): c = TEA
            else: c = pal[int(lab) % len(pal)]
            o[seg == lab] = (*matplotlib.colors.to_rgb(c), 0.78)
        a.imshow(o, interpolation="nearest")
    for s in a.spines.values(): s.set_color("#BBBBBB"); s.set_linewidth(0.5)


# ================================ left: data and features =========================================
panel(0.03, 0.03, 2.28, 4.64, "From MRI to Features", BUR)
brain(0.13, 3.62, 0.62, 0.66, mind["a2_50"]); brain(0.88, 3.62, 0.62, 0.66, f4["x"], f4["sx"]); brain(1.63, 3.62, 0.62, 0.66, np.rot90(f5["z"], 3), np.rot90(f5["sz"], 3))
arr(0.76, 3.95, 0.87, 3.95); arr(1.51, 3.95, 1.62, 3.95)
for xx, s in ((0.44, "T1 MRI"), (1.19, "FreeSurfer 7"), (1.94, "segmentation")):
    T(xx, 3.54, s, 6.0, MUTE, style="italic")
# atlas map
fd = pd.read_csv(FD); fd = fd[fd["kept"]]; d = pd.read_csv(MD); feats = [f for f in fd["feature"] if f in d.columns]
z = ((d[feats] - d[feats].mean()) / d[feats].std()).loc[d["subject"] == "sub-mindo311"].iloc[0]
cm = matplotlib.colors.LinearSegmentedColormap.from_list("bt", [TEA, "#F4F1EC", BUR])
dk = {}
for f in feats:
    at, reg = brainplot.feature_to_region(f)
    if at == "dk" and (f.startswith("thk") or reg not in dk): dk[reg] = cm(0.5 + np.clip(z[f], -2.5, 2.5) / 5)
a1 = sub(0.10, 2.66, 1.22, 0.70); brainplot.draw(a1, dk, "dk", edge="white", lw=0.25)
rows = [("thickness", "38"), ("surface area", "38"), ("GM volume", "38"), ("subcortical", "36")]
T(1.80, 3.30, r"$\mathbf{x}_i\in\mathbb{R}^{150}$", 7.0)
for i, (k, n) in enumerate(rows):
    T(1.42, 3.10 - i * 0.135, k, 6.0, INK, ha="left"); T(2.24, 3.10 - i * 0.135, n, 6.0, BUR, ha="right", weight="bold")
rbox(0.13, 2.00, 2.08, 0.56, BUR3, BUR2, 0.12)
T(1.17, 2.37, r"$w_{ij}=\dfrac{x_{ij}-\hat\beta_{0j}-\mathbf{z}_i^{\top}\hat{\boldsymbol{\beta}}_j}{\hat\sigma_j}$", 7.6)
T(1.17, 2.08, "W-score fitted on source CN (age, sex, eTIV)", 5.6, MUTE, style="italic")
# cohort table
T(1.17, 1.84, "Cohorts", 7.0, BUR, weight="bold")
cols = [0.18, 0.86, 2.20]
for j, h_ in enumerate(("cohort", "role", "CN / CI")):
    T(cols[j], 1.66, h_, 6.0, MUTE, ha="left" if j < 2 else "right", style="italic")
ax.plot([0.15, 2.22], [1.585, 1.585], color=DASH, lw=0.5)
coh = [("ADNI", "development", "580 / 376", "956"), ("OASIS-1", "development", "95 / 88", "183"), ("MiND", "development", "136 / 51", "187"),
       ("Aarhus", "held out", "23 / 42", "65"), ("NACC", "held out", "3,178 / 1,839", "5,017")]
for i, r in enumerate(coh):
    yy = 1.46 - i * 0.255
    if r[1] == "held out": rbox(0.14, yy - 0.10, 2.10, 0.20, TEA3, "none", 0.04)
    for j, v in enumerate(r[:3]):
        T(cols[j], yy, v, 6.3, TEA if (j == 1 and r[1] == "held out") else INK, ha="left" if j < 2 else "right",
          weight="bold" if j == 0 else "normal")
T(1.17, 0.13, "NACC: 37 centers, analyzed per center and vendor", 5.6, MUTE, style="italic")

# ================================ centre: SAAC ======================================================
X0, X1 = 2.37, 4.85; cx = (X0 + X1) / 2
panel(X0, 0.03, X1 - X0, 4.64, "Shift-Aware Adaptive Calibration", GRN)
rbox(cx - 0.95, 3.83, 1.90, 0.50, PUR3, PUR, 0.10)
T(cx, 4.17, "Frozen Classifier", 7.4, PUR, weight="bold")
T(cx, 3.95, r"$\mathbf{w}_i\ \rightarrow\ \lambda_i=\mathrm{logit}\,\hat p_i$,   threshold $\tau_s=\pi_s$", 6.6)
arr(cx - 0.55, 3.82, cx - 0.62, 3.47, PUR); arr(cx + 0.55, 3.82, cx + 0.62, 3.47, PUR)
# left branch: unlabeled
lx, rx, bw = X0 + 0.10, cx + 0.04, 1.10
rbox(lx, 2.80, bw, 0.66, TEA3, TEA, 0.08)
T(lx + bw / 2, 3.33, "Unlabeled Target", 6.9, TEA, weight="bold")
sp = sub(lx + 0.10, 2.86, bw - 0.20, 0.34); xs = np.linspace(-6, 8, 200); g = lambda m, s_: np.exp(-0.5 * ((xs - m) / s_) ** 2)
sp.fill_between(xs, g(-0.7, 1.5), color="#CFCAC4", lw=0); sp.fill_between(xs, g(1.6, 1.6), color=TEA2, alpha=0.9, lw=0)
sp.annotate("", (1.6, 1.12), (-0.7, 1.12), arrowprops=dict(arrowstyle="-|>", lw=0.6, color=TEA)); sp.set_ylim(0, 1.35); sp.axis("off")
# right branch: labeled
rbox(rx, 2.80, bw + 0.10, 0.66, GOL3, GOL, 0.08)
T(rx + (bw + 0.10) / 2, 3.33, r"$k$ Labeled Cases", 6.9, GOL, weight="bold")
for i in range(6):
    ax.add_patch(Circle((rx + 0.20 + i * 0.16, 3.10), 0.035, fc=(TEA if i < 3 else BUR), ec="none", alpha=0.85))
T(rx + (bw + 0.10) / 2, 2.92, r"$k=10$ or $25$, $\geq 2$ per class", 5.8, MUTE, style="italic")
arr(lx + bw / 2, 2.79, lx + bw / 2, 2.56, TEA); arr(rx + (bw + 0.1) / 2, 2.79, rx + (bw + 0.1) / 2, 2.56, GOL)
rbox(lx, 1.94, bw, 0.61, "white", TEA, 0.08)
T(lx + bw / 2, 2.43, "Label-Free Shift", 6.7, TEA, weight="bold")
T(lx + bw / 2, 2.16, r"$\kappa_U=\bar\lambda_t-\bar\lambda^{(s)}_s$", 7.4)
rbox(rx, 1.94, bw + 0.10, 0.61, "white", GOL, 0.08)
T(rx + (bw + 0.1) / 2, 2.43, "Stage 1: Intercept", 6.7, GOL, weight="bold")
T(rx + (bw + 0.1) / 2, 2.21, r"$\hat a=\arg\max_a\ \ell(a)-a^2/2\sigma_a^2$", 6.4)
T(rx + (bw + 0.1) / 2, 2.03, r"$\mathrm{SE}^2$ by Laplace, $\sigma_a=5$", 6.0, MUTE)
arr(lx + bw / 2, 1.93, cx - 0.30, 1.66, TEA); arr(rx + (bw + 0.1) / 2, 1.93, cx + 0.30, 1.66, GOL)
rbox(cx - 1.05, 1.08, 2.10, 0.57, BUR3, BUR, 0.12)
T(cx, 1.53, "Stage 2: Adaptive Shrinkage", 7.0, BUR, weight="bold")
T(cx, 1.25, r"$w=\dfrac{\kappa_U^2}{\kappa_U^2+\mathrm{SE}^2}\in[0,1]$", 7.6)
arr(cx - 0.45, 1.07, cx - 0.58, 0.86); arr(cx + 0.45, 1.07, cx + 0.58, 0.86)
rbox(X0 + 0.10, 0.36, 1.10, 0.49, GRN3, GRN, 0.08)
T(X0 + 0.65, 0.72, "Probability", 6.6, GRN, weight="bold"); T(X0 + 0.65, 0.50, r"$\lambda_i'=\lambda_i+w\,\hat a$", 7.0)
rbox(cx + 0.04, 0.36, 1.20, 0.49, GRN3, GRN, 0.08)
T(cx + 0.64, 0.74, "Threshold", 6.6, GRN, weight="bold")
T(cx + 0.64, 0.555, r"$\mathrm{logit}\,\tau'=(1-w)\,\mathrm{logit}\,\pi_s$", 6.2); T(cx + 0.64, 0.43, r"$+\,w\,\mathrm{logit}\,\hat\pi_t$", 6.2)
T(cx, 0.19, r"$\hat y_i=\mathbf{1}[\sigma(\lambda_i')\geq\tau']$   closed form, model weights unchanged", 6.2, INK)

# ================================ right column ======================================================
R0 = 4.91; RW = W - R0 - 0.03
panel(R0, 2.42, RW, 2.25, "Frozen Classifiers", PUR)
hdr = [("model", R0 + 0.10), ("architecture", R0 + 0.66), ("loss", R0 + 1.50)]
for s, xx in hdr: T(xx, 4.27, s, 6.0, MUTE, ha="left", style="italic")
ax.plot([R0 + 0.08, R0 + RW - 0.08], [4.19, 4.19], color=DASH, lw=0.5)
mods = [("LR", "linear, sigmoid", "log-loss + L2"), ("RF", "500 trees", "Gini impurity"), ("XGBoost", "300 trees, depth 3", "logistic"),
        ("TabM", "MLP, 32 heads", "cross-entropy"), ("TabICL", "transformer", "pretrained")]
yy = 4.06
for i, (m, a_, l_) in enumerate(mods):
    if m: rbox(R0 + 0.08, yy - 0.085, 0.52, 0.17, PUR3, PUR2, 0.03)
    T(R0 + 0.34, yy, m, 6.2, PUR, weight="bold"); T(R0 + 0.66, yy, a_, 6.0, INK, ha="left"); T(R0 + 1.50, yy, l_, 6.0, INK, ha="left")
    yy -= 0.24 if m else 0.0
    if not m: break
rbox(R0 + 0.10, 2.55, RW - 0.20, 0.42, "#F7F5F2", DASH, 0.06, 0.5)
T(R0 + RW / 2, 2.85, r"input $\mathbf{w}_i\in\mathbb{R}^{150}$   output $\lambda_i=\mathrm{logit}\,\hat p_i$", 6.2)
T(R0 + RW / 2, 2.66, "trained once on the source cohort, then frozen", 5.7, MUTE, style="italic")

panel(R0, 1.12, RW, 1.24, "Why Shrink", BUR)
rp = sub(R0 + 0.30, 1.38, RW - 0.44, 0.64)
wv = np.linspace(0, 1, 200); K2, S2 = 1.0, 0.6
risk = (1 - wv) ** 2 * K2 + wv ** 2 * S2; ws = K2 / (K2 + S2)
rp.plot(wv, risk, color=BUR, lw=1.2); rp.fill_between(wv, risk, risk.max() * 1.05, color=BUR3, lw=0)
rp.plot([ws], [K2 * S2 / (K2 + S2)], "o", ms=3.4, color=BUR)
rp.annotate(r"$w^{*}=\kappa^2/(\kappa^2+\mathrm{SE}^2)$", (ws, K2 * S2 / (K2 + S2)), (0.12, 0.78), fontsize=5.6, color=BUR,
            arrowprops=dict(arrowstyle="-", lw=0.5, color=BUR))
rp.text(0.0, K2 + 0.03, "frozen", fontsize=5.4, color=MUTE, ha="left", va="bottom"); rp.text(1.0, S2 + 0.03, "full", fontsize=5.4, color=MUTE, ha="right", va="bottom")
rp.set_xlim(-0.02, 1.02); rp.set_ylim(0, 1.25); rp.set_xticks([0, 1]); rp.set_yticks([])
rp.set_xlabel(r"weight $w$", fontsize=5.8, labelpad=0); rp.set_ylabel("risk", fontsize=5.8, labelpad=1)
rp.tick_params(labelsize=5.4, length=1.5, pad=1)
for s_ in ("top", "right"): rp.spines[s_].set_visible(False)

panel(R0, 0.03, RW, 1.03, "Harmful Adaptation", TEA)
rbox(R0 + 0.10, 0.50, RW - 0.20, 0.30, TEA3, TEA2, 0.08)
T(R0 + RW / 2, 0.65, r"$\Delta\mathrm{BAcc}=\mathrm{BAcc}_{\mathcal{T}}(\mathrm{adapted})-\mathrm{BAcc}_{\mathcal{T}}(\mathrm{frozen})\leq-\delta$", 5.6)
T(R0 + RW / 2, 0.33, r"$\delta=0.02$ (0.01, 0.05);  fixed test half", 5.8, INK)
T(R0 + RW / 2, 0.15, "10 reference draws per $k$", 5.6, MUTE, style="italic")

fig.savefig(OUT, bbox_inches="tight", pad_inches=0.01)
fig.savefig(OUT.replace(".pdf", ".png"), dpi=240, bbox_inches="tight", pad_inches=0.01)
print("written", OUT)
