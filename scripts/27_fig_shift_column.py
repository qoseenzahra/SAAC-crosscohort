"""REVISION: redraw the controlled-shift figure (data unchanged: results/prof/B_factor_summary.csv) for one column."""
import pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, os
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
d = pd.read_csv("results/prof/B_factor_summary.csv"); d = d[d.factor == "shift"]
plt.rcParams.update({"font.size": 7.5, "font.family": "serif", "axes.linewidth": 0.6, "lines.linewidth": 1.4, "pdf.fonttype": 42})
fig, ax = plt.subplots(3, 1, figsize=(3.45, 2.9), sharex=True)
col = {"SAAC": "#2a6fdb", "full (w=1)": "#e07b39", "fixed w=0.5": "#7f7f7f"}
lab = {"SAAC": "SAAC", "full (w=1)": "Full ($w=1$)", "fixed w=0.5": "Fixed $w=0.5$"}
ls = {"cn_vs_ci": "-", "cn_vs_mci": "--"}; tl = {"cn_vs_ci": "CN vs CI", "cn_vs_mci": "CN vs MCI"}
for t in ("cn_vs_ci", "cn_vs_mci"):
    g = d[(d.task == t) & (d.strategy == "SAAC")].sort_values("level")
    ax[0].plot(g.level, g.w, ls[t], color=col["SAAC"], marker="o", ms=2.5, label=tl[t])
    for st in ("SAAC", "fixed w=0.5", "full (w=1)"):
        g = d[(d.task == t) & (d.strategy == st)].sort_values("level")
        ax[1].plot(g.level, g.regret, ls[t], color=col[st], marker="o", ms=2.5, label=lab[st] if t == "cn_vs_ci" else None)
        ax[2].plot(g.level, 100 * g.neg_rate, ls[t], color=col[st], marker="o", ms=2.5)
leg = dict(frameon=False, borderaxespad=0.1, labelspacing=0.25, fontsize=7)
ax[0].set_ylabel("SAAC $w$"); ax[0].set_ylim(0, 1); ax[0].legend(loc="lower right", **leg)
ax[1].set_ylabel("Regret"); ax[1].legend(loc="upper left", **leg)
ax[2].set_ylabel("Harm (%)"); ax[2].set_xlabel(r"Injected shift $\delta$ (fraction of ADNI$\rightarrow$OASIS-1 CN offset)")
for a, l in zip(ax, "abc"):
    a.grid(alpha=0.25, lw=0.4); a.spines[["top", "right"]].set_visible(False); a.set_title(f"({l})", loc="left", fontsize=7.5, fontweight="bold", pad=2)
fig.align_ylabels(); fig.tight_layout(h_pad=0.4); fig.savefig("results/revision/fig_shift_column.pdf"); fig.savefig("results/revision/fig_shift_column.png", dpi=200); print("ok")
