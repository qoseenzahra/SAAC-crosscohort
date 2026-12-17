"""Main-paper tables and figures from a BrainTab-XC run.

python scripts/03_report.py results            ->  results/report_main/

Main paper   Table 1 cohorts | Table 2 pure external validation, both directions
             (AUC, balanced accuracy, sensitivity, specificity, Brier, ECE, calibration
             slope and intercept, all with 95% CIs; internal AUC on the same target
             participants and the paired gap) | Table 3 why performance changes (E8)
             Figure 1 internal vs external AUC | Figure 2 external reliability curves |
             Figure 3 cohort differences of the CN groups per feature
Supplement   Table S1 analyses using unlabelled target data (target z, ComBat) and the
             ensemble | secondary task (CN vs dementia) Table 2 + 3 when it was run
"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def savefig(fig, stem):
    """PNG always; PDF when the PDF backend can load (some Windows policies block its font DLL)."""
    fig.savefig(f"{stem}.png", dpi=200)
    try:
        fig.savefig(f"{stem}.pdf")
    except Exception as e:                      # noqa: BLE001
        print(f"  (PDF skipped for {os.path.basename(stem)}: {type(e).__name__})")


def _md(df):
    """Markdown table; falls back to plain text when the optional 'tabulate' package is missing."""
    try:
        return df.to_markdown(index=False)
    except ImportError:
        return "```\n" + df.to_string(index=False) + "\n```"


R = sys.argv[1] if len(sys.argv) > 1 else "results"
O = f"{R}/report_main"; os.makedirs(O, exist_ok=True)
P = json.load(open(f"{R}/protocol/protocol.json"))
TASK = {"cn_vs_ci": "CN vs CI (MCI + dementia) - primary", "cn_vs_dem": "CN vs dementia - secondary"}
md = [f"# BrainTab-XC main results\n", f"Protocol fingerprint `{P['fingerprint'][:16]}`, frozen {P['created_utc']}. "
      f"{P['n_features']} common FreeSurfer features; age range {P['age_range'][0]:.1f}-{P['age_range'][1]:.1f} y. "
      f"Threshold rule: {P['threshold_rule']}. CIs: {P['ci']}.\n"]


def ci(r, k, f="{:.3f}"):
    return f"{f.format(r[k])} [{f.format(r[k + '_lo'])}, {f.format(r[k + '_hi'])}]"


def save(df, name, caption):
    df.to_csv(f"{O}/{name}.csv", index=False)
    with open(f"{O}/{name}.tex", "w") as fh:
        fh.write(df.to_latex(index=False, escape=True, caption=caption, label=f"tab:{name}"))
    md.extend([f"## {name}: {caption}", _md(df), ""])


for task in ("cn_vs_ci", "cn_vs_dem"):
    T = f"{R}/{task}"
    if not os.path.exists(f"{T}/E2_external_AtoB.csv"):
        continue
    sfx = "" if task == "cn_vs_ci" else "_secondary"
    md.append(f"\n# Task: {TASK[task]}\n")
    if task == "cn_vs_ci":
        md += ["## Table 1: cohorts", "```", open(f"{T}/cohorts.txt").read(), "```", ""]
    E2 = pd.concat([pd.read_csv(f"{T}/E2_external_{d}.csv") for d in ("AtoB", "BtoA")])
    t2 = pd.DataFrame([{"Direction": r.direction, "Model": r.model, "External AUC": ci(r, "auc"),
                        "Balanced acc.": ci(r, "bacc"), "Sensitivity": ci(r, "sens"), "Specificity": ci(r, "spec"),
                        "Brier": ci(r, "brier"), "ECE": ci(r, "ece"), "Cal. slope": ci(r, "cal_slope", "{:.2f}"),
                        "Cal. intercept": ci(r, "cal_itl", "{:+.2f}"),
                        "Internal AUC (target CV)": f"{r.internal_auc_target:.3f} [{r.internal_auc_lo:.3f}, {r.internal_auc_hi:.3f}]",
                        "Gap internal - external": f"{r.gap:+.3f} [{r.gap_lo:+.3f}, {r.gap_hi:+.3f}], p={r.gap_p:.3f}"}
                       for _, r in E2.iterrows()])
    save(t2, f"Table2_external{sfx}", f"Pure external validation, source-only training, {TASK[task]}")

    pop = pd.read_csv(f"{T}/E8_population.csv"); dom = pd.read_csv(f"{T}/E8_shift_summary.csv").iloc[0]
    cm = pd.concat([pd.read_csv(f"{T}/E8_calibration_casemix_{d}.csv") for d in ("AtoB", "BtoA")])
    save(pop.round(2), f"Table3a_population{sfx}", "Population differences between the cohorts")
    md.append(f"Domain classifier AUC (cohort predicted from MRI features): all participants "
              f"{dom.domain_auc_all:.3f}; CN only {dom.domain_auc_cn_only:.3f}.\n")
    cols = [c for c in ["direction", "model", "prev_source", "prev_target", "citl_observed", "citl_expected_from_prevalence",
                        "citl_unexplained", "auc_cn_vs_mci", "auc_cn_vs_dem", "dementia_frac_source",
                        "dementia_frac_target", "auc_reweighted_to_source_mix"] if c in cm]
    save(cm[cols].round(3), f"Table3b_calibration_casemix{sfx}", "Prior shift and case-mix (spectrum) analysis")

    # Figure 1: internal vs external AUC
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for a, (dname, g) in zip(ax, E2.groupby("direction", sort=False)):
        x = np.arange(len(g))
        a.errorbar(x - .12, g.internal_auc_target, yerr=[g.internal_auc_target - g.internal_auc_lo, g.internal_auc_hi - g.internal_auc_target],
                   fmt="o", color="#4C6A92", label="internal CV on target")
        a.errorbar(x + .12, g.auc, yerr=[g.auc - g.auc_lo, g.auc_hi - g.auc], fmt="s", color="#C0504D", label="external (source-trained)")
        a.set_xticks(x); a.set_xticklabels(g.model, rotation=30); a.set_title(dname); a.grid(axis="y", alpha=.3)
    ax[0].set_ylabel("AUC (95% CI)"); ax[0].legend(fontsize=8, loc="lower left"); fig.tight_layout()
    savefig(fig, f"{O}/Figure1_internal_vs_external{sfx}")
    plt.close(fig)

    # Figure 2: external reliability curves
    fig, ax = plt.subplots(1, 2, figsize=(9, 4))
    for a, d in zip(ax, ("AtoB", "BtoA")):
        pr = pd.read_csv(f"{T}/E2_external_{d}_pred.csv"); y = pr.dx.to_numpy()
        for m in [c for c in pr.columns if c not in ("dx", "dx3")]:
            p = pr[m].to_numpy(); q = np.quantile(p, np.linspace(0, 1, 11)); b = np.clip(np.digitize(p, q[1:-1]), 0, 9)
            xs = [p[b == i].mean() for i in range(10) if (b == i).any()]; ys = [y[b == i].mean() for i in range(10) if (b == i).any()]
            a.plot(xs, ys, "o-", ms=3, label=m)
        a.plot([0, 1], [0, 1], "k--", lw=.8); a.set_xlabel("predicted probability"); a.set_title(E2.direction.unique()[0 if d == "AtoB" else 1])
    ax[0].set_ylabel("observed CI fraction"); ax[1].legend(fontsize=7); fig.tight_layout()
    savefig(fig, f"{O}/Figure2_reliability{sfx}")
    plt.close(fig)

    if task == "cn_vs_ci":   # Figure 3: CN feature shift
        fs = pd.read_csv(f"{T}/E8_feature_shift.csv").head(20).iloc[::-1]
        fig, ax = plt.subplots(figsize=(6, 5.5))
        ax.barh(fs.feature, fs.d_cn, color=np.where(fs.d_cn > 0, "#C0504D", "#4C6A92"))
        ax.axvline(0, color="k", lw=.8); ax.set_xlabel(f"standardised CN difference ({P['cohort_B']} - {P['cohort_A']}), age/sex/eTIV adjusted")
        fig.tight_layout()
        savefig(fig, f"{O}/Figure3_feature_shift")
        # Figure 4: the same CN differences drawn on the brain (Desikan-Killiany thickness + aseg volumes)
        from braintab_xc import brainplot
        full = pd.read_csv(f"{T}/E8_feature_shift.csv")
        lim = max(0.5, float(np.nanmax(np.abs(full.d_cn))))
        cmap, nrm = plt.get_cmap("RdBu_r"), matplotlib.colors.Normalize(-lim, lim)
        cols = {"dk": {}, "aseg": {}}
        for _, r in full.iterrows():
            at, reg = brainplot.feature_to_region(r.feature)
            if at == "dk" and r.feature.startswith("thk_"):
                cols["dk"][reg] = cmap(nrm(r.d_cn))
            elif at == "aseg":
                cols["aseg"][reg] = cmap(nrm(r.d_cn))
        fig = plt.figure(figsize=(7.2, 2.6)); g = fig.add_gridspec(1, 3, width_ratios=[2.2, 1, 0.08], wspace=0.05)
        ax = fig.add_subplot(g[0]); brainplot.draw(ax, cols["dk"], "dk"); ax.set_title("cortical thickness", fontsize=8)
        ax = fig.add_subplot(g[1]); brainplot.draw(ax, cols["aseg"], "aseg"); ax.set_title("subcortical volume", fontsize=8)
        cb = fig.colorbar(matplotlib.cm.ScalarMappable(nrm, cmap), cax=fig.add_subplot(g[2]))
        cb.set_label(f"CN difference d ({P['cohort_B']} - {P['cohort_A']})", fontsize=7)
        savefig(fig, f"{O}/Figure4_brain_shift_map")
        plt.close(fig)
        plt.close(fig)

    sup = [f"{T}/{s}_{d}.csv" for s in ("S1_target_z", "S2_combat", "S3_ensemble") for d in ("AtoB", "BtoA")]
    sup = [pd.read_csv(f) for f in sup if os.path.exists(f)]
    if sup:
        S = pd.concat(sup)
        save(pd.DataFrame([{"Analysis": r.analysis, "Direction": r.direction, "Model": r.model, "AUC": ci(r, "auc"),
                            "Balanced acc.": ci(r, "bacc"), "ECE": ci(r, "ece"), "Cal. slope": ci(r, "cal_slope", "{:.2f}")}
                           for _, r in S.iterrows()]),
             f"TableS1_supplementary{sfx}", "Supplementary: analyses using unlabelled target data, and the ensemble")

open(f"{O}/summary.md", "w").write("\n".join(md))
print("main report written to", O)
