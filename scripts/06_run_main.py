"""MAIN EXPERIMENTS: ADNI <-> second cohort, under the frozen ADNI protocol.

python scripts/06_run_main.py data/oasis1.csv
Order (each step skipped if its output already exists, so the run can be restarted):
  joint freeze (ADNI-eligible features intersected with the second cohort by the 90% rule;
  verified against the frozen source protocol and the analysis-code hashes)
  -> source (internal CV in both cohorts, lock) -> external (MAIN: both directions + E8 why)
  -> supplementary (target z, ComBat, ensemble, few-shot, uncertainty, feature groups)
  for the primary task (CN vs CI), then the secondary task (CN vs dementia), then reports.
"""
import os, subprocess, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
import yaml
P = yaml.safe_load(open("configs/paths.yaml")); out = P["out"]
B = sys.argv[1] if len(sys.argv) > 1 else "data/oasis1.csv"
if not os.path.exists(B):
    sys.exit(f"missing {B}: build the second cohort first")
py, run = sys.executable, "scripts/run_crosscohort.py"
io = ["--a", P["adni"], "--b", B, "--out", out]
steps = []
if not os.path.exists(f"{out}/protocol/protocol.json"):
    steps.append([py, run, "freeze"] + io)
for task in ("cn_vs_ci", "cn_vs_dem"):
    for st in ("source", "external", "supplementary"):
        steps.append([py, run, st, "--task", task] + io)
steps += [[py, "scripts/03_report.py", out],
          [py, "scripts/04_supplementary_report.py", f"{out}/cn_vs_ci", "--primary", "TabICL-v1"]]
t0 = time.time()
for s in steps:
    print(f"\n>>> {time.strftime('%H:%M')} " + " ".join(s[1:]), flush=True)
    if subprocess.run(s, env=dict(os.environ, PYTHONUNBUFFERED="1")).returncode:
        sys.exit("!!! step failed - see the message above (double-click again to continue)")
print(f"\nMAIN EXPERIMENTS DONE in {(time.time()-t0)/60:.1f} min -> {out}/report_main/")
