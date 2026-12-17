"""Build the common-schema cohort tables from the official downloads.

python scripts/01_build_cohorts.py adni   --merge ADNIMERGE.csv --fs UCSFFSX7.csv --dict UCSFFSX7_DICT.csv --out data/adni.csv
python scripts/01_build_cohorts.py oasis3 --fs OASIS3_FreeSurfer.csv --clin OASIS3_clinical.csv --demo OASIS3_demographics.csv --out data/oasis3.csv
The mapping report (mapped / unmapped columns) is written next to the output.
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import yaml
from braintab_xc.cohorts import load_adni, load_oasis3
from braintab_xc.schema import summary, feature_cols

ap = argparse.ArgumentParser(); ap.add_argument("cohort", choices=["adni", "oasis3"])
for a in ("--merge", "--fs", "--dict", "--clin", "--demo", "--out"):
    ap.add_argument(a)
a = ap.parse_args()
here = os.path.dirname(__file__)
cfg = yaml.safe_load(open(os.path.join(here, "..", "configs", f"{a.cohort}.yaml")))
if a.cohort == "adni":
    df, rep = load_adni(a.merge, a.fs, a.dict, cfg)
else:
    df, rep = load_oasis3(a.fs, a.clin, a.demo, cfg)
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
df.to_csv(a.out, index=False)
json.dump(rep, open(a.out.replace(".csv", "_mapping.json"), "w"), indent=1)
print(summary(df).round(2)); print("features:", len(feature_cols(df)), "| unmapped columns:", len(rep["unmapped"]))
