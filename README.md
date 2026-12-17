# Shift-Aware Adaptive Calibration (SAAC) for cross-cohort cognitive impairment prediction

Code for: Q. Zahra and Y. Wu, "Shift-Aware Adaptive Calibration for Cross-Cohort Cognitive Impairment Prediction," submitted to IEEE Journal of Biomedical and Health Informatics.

**No participant data are included.** ADNI, OASIS-1, MiND, Aarhus and NACC (SCAN/CLARiTI) data must be obtained from their providers under their own data use agreements. Center identifiers are not published.

## Layout
- `braintab_xc/` — feature schema, W-score harmonization, models (LR, RF, XGBoost, TabM, TabICL), metrics, evaluation (`draw_k`: reference draws with at least two cases per class).
- `scripts/saac_lib.py` — SAAC: MAP intercept with N(0, 5^2) prior and Laplace SE (stage 1); shrinkage weight w = kappa_U^2/(kappa_U^2 + SE^2) for the intercept and the threshold (stage 2); ridge Platt comparator.
- `scripts/run_crosscohort.py`, `scripts/10_saac.py` — locked main analysis.
- `scripts/23_build_nacc.py`, `24_nacc_heldout.py` — NACC cohort and held-out evaluation.
- `scripts/25*.py`, `26_*.py` — revision 1 analyses (comparators, ablation, centers/vendors, windows, TabICL on NACC).
- `scripts/28_revision2.py` — identical threshold rules, harm thresholds, pool-only kappa_U, center-clustered bootstrap.
- `scripts/27_*.py`, `29_*.py`, `31_revision2_tables.py`, `32_fig_flow.py`, `34_fig1_pipeline_visual.py` — figures and tables.
- `protocol/` — frozen protocols written before any external result, and `SHA256SUMS` of the frozen code. `protocol_saac.json` records the SHA-256 of `saac_lib.py` and `10_saac.py`; check with `sha256sum -c protocol/SHA256SUMS`.

## Environment
`pip install -r requirements-lock.txt` (exact versions used; Python 3.13). FreeSurfer 7.x outputs (aseg/aparc stats) are the inputs.

## Order of execution
1. Build cohort tables (`01*`, `08`, `15`, `23`) after data access — they write `data/*.csv`.
2. `run_crosscohort.py` and `10_saac.py` (locked analysis).
3. `24_nacc_heldout.py` (held-out NACC).
4. Revision analyses `25a`–`32`.

## License
MIT (see LICENSE).
