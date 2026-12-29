# Shift-Aware Adaptive Calibration (SAAC) for cross-cohort cognitive impairment prediction

Code for: Q. Zahra, C. Zhang and Y. Wu, "Shift-Aware Adaptive Calibration for Cross-Cohort Cognitive Impairment Prediction," submitted to IEEE Journal of Biomedical and Health Informatics.

**No participant data are included.** ADNI, OASIS-1, MiND, Aarhus and NACC (SCAN/CLARiTI) data must be obtained from their providers under their own data use agreements. Center identifiers are not published.

## Layout
- `braintab_xc/` — feature schema, W-score harmonization, models (LR, RF, XGBoost, TabM, TabICL), metrics, evaluation (`draw_k`: reference draws with at least two cases per class).
- `scripts/saac_lib.py` — SAAC: MAP intercept with N(0, 5^2) prior and Laplace SE (stage 1); shrinkage weight w = kappa_U^2/(kappa_U^2 + SE^2) for the intercept and the threshold (stage 2); ridge Platt comparator.
- `scripts/run_crosscohort.py`, `scripts/10_saac.py` — locked main analysis.
- `scripts/23_build_nacc.py`, `24_nacc_heldout.py` — NACC cohort and held-out evaluation.
- `scripts/25*.py`, `26_*.py` — revision 1 analyses (comparators, ablation, centers/vendors, windows, TabICL on NACC).
- `scripts/28_revision2.py` — identical threshold rules, harm thresholds, pool-only kappa_U, center-clustered bootstrap.
- `scripts/27_*.py`, `29_*.py`, `31_revision2_tables.py`, `32_fig_flow.py`, `34_fig1_pipeline_visual.py` — figures and tables.
- `scripts/40_nacc_by_source.py` — NACC harm and balanced-accuracy changes reported separately for ADNI-trained and OASIS-1-trained models (reads `results/revision/R1_records.csv`).
- `scripts/42_random_sampling.py` — reference sets drawn completely at random (prevalence unknown) against the locked class-proportional draws, fixed weights 0.25/0.5/0.75, and repeated pool-test splits. Reads only the cached frozen scores and labels; writes group-level results to `results/revision4/`.
- `protocol/` — frozen protocols written before any external result, and `SHA256SUMS` of the frozen code. `protocol_saac.json` records the SHA-256 of `saac_lib.py` and `10_saac.py`; check with `sha256sum -c protocol/SHA256SUMS`.

## Environment
`pip install -r requirements-lock.txt` (exact versions used; Python 3.13). FreeSurfer 7.x outputs (aseg/aparc stats) are the inputs.

## Order of execution
Run everything from the repository root. `configs/paths.yaml` sets the ADNI table and the output folder (`results/`).

1. **Cohort tables** (after data access; each writes `data/*.csv`): `01b_build_adni2.py`, `01c_build_oasis1.py`, `08_build_mind.py`, `15_build_aarhus.py`, `23_build_nacc.py`.
2. **Protocol**: the scripts read `results/protocol_source/protocol_source.json`, `results/protocol/protocol.json` and `results/saac/protocol_saac.json`. The published copies are in `protocol/`:
   ```
   mkdir -p results/protocol_source results/protocol results/saac
   cp protocol/protocol_source.json results/protocol_source/
   cp protocol/protocol.json results/protocol/
   cp protocol/protocol_saac.json results/saac/
   ```
   They contain the SHA-256 of the original cohort tables, so a run stops if a rebuilt `data/adni.csv` or `data/oasis1.csv` is not byte-identical. To run on newly downloaded data, freeze a new protocol instead: `00_freeze_source.py`, then `06_run_main.py data/oasis1.csv`.
3. **Development cohorts**: `06_run_main.py data/oasis1.csv`, `09_external_mind.py`, `10_saac.py`, `11_feature_transfer.py` (its output is read by the scripts below), `18_prof_experiments.py`.
4. **Held-out cohorts**: `16_validate_aarhus.py`, `24_nacc_heldout.py`.
5. **Post hoc analyses**: `22_make_uds_min.py` (writes the reduced UDS table read by 25a); `25a_build_nacc_window.py 90`, `180` and `365`; `25b_revision.py R1 R2 R3 R4 R6`; `25c_tabicl_nacc.py nacc` (after 25b, because Table II excludes TabICL on NACC); `25d_tabicl_summary.py`; `28_revision2.py`; `40_nacc_by_source.py`; `42_random_sampling.py`.
6. **Tables and figures**: `26_revision_tables.py`, `31_revision2_tables.py`, then the figure scripts: `43_fig1_saac.py` (Fig. 1; needs Chrome and KaTeX, see the script), `29` (Figs. 2 and 4), `27` (Fig. 3) and `32` (Fig. S1).

## Where the main results come from
| Paper | Script |
|---|---|
| Table II (ablation and comparators) | `25b_revision.py R1`, `26_revision_tables.py` |
| Table III (paired differences), harm thresholds, identical threshold rules | `28_revision2.py`, `31_revision2_tables.py` |
| Pool-only (non-transductive) shift | `28_revision2.py`, method `SAAC (pool shift)` |
| NACC centers and vendors | `25b_revision.py R2`, `28_revision2.py` |
| Controlled shift | `18_prof_experiments.py` |
| Random reference sampling, repeated splits | `42_random_sampling.py` |

## Notes on the protocol
- `protocol_saac.json` was written before the held-out analyses and names Aarhus and UCSF as held out. UCSF was later excluded because its folder codes are not diagnoses, and NACC took its place; the SAAC code did not change.
- Reference sets are drawn with the class proportions of the adaptation pool (`draw_k` in `braintab_xc/evaluate.py`), not by unconstrained random sampling. `42_random_sampling.py` tests what changes with random sampling.
- `protocol_source.json` allowed a NACC scan-to-visit gap of up to 365 days. The later NACC rules (header of `23_build_nacc.py`) narrowed it to 180 days. The 90- and 365-day windows are run as sensitivity analyses (`25b_revision.py R4`).
- `NACC_PREREGISTRATION.txt`, named in the script headers, is not in this repository yet; its rules are summarized in the header of `23_build_nacc.py`.

## License
MIT (see LICENSE).
