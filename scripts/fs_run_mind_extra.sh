#!/bin/bash
# BrainTab-XC: EXTRA FreeSurfer workers next to the main run (run from FREESURFER_EXTRA_2.bat).
# Same recon-all settings as the main run. Works from the END of the same list (only the last 50 subjects),
# so it does not meet the main run, which works from the start. Skips subjects the main run is doing.
# Same recon-all defaults for every scan (no manual edits). Works in WSL's own disk for speed,
# copies stats/ + recon-all.log to the project, then removes the large intermediate files.
# Resumable: finished subjects (stats copied) are skipped. JOBS parallel jobs (default 3: 15 GB RAM).
PROJ="$(cd "$(dirname "$0")/.." && pwd)"; JOBS="${1:-3}"; cd "$PROJ"
export FREESURFER_HOME=$HOME/freesurfer; source $FREESURFER_HOME/SetUpFreeSurfer.sh > /dev/null
export SUBJECTS_DIR=$HOME/fs_mind; mkdir -p $SUBJECTS_DIR
OUT="$PROJ/data/raw/mind_fs"; mkdir -p "$OUT"
LOG="$PROJ/data/freesurfer_mind_log.txt"
one() {
  s="$1"; t1="$2"
  [ -f "$OUT/$s/stats/aseg.stats" ] && [ -f "$OUT/$s/stats/rh.aparc.stats" ] && return 0
  [ -e "$SUBJECTS_DIR/$s" ] && return 0   # already being processed by the main run
  rm -rf "$SUBJECTS_DIR/$s"; t0=$(date +%s)
  echo "$(date '+%m-%d %H:%M') start $s (extra)" >> "$LOG"
  # FreeSurfer (tcsh) breaks on spaces in paths: copy the T1 to a space-free WSL path first
  mkdir -p "$HOME/fs_input"; inp="$HOME/fs_input/$s.nii.gz"; cp "$PROJ/data/raw/mind/$t1" "$inp"
  if recon-all -s "$s" -i "$inp" -all -openmp 1 > "$SUBJECTS_DIR/$s.out" 2>&1; then
    rm -f "$inp"
    mkdir -p "$OUT/$s/scripts"; cp -r "$SUBJECTS_DIR/$s/stats" "$OUT/$s/"
    cp "$SUBJECTS_DIR/$s/scripts/recon-all.log" "$SUBJECTS_DIR/$s/scripts/build-stamp.txt" "$OUT/$s/scripts/" 2>/dev/null
    rm -rf "$SUBJECTS_DIR/$s" "$SUBJECTS_DIR/$s.out"
    echo "$(date '+%m-%d %H:%M') done  $s ($(( ($(date +%s)-t0)/60 )) min)" >> "$LOG"
  else
    mkdir -p "$PROJ/data/raw/mind_fs_errors"; tail -n 60 "$SUBJECTS_DIR/$s.out" > "$PROJ/data/raw/mind_fs_errors/$s.txt" 2>/dev/null
    echo "$(date '+%m-%d %H:%M') FAILED $s - see data/raw/mind_fs_errors/$s.txt" >> "$LOG"
  fi
}
export -f one; export PROJ SUBJECTS_DIR OUT LOG
echo "$(date '+%m-%d %H:%M') === EXTRA run: $JOBS more parallel jobs (from the end of the list), $(tail -n +2 data/mind_selection.csv | wc -l) scans ===" >> "$LOG"
python3 - "$PROJ/data/mind_selection.csv" <<'PY' | xargs -P "$JOBS" -n 2 bash -c 'one "$0" "$1"'
import csv, random, sys
rows = list(csv.DictReader(open(sys.argv[1])))
# processing ORDER only (the subject set is fixed): CN and MCI interleaved in a fixed random
# order (seed 2026), so that any interim subset stays balanced; no labels enter FreeSurfer
cn = [r for r in rows if r["group"] == "CN"]; mci = [r for r in rows if r["group"] != "CN"]
rng = random.Random(2026); rng.shuffle(cn); rng.shuffle(mci)
out, i, j = [], 0, 0
while i < len(cn) or j < len(mci):
    if j < len(mci) and (i >= len(cn) or j / len(mci) <= i / len(cn)):
        out.append(mci[j]); j += 1
    else:
        out.append(cn[i]); i += 1
out = out[-50:][::-1]   # last 50 subjects, from the end
for r in out:
    print(r["participant_id"], r["t1"])
PY
n=$(ls -d "$OUT"/sub-*/stats 2>/dev/null | wc -l)
echo "$(date '+%m-%d %H:%M') === extra pass finished: $n subjects with stats ===" >> "$LOG"
