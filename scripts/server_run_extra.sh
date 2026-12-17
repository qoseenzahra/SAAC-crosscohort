#!/bin/bash
# BrainTab-XC: EXTRA FreeSurfer workers on the LAB SERVER, next to the running server_run_mind.sh (same settings).
# Usage (in the braintab_mind folder): FS_DIR=${WORKDIR:-/path/to/workdir}/freesurfer nohup bash server_run_extra.sh 20 > run_extra.out 2>&1 &
# No duplicate work: skips subjects the main run is doing (work/<sub> exists) and CLAIMS each subject it starts
# (placeholder stats files containing 'CLAIMED'), which the main run treats as done and skips.
# The placeholders are overwritten by the real stats when the subject finishes, or removed if it fails.
JOBS="${1:-20}"; cd "$(dirname "$0")"; BASE="$(pwd)"
export FREESURFER_HOME="${FS_DIR:-$(dirname "$BASE")/freesurfer}"
source "$FREESURFER_HOME/SetUpFreeSurfer.sh" > /dev/null || { echo "FreeSurfer not found"; exit 1; }
[ -f "$FREESURFER_HOME/license.txt" ] || export FS_LICENSE="$BASE/freesurfer_license.txt"
recon-all -version
export SUBJECTS_DIR="$BASE/work2"; mkdir -p "$SUBJECTS_DIR" "$BASE/errors"; LOG="$BASE/server_log.txt"
one() {
  s="$1"; t1="$2"; st="$BASE/mind_fs/$s/stats"
  [ -f "$st/aseg.stats" ] && [ -f "$st/rh.aparc.stats" ] && return 0      # done (or claimed)
  [ -e "$BASE/work/$s" ] && return 0                                       # main run is doing it
  mkdir -p "$st"; echo CLAIMED > "$st/aseg.stats"; echo CLAIMED > "$st/rh.aparc.stats"
  rm -rf "$SUBJECTS_DIR/$s"; t0=$(date +%s); echo "$(date '+%m-%d %H:%M') start $s (extra)" >> "$LOG"
  if recon-all -s "$s" -i "$BASE/mind/$t1" -all -openmp 1 > "$SUBJECTS_DIR/$s.out" 2>&1; then
    mkdir -p "$BASE/mind_fs/$s/scripts"; cp -r "$SUBJECTS_DIR/$s/stats" "$BASE/mind_fs/$s/"
    cp "$SUBJECTS_DIR/$s/scripts/recon-all.log" "$SUBJECTS_DIR/$s/scripts/build-stamp.txt" "$BASE/mind_fs/$s/scripts/" 2>/dev/null
    rm -rf "$SUBJECTS_DIR/$s" "$SUBJECTS_DIR/$s.out"
    echo "$(date '+%m-%d %H:%M') done  $s ($(( ($(date +%s)-t0)/60 )) min, extra)" >> "$LOG"
  else
    rm -rf "$BASE/mind_fs/$s"; tail -n 60 "$SUBJECTS_DIR/$s.out" > "$BASE/errors/$s.txt"
    echo "$(date '+%m-%d %H:%M') FAILED $s (extra)" >> "$LOG"
  fi
}
export -f one; export BASE SUBJECTS_DIR LOG
echo "$(date '+%m-%d %H:%M') === server EXTRA run: $JOBS more parallel ===" >> "$LOG"
python3 - mind_selection.csv <<'PY' | xargs -P "$JOBS" -n 2 bash -c 'one "$0" "$1"'
import csv, random, sys
rows = list(csv.DictReader(open(sys.argv[1])))
cn = [r for r in rows if r["group"] == "CN"]; mci = [r for r in rows if r["group"] != "CN"]
rng = random.Random(2026); rng.shuffle(cn); rng.shuffle(mci)
out, i, j = [], 0, 0
while i < len(cn) or j < len(mci):
    if j < len(mci) and (i >= len(cn) or j / len(mci) <= i / len(cn)):
        out.append(mci[j]); j += 1
    else:
        out.append(cn[i]); i += 1
# main server run: middle part from its end backwards, then the last 50.  extra: last 50 from the end, then the rest.
out = out[-50:][::-1] + out[:-50]
for r in out:
    print(r["participant_id"], r["t1"])
PY
echo "$(date '+%m-%d %H:%M') === server extra pass finished ===" >> "$LOG"
