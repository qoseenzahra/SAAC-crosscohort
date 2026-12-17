#!/bin/bash
# BrainTab-XC: run FreeSurfer 7.4.1 recon-all on the MiND scans on the LAB SERVER.
# Same settings as the laptop run (recon-all -all, defaults, no edits), so results are identical in method.
# Usage on the server (inside the folder you uploaded):  nohup bash server_run_mind.sh 24 > run.out 2>&1 &
#   24 = number of subjects in parallel (about: number of CPU cores, and <= RAM in GB / 3)
# Resumable: subjects with stats already in mind_fs/ (including those copied from the laptop) are skipped.
JOBS="${1:-auto}"; cd "$(dirname "$0")"; BASE="$(pwd)"
# always the same FreeSurfer 7.4.1 build as the laptop (unpacked in ~/freesurfer), not a system install
export FREESURFER_HOME="${FS_DIR:-$(dirname "$BASE")/freesurfer}"
if [ "$JOBS" = "auto" ]; then
  C=$(( $(nproc) / 2 )); M=$(free -g | awk '/Mem:/{print $2}'); JOBS=$(( C < M/3 ? C : M/3 ))   # use only HALF the cores: shared lab server; [ "$JOBS" -lt 1 ] && JOBS=1
fi
source "$FREESURFER_HOME/SetUpFreeSurfer.sh" > /dev/null || { echo "FreeSurfer not found: set FREESURFER_HOME"; exit 1; }
[ -f "$FREESURFER_HOME/license.txt" ] || cp freesurfer_license.txt "$FREESURFER_HOME/license.txt" 2>/dev/null || export FS_LICENSE="$BASE/freesurfer_license.txt"
recon-all -version
export SUBJECTS_DIR="$BASE/work"; mkdir -p "$SUBJECTS_DIR" "$BASE/mind_fs" "$BASE/errors"; LOG="$BASE/server_log.txt"
one() {
  s="$1"; t1="$2"
  [ -f "$BASE/mind_fs/$s/stats/aseg.stats" ] && [ -f "$BASE/mind_fs/$s/stats/rh.aparc.stats" ] && return 0
  rm -rf "$SUBJECTS_DIR/$s"; t0=$(date +%s); echo "$(date '+%m-%d %H:%M') start $s" >> "$LOG"
  if recon-all -s "$s" -i "$BASE/mind/$t1" -all -openmp 1 > "$SUBJECTS_DIR/$s.out" 2>&1; then
    mkdir -p "$BASE/mind_fs/$s/scripts"; cp -r "$SUBJECTS_DIR/$s/stats" "$BASE/mind_fs/$s/"
    cp "$SUBJECTS_DIR/$s/scripts/recon-all.log" "$SUBJECTS_DIR/$s/scripts/build-stamp.txt" "$BASE/mind_fs/$s/scripts/" 2>/dev/null
    rm -rf "$SUBJECTS_DIR/$s" "$SUBJECTS_DIR/$s.out"
    echo "$(date '+%m-%d %H:%M') done  $s ($(( ($(date +%s)-t0)/60 )) min)" >> "$LOG"
  else
    tail -n 60 "$SUBJECTS_DIR/$s.out" > "$BASE/errors/$s.txt"; echo "$(date '+%m-%d %H:%M') FAILED $s" >> "$LOG"
  fi
}
export -f one; export BASE SUBJECTS_DIR LOG
echo "$(date '+%m-%d %H:%M') === server run: $JOBS parallel ===" >> "$LOG"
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
# laptop main run works from the START, laptop extra run does the LAST 50 (from the end).
# server: the middle part from its end backwards, then the last 50 as a fallback -> little duplicate work
out = out[:-50][::-1] + out[-50:]
for r in out:
    print(r["participant_id"], r["t1"])
PY
echo "$(date '+%m-%d %H:%M') === finished: $(ls -d mind_fs/sub-*/stats 2>/dev/null | wc -l) subjects with stats ===" >> "$LOG"
