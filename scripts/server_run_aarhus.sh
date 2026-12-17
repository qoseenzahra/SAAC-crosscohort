#!/bin/bash
# FreeSurfer 7.4.1 for the Aarhus MCI cohort (held-out validation; T1 already skull-stripped).
# Pre-specified: recon-all -all -noskullstrip; if the Talairach check fails, re-run once with
# -notal-check (same rule as MiND). Only stats + scripts are kept in fs/.
R=${WORKDIR:-/path/to/workdir}/braintab_aarhus
export FREESURFER_HOME=${FS_DIR:-${WORKDIR:-/path/to/workdir}/freesurfer}
source $FREESURFER_HOME/SetUpFreeSurfer.sh > /dev/null
export FS_LICENSE=$R/freesurfer_license.txt
export SUBJECTS_DIR=$R/work
mkdir -p $R/work $R/fs $R/logs
run_one() {
  id=$1; s=aarhus$id; L=$R/logs/$s.log
  [ -f $R/fs/$s/stats/aseg.stats ] && return
  rm -rf $SUBJECTS_DIR/$s
  recon-all -s $s -i $R/t1/$id/t1/t1_brain.nii.gz -all -noskullstrip > $L 2>&1
  if ! grep -q "finished without error" $SUBJECTS_DIR/$s/scripts/recon-all.log 2>/dev/null; then
    if grep -qi "talairach" $L; then
      rm -rf $SUBJECTS_DIR/$s
      recon-all -s $s -i $R/t1/$id/t1/t1_brain.nii.gz -all -noskullstrip -notal-check > $R/logs/$s.notal.log 2>&1
    fi
  fi
  if grep -q "finished without error" $SUBJECTS_DIR/$s/scripts/recon-all.log 2>/dev/null; then
    mkdir -p $R/fs/$s/scripts && cp -r $SUBJECTS_DIR/$s/stats $R/fs/$s/ && \
    cp $SUBJECTS_DIR/$s/scripts/recon-all.log $SUBJECTS_DIR/$s/scripts/build-stamp.txt $R/fs/$s/scripts/
    echo "$(date) $s OK" >> $R/server_log.txt
  else
    echo "$(date) $s FAILED" >> $R/server_log.txt
  fi
}
export -f run_one; export R
echo "$(date) START $(ls $R/t1 | wc -l) subjects" >> $R/server_log.txt
ls $R/t1 | xargs -P 70 -I{} bash -c 'run_one {}'
echo "$(date) ALL DONE: $(ls $R/fs | wc -l) finished" >> $R/server_log.txt
