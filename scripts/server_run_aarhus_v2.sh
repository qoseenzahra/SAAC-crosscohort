#!/bin/bash
# Aarhus FreeSurfer, run 2. Run 1 failed for all 67 subjects with the same FS 7.4.1 issue:
# with -noskullstrip, brainmask.mgz is never created and mri_em_register (autorecon2) stops.
# Fix (standard FreeSurfer practice for pre-skull-stripped input): the input is already
# brain-extracted, so brainmask = T1.mgz; then resume with -autorecon2 -autorecon3.
# Settings otherwise unchanged (FS 7.4.1, default parameters). No model/SAAC change.
R=${WORKDIR:-/path/to/workdir}/braintab_aarhus
export FREESURFER_HOME=${FS_DIR:-${WORKDIR:-/path/to/workdir}/freesurfer}
source $FREESURFER_HOME/SetUpFreeSurfer.sh > /dev/null
export FS_LICENSE=$R/freesurfer_license.txt
export SUBJECTS_DIR=$R/work
mkdir -p $R/work $R/fs $R/logs
run_one() {
  id=$1; s=aarhus$id; M=$SUBJECTS_DIR/$s/mri
  [ -f $R/fs/$s/stats/aseg.stats ] && return
  if [ ! -f $M/T1.mgz ]; then
    rm -rf $SUBJECTS_DIR/$s
    recon-all -s $s -i $R/t1/$id/t1/t1_brain.nii.gz -autorecon1 -noskullstrip -notal-check > $R/logs/$s.v2a.log 2>&1
  fi
  if [ -f $M/T1.mgz ]; then
    cp $M/T1.mgz $M/brainmask.auto.mgz && cp $M/brainmask.auto.mgz $M/brainmask.mgz
    recon-all -s $s -autorecon2 -autorecon3 -notal-check > $R/logs/$s.v2.log 2>&1
  fi
  if tail -n 5 $SUBJECTS_DIR/$s/scripts/recon-all.log 2>/dev/null | grep -aq "finished without error"; then
    mkdir -p $R/fs/$s/scripts && cp -r $SUBJECTS_DIR/$s/stats $R/fs/$s/ && \
    cp $SUBJECTS_DIR/$s/scripts/recon-all.log $SUBJECTS_DIR/$s/scripts/build-stamp.txt $R/fs/$s/scripts/
    echo "$(date) $s OK" >> $R/server_log.txt
  else
    echo "$(date) $s FAILED" >> $R/server_log.txt
  fi
}
export -f run_one; export R
echo "$(date) START v2 $(ls $R/t1 | wc -l) subjects" >> $R/server_log.txt
ls $R/t1 | xargs -P 67 -I{} bash -c 'run_one {}'
echo "$(date) ALL DONE: $(ls $R/fs | wc -l) finished" >> $R/server_log.txt
