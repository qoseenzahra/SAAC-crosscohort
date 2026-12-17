#!/bin/bash
# UCSF (Dryad 10.7272/Q6MW2F2N) FreeSurfer 7.4.1, all subjects in parallel. Native (not skull-stripped)
# 4T MPRAGE in Analyze format -> standard recon-all -all; on a Talairach failure, rerun with -notal-check.
R=${WORKDIR:-/path/to/workdir}/braintab_ucsf
export FREESURFER_HOME=${FS_DIR:-${WORKDIR:-/path/to/workdir}/freesurfer}
source $FREESURFER_HOME/SetUpFreeSurfer.sh > /dev/null
export FS_LICENSE=$R/freesurfer_license.txt
export SUBJECTS_DIR=$R/work
mkdir -p $R/work $R/fs $R/logs
run_one() {
  sid=$1; s=ucsf_$sid
  [ -f $R/fs/$s/stats/aseg.stats ] && return
  rm -rf $SUBJECTS_DIR/$s
  recon-all -s $s -i $R/t1/$sid/t1.img -all > $R/logs/$s.log 2>&1
  if ! tail -n 5 $SUBJECTS_DIR/$s/scripts/recon-all.log 2>/dev/null | grep -aq "finished without error"; then
    rm -rf $SUBJECTS_DIR/$s
    recon-all -s $s -i $R/t1/$sid/t1.img -all -notal-check > $R/logs/$s.notal.log 2>&1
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
echo "$(date) START $(ls $R/t1 | wc -l) subjects" >> $R/server_log.txt
ls $R/t1 | xargs -P 42 -I{} bash -c 'run_one {}'
echo "$(date) ALL DONE: $(ls $R/fs | wc -l) finished" >> $R/server_log.txt
