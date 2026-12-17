#!/bin/bash
# BrainTab-XC: install FreeSurfer 7.4.1 inside WSL Ubuntu 22.04 (run from SETUP_FREESURFER.bat).
# Needs: data/freesurfer_license.txt in the project (from the free FreeSurfer registration).
# System libraries are installed beforehand by SETUP_FREESURFER.bat as WSL root (no password needed).
set -e
PROJ="$(cd "$(dirname "$0")/.." && pwd)"; cd "$PROJ"
LOG="$PROJ/data/freesurfer_setup_log.txt"; exec > >(tee -a "$LOG") 2>&1
echo "=== $(date) FreeSurfer setup ==="
[ -f data/freesurfer_license.txt ] || { echo "MISSING data/freesurfer_license.txt - register at https://surfer.nmr.mgh.harvard.edu/registration.html and save the emailed license.txt there"; exit 1; }
command -v tcsh >/dev/null || { echo "system libraries missing (tcsh) - the root step in SETUP_FREESURFER.bat failed"; exit 1; }
cd ~
F=freesurfer-linux-ubuntu22_amd64-7.4.1.tar.gz
if [ ! -x ~/freesurfer/bin/recon-all ]; then
  LOCAL="$PROJ/data/downloads/freesurfer/$F"
  if [ -f "$LOCAL" ]; then
    echo "extracting the downloaded archive (several minutes) ..."; tar -xzf "$LOCAL" -C ~
  else
    wget -c --tries=50 --timeout=60 "https://surfer.nmr.mgh.harvard.edu/pub/dist/freesurfer/7.4.1/$F"
    echo "extracting ..."; tar -xzf "$F" && rm -f "$F"
  fi
fi
cp "$PROJ/data/freesurfer_license.txt" ~/freesurfer/license.txt
grep -q FREESURFER_HOME ~/.bashrc || { echo 'export FREESURFER_HOME=$HOME/freesurfer' >> ~/.bashrc; echo 'source $FREESURFER_HOME/SetUpFreeSurfer.sh > /dev/null' >> ~/.bashrc; }
export FREESURFER_HOME=$HOME/freesurfer; source $FREESURFER_HOME/SetUpFreeSurfer.sh > /dev/null
recon-all -version
echo "FREESURFER SETUP DONE"
