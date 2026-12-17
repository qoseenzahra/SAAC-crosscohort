#!/bin/bash
# Shows what FreeSurfer is doing right now inside WSL (read-only).
echo "=== $(date) ==="
echo "--- load (1/5/15 min) and memory ---"; uptime; free -g | head -2
echo "--- recon-all jobs running: $(pgrep -fc 'bin/recon-all') ---"
ps -eo pid,etime,pcpu,pmem,comm --sort=-pcpu | head -12
echo "--- current step of each subject ---"
for d in "$HOME"/fs_mind/sub-*; do
  [ -d "$d" ] || continue; s=$(basename "$d")
  st="$d/scripts/recon-all-status.log"
  echo "$s | last change: $(date -r "$st" '+%m-%d %H:%M' 2>/dev/null) | $(tail -1 "$st" 2>/dev/null)"
done
