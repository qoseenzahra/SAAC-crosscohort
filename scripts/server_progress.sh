# Runs ON THE SERVER via: ssh user@ip "bash -s ${WORKDIR:-/path/to/workdir}" < scripts/server_progress.sh  (read only)
D="${1:-${WORKDIR:-/path/to/workdir}}/braintab_mind"
cd "$D" 2>/dev/null || { echo "    Not started yet (upload still running?)"; exit 0; }
n=$(grep -L "^CLAIMED" mind_fs/sub-*/stats/aseg.stats 2>/dev/null | wc -l)
echo "    Subjects with results on server: $n of 187"
echo "    Running right now: $(ls -d work/sub-*/ work2/sub-*/ 2>/dev/null | wc -l) subjects    Failed: $(ls errors 2>/dev/null | wc -l)"
echo
echo "  Last activity:"
tail -n 8 server_log.txt 2>/dev/null | sed 's/^/     /'
[ -s run.out ] && grep -qi error run.out && { echo; echo "  run.out:"; tail -n 5 run.out | sed 's/^/     /'; }
exit 0
