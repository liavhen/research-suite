#!/usr/bin/env bash
# fwdispatch step body: run the job command, then record its exit code (the daemon reads it, also after a restart).
# usage: run_job.sh <exit-file> <command string>
EXITF=$1; shift
echo "${SLURM_JOB_ID}.${SLURM_STEP_ID} $(hostname) $$" > "${EXITF%.exit}.step"   # <id>.<attempt>.step
bash -c "$1"
rc=$?
echo "$rc $(date +%s) $(hostname)" > "$EXITF.tmp" && mv "$EXITF.tmp" "$EXITF"
exit $rc
