#!/usr/bin/env bash
# Yield art2 to other users: cancel our job(s) as soon as another user's job is pending
# on the gpu partition. Started automatically inside jobs by scripts/art2 and
# scripts/agent_job.sh; long experiments are resumable, so cancelling loses no work.
#   scripts/yield_watch.sh <jobid> [<jobid> ...]
set -uo pipefail
me=$(whoami)
jobs=$(IFS=,; echo "$*")
while squeue -h -j "$jobs" -o %i 2>/dev/null | grep -q .; do
  waiting=$(squeue -h -p gpu -t PD -o "%i %u %b %r" | awk -v me="$me" '$2 != me')
  if [[ -n "$waiting" ]]; then
    echo "$(date -Is) yield_watch: other users are waiting, cancelling $jobs: $waiting" >&2
    scancel "$@"
    exit 0
  fi
  sleep 60
done
