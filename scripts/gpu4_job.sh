#!/usr/bin/env bash
# Run one command on one gpu4 RTX 5090 (Slurm partition nvidia) from the gpu4 checkout.
# Setup lives in /tmp/twtom_ml_final (tmpfs: /work is at quota, /home is 20 GiB); see env.sh there.
#   on gpu4:  repo/scripts/gpu4_job.sh python -m spatial_sam3.experiments.train_sam3sp --cond concept
set -euo pipefail
root=/tmp/twtom_ml_final
cmd=$(printf '%q ' "$@")
exec srun -p nvidia --account=compute --gres=gpu:nvidia:1 -n 1 -c "${CPUS:-12}" --mem="${MEM:-48G}" -t "${TIME:-180}" \
  bash -c "source $root/env.sh && cd $root/repo && export PYTHONPATH=$root/repo/src && $cmd"
