#!/bin/bash
# slurm_dlc_analyze_finetuned.sh — apply the trained TmazeBlob network to new videos.
#
# Inference only. Same partition/account/env as slurm_dlc_finetune.sh (gengpu /
# p30771 / a100 / dlc3-torch) because it is the same PyTorch top-down model; it
# just skips create_training_dataset and train_network.
#
# One video per array task, so F and K run concurrently on separate GPUs:
#
# The config must be the project the network was trained in. As of the Oct 20
# fine-tune that is TmazeParts-jjm-2026-10-20, NOT the September TmazeBlob
# project -- passing the wrong one silently analyses with the old network.
#
#   sbatch --array=0-1 slurm_dlc_analyze_finetuned.sh \
#     /projects/b1118/dlc_analysis/TmazeParts-jjm-2026-10-20/config.yaml \
#     /scratch/jma819/T_maze_recordings/behaviorVIdeos/F.avi \
#     /scratch/jma819/T_maze_recordings/behaviorVIdeos/K.avi
#
# Without --array it analyses every video listed, serially, in one job.

#SBATCH -p gengpu
#SBATCH -A p30771
#SBATCH --gres=gpu:a100:1
#SBATCH -N 1
#SBATCH -n 8
#SBATCH --mem=32G
#SBATCH -t 02:00:00
#SBATCH --job-name="dlc_analyze_ft"
# %j is unique for both ordinary jobs and individual array tasks. Using %a
# outside an array produces Slurm's NO_VAL sentinel (4294967294).
#SBATCH --output /home/jma819/quest_deeplabcutscripts/logfiles/slurm.%x-%j.out

set -euo pipefail

module purge all
module load anaconda3

# A batch job does not source .bashrc, so `source activate` has no conda shell
# functions to work with (this is what killed job 6535903 in 11 s). Set the hook
# up explicitly, then fall back to the env's interpreter by path.
CONDA_BASE="$(conda info --base 2>/dev/null)"
if [ -n "$CONDA_BASE" ] && [ -f "$CONDA_BASE/etc/profile.d/conda.sh" ]; then
  . "$CONDA_BASE/etc/profile.d/conda.sh"
fi
conda activate dlc3-torch 2>/dev/null || source activate dlc3-torch 2>/dev/null

PY="$(command -v python || true)"
if [ -z "$PY" ] || ! "$PY" -c "import deeplabcut" >/dev/null 2>&1; then
  PY=/home/jma819/.conda/envs/dlc3-torch/bin/python
fi
if ! "$PY" -c "import deeplabcut" >/dev/null 2>&1; then
  echo "cannot import deeplabcut with '$PY' -- fix the environment, do not resubmit"
  exit 1
fi
echo "interpreter: $PY"
"$PY" -c "import deeplabcut, torch; print('deeplabcut', deeplabcut.__version__, '| torch', torch.__version__, '| cuda', torch.cuda.is_available())"

# Abort rather than fall back to CPU. analyze_videos does not refuse a missing
# GPU -- it just runs the top-down HRNet on CPU, which on a 250k-frame video
# means the job burns its entire wall clock and is killed with nothing written.
# A torch built for a newer CUDA than the node's driver shows up here as
# `cuda False` with "driver is too old", and that is fatal, not a warning.
if ! "$PY" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
  echo "torch cannot see a GPU on this node -- refusing to run on CPU."
  "$PY" -c "import torch; print('torch built for CUDA', torch.version.cuda)"
  nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null \
    || echo "nvidia-smi unavailable"
  echo "fix the torch/driver mismatch, then resubmit"
  exit 1
fi

cd /home/jma819/quest_deeplabcutscripts

if [ "$#" -lt 2 ]; then
  echo "usage: sbatch [--array=0-N] slurm_dlc_analyze_finetuned.sh <config.yaml> <video> [video ...]"
  exit 2
fi
CONFIG=$1
shift

VIDEOS=("$@")
ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID:-}
if [ -n "$ARRAY_TASK_ID" ]; then
  if [ "$ARRAY_TASK_ID" -ge "${#VIDEOS[@]}" ]; then
    echo "array index $ARRAY_TASK_ID >= ${#VIDEOS[@]} videos -- nothing to do"
    exit 0
  fi
  VIDEOS=("${VIDEOS[$ARRAY_TASK_ID]}")
fi

# The DLC scorer name encodes Task+date+shuffle+snapshot epochs but NOT the
# project iteration, so a later iteration whose best snapshot lands on the same
# epoch writes over the earlier model's h5/pickle in the default folder. Keep
# each iteration's output separate:
#   sbatch --export=ALL,DLC_DEST=/scratch/jma819/T_maze_recordings/behaviorVIdeos/dlc_out_iter1 \
#          --array=0-8 slurm_dlc_analyze_finetuned.sh <config> <videos...>
DEST_ARGS=()
if [ -n "${DLC_DEST:-}" ]; then
  mkdir -p "$DLC_DEST"
  DEST_ARGS=(--dest "$DLC_DEST")
fi

echo "config : $CONFIG"
echo "videos : ${VIDEOS[*]}"
echo "dest   : ${DLC_DEST:-<default: alongside video in dlc_out_finetuned>}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# ${arr[@]+"${arr[@]}"} -- expanding an empty array under `set -u` is an
# "unbound variable" error before bash 4.4, which would abort the common case
# where DLC_DEST is not set.
"$PY" dlc_analyze_finetuned.py --config "$CONFIG" --videos "${VIDEOS[@]}" \
    ${DEST_ARGS[@]+"${DEST_ARGS[@]}"}

echo "analysis completed successfully"
