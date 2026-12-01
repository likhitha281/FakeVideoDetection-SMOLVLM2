#!/bin/bash

#SBATCH --job-name=df40-multitask
#SBATCH --account=class_cse598fall2026
#SBATCH --partition=public
#SBATCH --qos=class
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/lgeddam1/gemma_captioning/logs/df40_%j.out
#SBATCH --error=/scratch/lgeddam1/gemma_captioning/logs/df40_%j.err

set -euo pipefail

: "${SMOL_NUM_FRAMES:?Set SMOL_NUM_FRAMES to 4, 6, 8, or 12}"

case "$SMOL_NUM_FRAMES" in
    4|6|8|12) ;;
    *)
        echo "ERROR: SMOL_NUM_FRAMES must be 4, 6, 8, or 12"
        exit 1
        ;;
esac

export PATH=/scratch/lgeddam1/gemma_captioning/env/bin:$PATH
export HF_HOME=/scratch/lgeddam1/gemma_captioning/hf_cache
export HF_HUB_CACHE=/scratch/lgeddam1/gemma_captioning/hf_cache/hub
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mkdir -p /scratch/lgeddam1/gemma_captioning/logs
mkdir -p \
"/scratch/lgeddam1/gemma_captioning/evaluation/df40/deepfacelab/${SMOL_NUM_FRAMES}frames"

echo "======================================================================"
echo "DF40 ZERO-SHOT EXTERNAL GENERALIZATION"
echo "======================================================================"
echo "Dataset: DeepFaceLab"
echo "Frames:  ${SMOL_NUM_FRAMES}"
echo "Job ID:  ${SLURM_JOB_ID}"
echo "Node:    $(hostname)"
echo "Started: $(date)"
echo
echo "DF40 IS USED FOR INFERENCE ONLY."
echo "No training or fine-tuning is performed."
echo "======================================================================"

nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader

/scratch/lgeddam1/gemma_captioning/env/bin/python \
/scratch/lgeddam1/gemma_captioning/scripts/infer_df40_multitask.py

echo
echo "======================================================================"
echo "DF40 EVALUATION FINISHED"
echo "Frames: ${SMOL_NUM_FRAMES}"
echo "Finished: $(date)"
echo "======================================================================"
