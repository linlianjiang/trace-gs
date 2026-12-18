#!/bin/bash
# TRACE-GS training on the DL3DV training scenes (configs/scenes_train.txt), one node with 4 GPUs (80 GB each), via torchrun.
#   S1  Stage 1 (role-predictor warm-up)            500 iterations   -> $RUNS/stage1
#   S2  Stage 2 (on-policy trajectory distillation)  2000 iterations -> $RUNS/stage2, deployable adapter:
#       $RUNS/stage2/ckpt/step_02000/lora_ema.safetensors
# AdamW, learning rate 1e-5 with linear warm-up, batch 2 per GPU, lambda_align = 1.
# Every run resumes from its latest checkpoint when re-launched; its configuration (batch, GPUs, sampler) must not change
# between resumes (the trainer asserts it).
# Usage: bash scripts/train.sh [S1|S2 ...]      (default: S1 S2)
set -euo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
[ -f "$REPO/env.sh" ] && source "$REPO/env.sh"
cd "$REPO"
RUNS=${TRACEGS_RUNS:-$REPO/work/runs}
NGPU=${NGPU:-4}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
KIND_W=0.15,0.75,0.10    # trajectory kinds: ellipse, seq + test, interp
SNAP_W=0.4,0.4,0.2       # on-policy snapshots: op07000, op17000, op27000
run() { torchrun --standalone --nproc_per_node=$NGPU "$@"; }

for phase in ${@:-S1 S2}; do
  case $phase in
    S1) run train/stage1.py --run_dir $RUNS/stage1 --iters 500 --b 2 --lr 1e-5 --lam_align 1.0 \
          --kind_w $KIND_W --snap_w $SNAP_W --ckpt_every 100 ;;
    S2) run train/stage2.py --run_dir $RUNS/stage2 --phi $RUNS/stage1/ckpt/step_00500/lora.safetensors \
          --iters 2000 --b 2 --lr 1e-5 --kind_w $KIND_W --snap_w $SNAP_W ;;
    *) echo "unknown phase $phase (S1 or S2)"; exit 1 ;;
  esac
done
