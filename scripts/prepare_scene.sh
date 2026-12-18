#!/bin/bash
# Build the training data of one DL3DV scene on one GPU (every step is skipped when its output exists, so re-running resumes):
#   1. fix_scene.py      shadow COLMAP model without the frames missing from images_4
#   2. gen_traj.py       sparse input views (K = 3/6/9) + GSFixer-style ellipse trajectories        -> traj_K{K}.json
#   3. on-policy states  GSFixer's restore-refine loop on the K sparse views with the frozen (bug-fixed) GSFixer restorer,
#                        3DGS snapshots at 7K / 17K / 27K = what the restorer sees at deployment rounds 1/2/3 -> gs_op/K{K}_*.ply
#   4. dense target      3DGS on every registered image of the scene, 30K iterations                 -> gs/dense_all_30000.ply
#   5. trajectories      gen_trajectories.py                                                          -> traj_v3_K{K}.json
#   6. latents           gen_clips.py: render Rd + the 3 on-policy snapshots along every trajectory, VAE-encode -> $TRACEGS_CACHE
#   7. shared features   build_shared.py: BLIP-2 caption -> T5, DINOv2 / VGGT reference tokens          -> $TRACEGS_CACHE
# Scene key: a DL3DV 64-hex hash from configs/scenes_train.txt.
# Usage: CUDA_VISIBLE_DEVICES=0 bash scripts/prepare_scene.sh <scene_key>
set -euo pipefail
H=$1
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
[ -f "$REPO/env.sh" ] && source "$REPO/env.sh"
eval "$(python -c "import sys; sys.path.insert(0, '$REPO'); from tracegs import paths as p; print(f'RECON={p.RECON} CK={p.GSFIXER_CKPT} DATA={p.DATA}')")"
OUT=$DATA/$H
mkdir -p "$OUT/logs" "$OUT/gs" "$OUT/gs_op"
WORK=${TRACEGS_TMP:-${SLURM_TMPDIR:-/tmp}}/tracegs_$H
export PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
log() { echo "[$(date +%T)] ${H:0:24} $*"; }
freeport() { python -c "import socket; s = socket.socket(); s.bind(('127.0.0.1', 0)); print(s.getsockname()[1])"; }
pyc() { python -c "import sys; sys.path.insert(0, '$REPO/datagen'); import common; print(common.$1('$H'))"; }

# 1-2. shadow model and sparse views / ellipse trajectories
python "$REPO/datagen/fix_scene.py" "$H" > "$OUT/logs/fix.log" 2>&1
[ -f "$OUT/traj_K9.json" ] || python "$REPO/datagen/gen_traj.py" "$H" > "$OUT/logs/traj.log" 2>&1
SD=$(pyc scene_dir); SRC=$(pyc source_dir)
log "sparse-view scene $SD, full scene $SRC"

# 3. on-policy sparse 3DGS states, one restore-refine run per K
for K in 3 6 9; do
  [ -f "$OUT/gs_op/K${K}_27000.ply" ] && continue
  rm -rf "$WORK/op_K$K"; mkdir -p "$WORK/op_K$K"
  log "on-policy run K=$K"
  python "$REPO/tools/restore_refine.py" --data_dir "$SD" -m "$WORK/op_K$K/m" \
    --blip_path "$CK/blip2-opt-2.7b" --dinov2_ckpt "$CK/dinov2-with-registers-large" --vggt_ckpt "$CK/VGGT-1B/model.pt" \
    --model_name "$CK/CogVideoX-5b-I2V" --transformer_path "$CK/GSFixer" \
    --outpaint_type sparse --depth_loss --sparse_view $K \
    --diffusion_resize_width 720 --diffusion_resize_height 480 --diffusion_crop_width 720 --diffusion_crop_height 480 \
    --iterations 27000 --test_iterations 27000 --save_iterations 7000 17000 27000 \
    --start_diffusion_iter 7000 --diffusion_until 30000 --diffusion_every 10000 \
    --opacity_reset_interval 3100 --repair --port $(freeport) --save_dir "$WORK/op_K$K/temp" > "$OUT/logs/op_K$K.log" 2>&1
  grep -q "uint8 conversion fixed" "$OUT/logs/op_K$K.log"
  # the run must have trained on exactly the sparse views the trajectories are anchored to
  python - "$OUT/traj_K$K.json" "$OUT/logs/op_K$K.log" <<'EOF'
import json, re, sys
vs = json.load(open(sys.argv[1]))["sparse_views"]
m = re.search(r"train indices \[([^\]]*)\]", open(sys.argv[2]).read())
assert m and [int(x) for x in re.findall(r"\d+", m.group(1))] == vs, (vs, m and m.group(1))
EOF
  for it in 7000 17000 27000; do
    cp "$WORK/op_K$K/m/point_cloud/iteration_$it/point_cloud.ply" "$OUT/gs_op/K${K}_$it.ply"
  done
  rm -rf "$WORK/op_K$K"
done

# 4. dense target model on every registered image (unmodified COLMAP model)
if [ ! -f "$OUT/gs/dense_all_30000.ply" ]; then
  log "dense-all 3DGS"
  rm -rf "$WORK/dense"
  (cd "$RECON" && python train.py --data_dir "$SRC" --outpaint_type sparse --depth_loss --opacity_reset_interval 3100 \
     -m "$WORK/dense" --sparse_view 0 --iterations 30000 --test_iterations 30000 --save_iterations 30000 --port $(freeport)) \
     > "$OUT/logs/train_dense_all.log" 2>&1
  cp "$WORK/dense/point_cloud/iteration_30000/point_cloud.ply" "$OUT/gs/dense_all_30000.ply"
  rm -rf "$WORK/dense"
fi

# 5. training trajectories
[ -e "$OUT/traj_v3_K9.json" ] || python "$REPO/datagen/gen_trajectories.py" "$H" > "$OUT/logs/traj_v3.log" 2>&1

# 6-7. latents and shared features
for K in 3 6 9; do
  log "latents K=$K"
  python "$REPO/datagen/gen_clips.py" "$H" --K $K > "$OUT/logs/latents_K$K.log" 2>&1
done
log "shared text / reference features"
python "$REPO/datagen/build_shared.py" --scenes "$H" > "$OUT/logs/shared.log" 2>&1
log "done"
