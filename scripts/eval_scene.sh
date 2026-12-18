#!/bin/bash
# GSFixer's sparse-view evaluation of one scene with the TRACE-GS restorer (or plain GSFixer with lora = none), one GPU:
#   train.py 30K iterations with GSFixer repairs at 7K / 17K / 27K  ->  render.py  ->  metrics.py (PSNR / SSIM / LPIPS)
# The restorer is GSFixer with its reference-image uint8 bug fixed (tools/restore_refine.py) plus, unless lora = none, the
# TRACE-GS student LoRA. Test views = every 8th image (GSFixer's default split); K training views spread over the rest.
#   Mip-NeRF 360:  <scene dir> = $MIP360_ROOT/<scene>
#   Nerfbusters:   <scene dir> = $NERFBUSTERS_ROOT/<scene> (images_4 must hold every registered image, both captures)
# Usage: CUDA_VISIBLE_DEVICES=0 bash scripts/eval_scene.sh <lora_ema.safetensors|none> <scene dir> <n_views 3|6|9> <out dir>
set -euo pipefail
LORA=$1; SD=$(cd "$2" && pwd); NV=$3; OUTD=$4
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
[ -f "$REPO/env.sh" ] && source "$REPO/env.sh"
eval "$(python -c "import sys; sys.path.insert(0, '$REPO'); from tracegs import paths as p; print(f'RECON={p.RECON} CK={p.GSFIXER_CKPT}')")"
mkdir -p "$OUTD"; OUTD=$(cd "$OUTD" && pwd)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if [ "$LORA" = none ]; then unset TRACEGS_LORA; else export TRACEGS_LORA=$(cd "$(dirname "$LORA")" && pwd)/$(basename "$LORA"); fi
PORT=$(python -c "import socket; s = socket.socket(); s.bind(('127.0.0.1', 0)); print(s.getsockname()[1])")
python "$REPO/tools/restore_refine.py" --data_dir "$SD" -m "$OUTD/model" \
  --blip_path "$CK/blip2-opt-2.7b" --dinov2_ckpt "$CK/dinov2-with-registers-large" --vggt_ckpt "$CK/VGGT-1B/model.pt" \
  --model_name "$CK/CogVideoX-5b-I2V" --transformer_path "$CK/GSFixer" \
  --outpaint_type sparse --depth_loss --sparse_view "$NV" \
  --diffusion_resize_width 720 --diffusion_resize_height 480 --diffusion_crop_width 720 --diffusion_crop_height 480 \
  --iterations 30_000 --test_iterations 30_000 --start_diffusion_iter 7000 --diffusion_until 30000 --diffusion_every 10000 \
  --opacity_reset_interval 3100 --repair --port "$PORT" --save_dir "$OUTD/temp" > "$OUTD/train.log" 2>&1
grep -q "uint8 conversion fixed" "$OUTD/train.log"
[ "$LORA" = none ] || grep -q "TRACE-GS LoRA loaded" "$OUTD/train.log"
cd "$RECON"
python render.py -m "$OUTD/model" --data_dir "$SD" > "$OUTD/render.log" 2>&1
python metrics.py -m "$OUTD/model" > "$OUTD/metrics.log" 2>&1
grep -E "SSIM|PSNR|LPIPS" "$OUTD/metrics.log" | tail -3
