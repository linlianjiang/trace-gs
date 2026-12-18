#!/bin/bash
# Evaluate every scene of a dataset at 3 / 6 / 9 input views with scripts/eval_scene.sh, one scene per GPU in parallel.
# Each (scene, views) is an independent run; finished runs (results.json present) are skipped, so re-running resumes.
# Scenes = the sub-directories of <dataset dir>, or the names in [scene list] (e.g. configs/scenes_dl3dv_benchmark.txt).
# A scene directory with a nerfstudio/ sub-directory (DL3DV layout) is evaluated on nerfstudio/.
# Output: <out dir>/<scene>/<views>v/model/results.json; average with: python tools/summarize.py <out dir>
# Usage: CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/eval_dataset.sh <lora_ema.safetensors|none> <dataset dir> <out dir> [scene list]
set -uo pipefail
LORA=$1; ROOT=$(cd "$2" && pwd); OUT=$3; LIST=${4:-}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
NVIEWS=${NVIEWS:-"3 6 9"}
mkdir -p "$OUT"

if [ -n "$LIST" ]; then
  mapfile -t SCENES < <(sed 's/#.*//' "$LIST" | awk 'NF {print $1}')
else
  mapfile -t SCENES < <(find "$ROOT" -mindepth 1 -maxdepth 1 -type d -printf '%f\n' | sort)
fi
TASKS=()
for nv in $NVIEWS; do for s in "${SCENES[@]}"; do TASKS+=("$s $nv"); done; done
IFS=, read -ra GPUS <<< "${CUDA_VISIBLE_DEVICES:-0}"
echo "[eval_dataset] ${#SCENES[@]} scenes x views {$NVIEWS} = ${#TASKS[@]} runs on GPUs ${GPUS[*]}"

worker() {  # $1 = index of this worker, $2 = its GPU
  local i s nv d o
  for ((i = $1; i < ${#TASKS[@]}; i += ${#GPUS[@]})); do
    read -r s nv <<< "${TASKS[$i]}"
    d=$ROOT/$s; [ -d "$d/nerfstudio" ] && d=$d/nerfstudio
    o=$OUT/$s/${nv}v
    [ -f "$o/model/results.json" ] && continue
    mkdir -p "$OUT/$s"
    echo "[$(date +%T)] gpu $2: $s, $nv views"
    if ! CUDA_VISIBLE_DEVICES=$2 bash "$REPO/scripts/eval_scene.sh" "$LORA" "$d" "$nv" "$o" > /dev/null 2> "$o.err"; then
      echo "[$(date +%T)] gpu $2: $s, $nv views FAILED (see $o.err and $o/*.log)"
    else
      rm -f "$o.err"
    fi
  done
}
for g in "${!GPUS[@]}"; do worker "$g" "${GPUS[$g]}" & done
wait
python "$REPO/tools/summarize.py" "$OUT"
