# Copy to env.sh (git-ignored) and edit; scripts/*.sh source it automatically.
#   cp env.example.sh env.sh
TRACEGS_REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)   # this repository, wherever the scripts are run from

# Frozen restoration backbone (unmodified clone) and its checkpoints
export GSFIXER_ROOT=$TRACEGS_REPO/third_party/backbone
export GSFIXER_CKPT=$GSFIXER_ROOT/checkpoints

# DL3DV scenes (training data and DL3DV-Benchmark evaluation)
export DL3DV_ROOT=/path/to/DL3DV                            # <hash>/nerfstudio/{images_4, colmap/sparse/0}
# Out-of-domain evaluation datasets
export MIP360_ROOT=/path/to/360_v2                          # <scene>/{images_4, sparse/0}
export NERFBUSTERS_ROOT=/path/to/nerfbusters-dataset        # <scene>/{images_4, colmap/sparse/0}

# Outputs
export TRACEGS_DATA=$TRACEGS_REPO/work/data      # per-scene 3DGS models, trajectories, reference photos
export TRACEGS_CACHE=$TRACEGS_REPO/work/cache    # training latents and conditioning features
export TRACEGS_RUNS=$TRACEGS_REPO/work/runs      # training runs

# Python environment (README, Installation)
# conda activate tracegs
