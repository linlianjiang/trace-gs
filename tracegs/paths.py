"""All filesystem locations, from environment variables (see env.example.sh).

GSFIXER_ROOT      clone of https://github.com/GVCLab/GSFixer (unmodified; default: third_party/backbone)
GSFIXER_CKPT      GSFixer checkpoints (CogVideoX-5b-I2V, GSFixer, blip2-opt-2.7b, dinov2-with-registers-large, VGGT-1B)
TRACEGS_DATA      per-scene data pool written by datagen/ (3DGS models, trajectories, reference photos)
TRACEGS_CACHE     training cache written by datagen/ (VAE latents, text / reference features, negative-prompt embedding)
DL3DV_ROOT        DL3DV scenes (<hash>/nerfstudio/{images_4, colmap/sparse/0})
"""
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _env(name, default):
    return os.path.abspath(os.path.expanduser(os.environ.get(name) or default))


GSFIXER_ROOT = _env("GSFIXER_ROOT", f"{REPO}/third_party/backbone")
GSFIXER_CKPT = _env("GSFIXER_CKPT", f"{GSFIXER_ROOT}/checkpoints")
RECON = f"{GSFIXER_ROOT}/Reconstruction"
RESTORATION = f"{GSFIXER_ROOT}/Restoration"

DATA = _env("TRACEGS_DATA", f"{REPO}/work/data")
CACHE = _env("TRACEGS_CACHE", f"{REPO}/work/cache")

DL3DV_ROOT = _env("DL3DV_ROOT", f"{REPO}/datasets/DL3DV")                 # <hash>/nerfstudio/{images_4,colmap/sparse/0}
