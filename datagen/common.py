"""Shared settings and helpers for TRACE-GS paired-clip generation (paper Sec. 4.1 / supplement A).

Everything geometric (loader, undistortion, world normalisation, sparse-view rule, ellipse,
windows, bridges, reference rule, renderer) is GSFixer/Reconstruction's own code, imported here,
so the clips match GSFixer's deployment protocol.
"""
import hashlib
import os
import sys
from fractions import Fraction

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tracegs import paths  # noqa: E402

RECON = paths.RECON
DATA = paths.DL3DV_ROOT             # DL3DV scenes, keyed by their 64-hex hash: <hash>/nerfstudio/{images_4,colmap/sparse/0}
OUT = paths.DATA
SHADOW = f"{OUT}/_shadow"           # COLMAP models with images missing from images_4 removed
SRC = f"{OUT}/_src"                 # optional local working copy of images_4 + colmap/sparse/0 (stage_dl3dv.py)

KS = (3, 6, 9)                      # sparse input views
SPARSE_ITERS = (7000, 17000)        # Rs snapshots (= GSFixer repair calls 1 and 2)
DENSE_ITER = 30000                  # Rd
TEST_EVERY = 8                      # GSFixer default (arguments/__init__.py)
NF, H, W = 49, 480, 720             # clip length and restorer resolution
N_ELLIPSE = 4                       # ellipses per K, round index r = e % 3 as in GSFixer's 3 repairs
N_KEEP = 25                         # trajectories kept per K: 25 x 3 K x 2 snapshots = 150 clips
STREAMS = tuple([f"rs{i:05d}" for i in SPARSE_ITERS] + [f"rd{DENSE_ITER:05d}"])


def enter_recon():
    if RECON not in sys.path:
        sys.path.insert(0, RECON)
    os.chdir(RECON)


def source_dir(h):
    """Unmodified DL3DV scene: the staged copy in OUT/_src if complete, else the dataset root."""
    return f"{SRC}/{h}/nerfstudio" if os.path.exists(f"{SRC}/{h}/STAGED") else f"{DATA}/{h}/nerfstudio"


def colmap_dir(d):
    """Where GSFixer's Parser looks for the COLMAP model (colmap/sparse/0 first, then sparse/0)."""
    return f"{d}/colmap/sparse/0" if os.path.isdir(f"{d}/colmap/sparse/0") else f"{d}/sparse/0"


def scene_dir(h):
    shadow = f"{SHADOW}/{h}/nerfstudio"
    return shadow if os.path.isdir(shadow) else source_dir(h)


def sparse_indices(n_images, k, test_every=TEST_EVERY):
    """GSFixer's fallback split (datasets/colmap_debug.py Dataset, no train_test_split_K.json)."""
    train = [i for i in range(n_images) if i % test_every != 0]
    return [train[round(x)] for x in np.linspace(0, len(train) - 1, k)]


def seed_for(*key):
    return int(hashlib.md5("|".join(map(str, key)).encode()).hexdigest()[:8], 16)


def undistorted_camera(parser):
    """Intrinsics and size of the undistorted, ROI-cropped training images (what GSFixer renders at)."""
    cams = set(parser.camera_ids)
    assert len(cams) == 1, f"expected one camera, got {cams}"
    cam = cams.pop()
    K = parser.Ks_dict[cam].copy()
    if len(parser.params_dict[cam]) > 0:
        _, _, w, h = parser.roi_undist_dict[cam]
    else:
        w, h = parser.imsize_dict[cam]
    return K, int(w), int(h)


class Pipe:  # gaussian_renderer.render reads these flags only
    convert_SHs_python = False
    compute_cov3D_python = False
    debug = False
    antialiasing = False
    depth_ratio = 0.0


def write_mkv(path, streams):
    """Lossless (ffv1, bgr0) multi-stream video. streams: {name: uint8 array [N, H, W, 3]}."""
    import av
    tmp = path + ".tmp.mkv"
    c = av.open(tmp, "w")
    out = []
    for name, arr in streams.items():
        s = c.add_stream("ffv1", rate=10)
        s.width, s.height, s.pix_fmt = arr.shape[2], arr.shape[1], "bgr0"
        s.time_base = Fraction(1, 10)
        s.metadata["title"] = name
        out.append((s, arr))
    for s, arr in out:
        for i, f in enumerate(arr):
            fr = av.VideoFrame.from_ndarray(np.ascontiguousarray(f), format="rgb24").reformat(format="bgr0")
            fr.pts = i
            for pk in s.encode(fr):
                c.mux(pk)
    for s, _ in out:
        for pk in s.encode():
            c.mux(pk)
    c.close()
    os.replace(tmp, path)


def read_mkv(path, names=None):
    """Returns {stream title: uint8 array [N, H, W, 3]}."""
    import av
    res = {}
    with av.open(path) as c:
        titles = [s.metadata.get("title") for s in c.streams.video]
    for i, t in enumerate(titles):
        if names is not None and t not in names:
            continue
        with av.open(path) as c:
            res[t] = np.stack([f.to_ndarray(format="rgb24") for f in c.decode(c.streams.video[i])])
    return res
