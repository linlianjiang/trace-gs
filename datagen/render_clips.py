"""Render the shared trajectories of one scene with the sparse (7K, 17K) and dense (30K) 3DGS.

For every K and trajectory, writes clips/K{K}_t{id:02d}.mkv with three lossless streams
rs07000 / rs17000 / rd30000, each [49, 480, 720, 3] uint8. Frames are GSFixer's renderer at the
undistorted training resolution, resized with bilinear F.interpolate (align_corners=False) to 480x720
exactly as OutpaintBase.get_render_results does. Frames 0 and 48 are kept as rendered; the two reference
photos are stored once per scene in refs/<name>.png (raw images_4, bilinear to 480x720, as get_ref_views +
OutpaintSparse.run do) and replace frames 0/48 at load time.

Usage: python render_clips.py <hash> --gs <dir with K{K}_{iter}.ply and dense_30000.ply> [--out OUT]
"""
import argparse
import json
import os
import sys
import time

import imageio
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

C.enter_recon()
from datasets.colmap_debug import Parser  # noqa: E402
from gaussian_renderer import GaussianModel, render  # noqa: E402
from utils.camera_utils import CameraInfo, SampleCamera  # noqa: E402


def to_u8(x):  # [N, 3, H, W] float in [0, 1] -> [N, H, W, 3] uint8
    return (x.clamp(0, 1) * 255 + 0.5).floor().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()


def load(path):
    g = GaussianModel(3)
    g.load_ply(path)
    return g


@torch.no_grad()
def render_path(g, c2ws, K, w, h, bg):
    out = []
    for j, c2w in enumerate(c2ws):
        cam = SampleCamera(CameraInfo(uid=j, colmapid=None, K=K, w2c=np.linalg.inv(c2w), image_name=None,
                                      image_path=None, width=w, height=h))
        out.append(render(cam, g, C.Pipe(), bg)["render"])
    x = torch.stack(out)
    return F.interpolate(x, size=(C.H, C.W), mode="bilinear", align_corners=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("--gs", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    od = a.out or f"{C.OUT}/{a.scene}"
    os.makedirs(f"{od}/clips", exist_ok=True)
    os.makedirs(f"{od}/refs", exist_ok=True)
    bg = torch.zeros(3, device="cuda")
    parser = Parser(data_dir=C.scene_dir(a.scene), factor=4, normalize=True, test_every=C.TEST_EVERY)
    names = list(parser.image_names)
    t0 = time.time()
    dense = load(f"{a.gs}/dense_{C.DENSE_ITER}.ply")
    refs = set()
    for k in C.KS:
        tr = json.load(open(f"{od}/traj_K{k}.json"))
        K = np.array(tr["intrinsics"])
        models = {f"rs{i:05d}": load(f"{a.gs}/K{k}_{i}.ply") for i in C.SPARSE_ITERS}
        models[f"rd{C.DENSE_ITER:05d}"] = dense
        for t in tr["trajectories"]:
            dst = f"{od}/clips/K{k}_t{t['id']:02d}.mkv"
            refs.update(t["ref_names"])
            if os.path.exists(dst):
                continue
            c2ws = np.array(t["c2w"])
            C.write_mkv(dst, {s: to_u8(render_path(models[s], c2ws, K, tr["width"], tr["height"], bg)) for s in C.STREAMS})
        del models
        torch.cuda.empty_cache()
        print(f"{a.scene[:10]} K={k}: {len(tr['trajectories'])} clips rendered ({time.time() - t0:.0f}s)", flush=True)
    for n in sorted(refs):
        img = imageio.imread(parser.image_paths[names.index(n)])[..., :3]
        x = torch.from_numpy(img).float().permute(2, 0, 1)[None] / 255.0
        Image.fromarray(to_u8(F.interpolate(x, size=(C.H, C.W), mode="bilinear"))[0]).save(f"{od}/refs/{n}")
    print(f"{a.scene[:10]}: {len(refs)} reference images, total {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
