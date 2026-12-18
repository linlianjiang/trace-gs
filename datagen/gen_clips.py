"""Render every training trajectory of one (DL3DV scene, K) and store its VAE latents directly (no clip files).

Streams per trajectory (49 frames, GSFixer renderer at the undistorted training resolution, bilinear to 480x720, frames 0/48
replaced by the reference photos, exactly as v1's render_clips.py + build_cache.py):
  rd30000   dense-view 3DGS (gs/dense_all_30000.ply, trained on all views of the scene), poses mapped by dense_from_sparse
  op07000 / op17000 / op27000   on-policy sparse snapshots gs_op/K{K}_{iter}.ply (v1, unchanged)
-> CACHE/<scene>/K{K}_t{id:03d}.lat.safetensors {lat_rd30000, lat_op07000, lat_op17000, lat_op27000}, each [13,16,60,90] bf16.
Every PREVIEW_EVERY-th trajectory also gets a lossless preview CACHE/<scene>/preview/K{K}_t{id:03d}.mkv.
Reference photos missing from <scene>/refs are written (same recipe as render_clips.py).
Usage: python datagen/gen_clips.py <scene> --K K [--rank r --world n]      (one GPU; existing outputs are skipped)
Trajectory files: <scene>/traj_v3_K{K}.json (datagen/gen_trajectories.py).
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

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C  # noqa: E402
from render_clips import load, render_path, to_u8  # noqa: E402  (enters RECON)
from datasets.colmap_debug import Parser  # noqa: E402
from datasets.normalize import transform_cameras  # noqa: E402

from tracegs import core as T  # noqa: E402  (repo root is on sys.path via common)
from safetensors.torch import save_file  # noqa: E402

CACHE2 = T.CACHE
OP_ITERS = (7000, 17000, 27000)
TRAJ = os.environ.get("TRACEGS_TRAJ", "traj_v3")
PREVIEW_EVERY = 50


def ensure_refs(h, names_needed):
    od = f"{C.OUT}/{h}/refs"
    missing = [n for n in sorted(names_needed) if not os.path.exists(f"{od}/{n}")]
    if not missing:
        return
    os.makedirs(od, exist_ok=True)
    parser = Parser(data_dir=C.scene_dir(h), factor=4, normalize=True, test_every=C.TEST_EVERY)
    names = list(parser.image_names)
    for n in missing:
        img = imageio.imread(parser.image_paths[names.index(n)])[..., :3]
        x = torch.from_numpy(img).float().permute(2, 0, 1)[None] / 255.0
        tmp = f"{od}/.{os.getpid()}_{n}"
        Image.fromarray(to_u8(F.interpolate(x, size=(C.H, C.W), mode="bilinear"))[0]).save(tmp, format="PNG")
        os.replace(tmp, f"{od}/{n}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("--K", type=int, required=True)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first N trajectories of this shard")
    ap.add_argument("--dense_ply", default=None, help="smoke test only: another dense model")
    a = ap.parse_args()
    h, k = a.scene, a.K
    od, cd = f"{C.OUT}/{h}", f"{CACHE2}/{h}"
    os.makedirs(f"{cd}/preview", exist_ok=True)
    tr = json.load(open(f"{od}/{TRAJ}_K{k}.json"))
    todo = [t for t in tr["trajectories"][a.rank::a.world]
            if not os.path.exists(f"{cd}/K{k}_t{t['id']:03d}.lat.safetensors")]
    if a.limit:
        todo = todo[:a.limit]
    if not todo:
        print(f"{h} K={k} shard {a.rank}/{a.world}: nothing to do", flush=True)
        return
    ensure_refs(h, {n for t in tr["trajectories"] for n in t["ref_names"]})
    K = np.array(tr["intrinsics"])
    S = np.array(tr["dense_from_sparse"])
    w, hh = tr["width"], tr["height"]
    bg = torch.zeros(3, device="cuda")
    dense = load(a.dense_ply or f"{od}/gs/dense_all_{C.DENSE_ITER}.ply")
    ops = {f"op{i:05d}": load(f"{od}/gs_op/K{k}_{i}.ply") for i in OP_ITERS}
    enc = T.Encoders(text=False, refs=False)
    refs = {}
    t0, n = time.time(), 0
    for t in todo:
        dst = f"{cd}/K{k}_t{t['id']:03d}.lat.safetensors"
        if os.path.exists(dst):
            continue
        c2ws = np.array(t["c2w"])
        fr = {f"rd{C.DENSE_ITER:05d}": to_u8(render_path(dense, transform_cameras(S, c2ws.copy()), K, w, hh, bg))}
        for s, g in ops.items():
            fr[s] = to_u8(render_path(g, c2ws, K, w, hh, bg))
        for rn in t["ref_names"]:
            if rn not in refs:
                refs[rn] = imageio.imread(f"{od}/refs/{rn}")[..., :3]
        r0, r1 = (refs[x] for x in t["ref_names"])
        out = {}
        for s, x in fr.items():
            x[0], x[-1] = r0, r1
            out[f"lat_{s}"] = enc.encode_video(x).cpu().contiguous()
        save_file(out, dst + f".tmp{os.getpid()}",
                  metadata={"scene": h, "K": str(k), "id": str(t["id"]), "kind": t["kind"], "ref0": t["ref_names"][0],
                            "ref1": t["ref_names"][1]})
        os.replace(dst + f".tmp{os.getpid()}", dst)
        if t["id"] % PREVIEW_EVERY == 0:
            C.write_mkv(f"{cd}/preview/K{k}_t{t['id']:03d}.mkv", fr)
        n += 1
        if n % 10 == 0:
            print(f"{h} K={k} shard {a.rank}/{a.world}: {n}/{len(todo)} ({(time.time() - t0) / n:.1f} s/traj, "
                  f"gpu {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB)", flush=True)
    print(f"{h} K={k} shard {a.rank}/{a.world}: CLIPS_V2_DONE {n} new in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
