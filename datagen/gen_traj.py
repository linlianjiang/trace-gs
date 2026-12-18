"""Shared target trajectories for one scene: GSFixer's repair-time clip construction, made deterministic.

Per K: N_ELLIPSE ellipses (generate_360_degree_poses with round index r = e % 3 and a seeded z_phase),
each cut into GSFixer's 7 overlapping 17-pose windows; every window becomes a 49-frame clip
  [16-pose bridge from ref0] + [17 ellipse poses] + [16-pose bridge to ref1]
with ref0/ref1 = the sparse input view nearest to the first/last ellipse pose (get_ref_views, k=1).
N_KEEP of the resulting windows are kept with a per-scene seed. Poses are in GSFixer's normalized
world frame, which is computed from all cameras, so sparse and dense 3DGS share it.

Usage: python gen_traj.py <hash> [--out OUT]   (CPU is enough)
"""
import argparse
import json
import os
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

C.enter_recon()
from datasets.colmap_debug import Parser  # noqa: E402
from gsfixer.extrapolation.outpaint.base import OutpaintBase  # noqa: E402
from gsfixer.extrapolation.outpaint.sample_utils import generate_ellipse_path  # noqa: E402
from gsfixer.extrapolation.outpaint.sparse import interp_traj  # noqa: E402

N_ELL_POSES = 85  # generate_360_degree_poses


def nearest_ref(c2w_vs, q):
    """OutpaintSparse.get_ref_views(k=1) for a single query pose q (c2w)."""
    mf = q[:3, 2] / np.linalg.norm(q[:3, 2])
    score = np.linalg.norm(c2w_vs[:, :3, 3] - q[:3, 3], axis=1) + 0.5 * (1 - c2w_vs[:, :3, 2] @ mf)
    return int(np.argmin(score))


def ellipse(c2w_vs, r, seed):
    np.random.seed(seed)  # generate_ellipse_path also draws from the global RNG
    z_var = max(1.5 - 0.20 * r, 0.5)
    z_phase = float(np.random.random())
    p = generate_ellipse_path(c2w_vs[:, :3], N_ELL_POSES, z_variation=z_var, z_phase=z_phase, scale=r)
    hom = np.zeros((len(p), 1, 4))
    hom[:, 0, 3] = 1
    return np.concatenate([p, hom], axis=1), z_var, z_phase


def make(h):
    parser = Parser(data_dir=C.scene_dir(h), factor=4, normalize=True, test_every=C.TEST_EVERY)
    names = list(parser.image_names)
    assert names == sorted(names)
    K, w, hgt = C.undistorted_camera(parser)
    starts, _ = OutpaintBase.generate_overlapping_indices(SimpleNamespace(args=SimpleNamespace(num_frames=C.NF)), N_ELL_POSES)
    win = (C.NF // 3) + 1  # 17
    out = {}
    for k in C.KS:
        vs = C.sparse_indices(len(names), k)
        c2w_vs = parser.camtoworlds[vs]
        cands = []
        for e in range(C.N_ELLIPSE):
            r = e % 3
            ell, z_var, z_phase = ellipse(c2w_vs, r, C.seed_for(h, k, "ellipse", e))
            for s in starts:
                t = min(s + win, len(ell))
                i0, i1 = nearest_ref(c2w_vs, ell[s]), nearest_ref(c2w_vs, ell[t - 1])
                b0 = interp_traj(np.stack([c2w_vs[i0], ell[s]]), n_inserts=win - 1)
                b1 = interp_traj(np.stack([ell[t - 1], c2w_vs[i1]]), n_inserts=win - 1)
                poses = np.concatenate([b0, ell[s:t], b1], axis=0)
                assert poses.shape == (C.NF, 4, 4), poses.shape
                cands.append(dict(ellipse=e, round=r, z_variation=z_var, z_phase=z_phase, window=[int(s), int(t)],
                                  ref=[vs[i0], vs[i1]], ref_names=[names[vs[i0]], names[vs[i1]]],
                                  same_ref=bool(i0 == i1), c2w=poses.tolist()))
        rng = np.random.default_rng(C.seed_for(h, k, "keep"))
        keep = sorted(rng.choice(len(cands), size=C.N_KEEP, replace=False).tolist())
        trajs = [dict(id=j, **cands[i]) for j, i in enumerate(keep)]
        out[k] = dict(scene=h, K=k, sparse_views=vs, sparse_names=[names[i] for i in vs], n_images=len(names),
                      test_every=C.TEST_EVERY, intrinsics=K.tolist(), width=w, height=hgt,
                      out_hw=[C.H, C.W], n_candidates=len(cands), kept=keep, trajectories=trajs)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("--out", default=None, help="scene output dir (default OUT/<hash>)")
    a = ap.parse_args()
    od = a.out or f"{C.OUT}/{a.scene}"
    os.makedirs(od, exist_ok=True)
    for k, d in make(a.scene).items():
        tmp = f"{od}/traj_K{k}.json.tmp"
        json.dump(d, open(tmp, "w"))
        os.replace(tmp, f"{od}/traj_K{k}.json")
        n_same = sum(t["same_ref"] for t in d["trajectories"])
        print(f"{a.scene[:10]} K={k}: views {d['sparse_views']} -> {len(d['trajectories'])}/{d['n_candidates']} "
              f"trajectories, same_ref {n_same}, render {d['width']}x{d['height']}", flush=True)


if __name__ == "__main__":
    main()
