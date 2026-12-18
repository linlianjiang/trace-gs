"""Training trajectories of one DL3DV scene (paper Sec. 4.1): for K = 3/6/9, 49-frame trajectories with the restorer's
deployment structure
  [16-pose bridge from ref0] + [17 middle poses] + [16-pose bridge to ref1],  ref = nearest sparse input view,
and four kinds of middle section:
  ellipse  the 25 trajectories of traj_K{K}.json (gen_traj.py), ids 0..24 unchanged, plus all 7 windows of 11 more ellipses
           (deployment-like paths with fresh z_phases) appended last
  seq      17 consecutive real cameras of the capture with stride 1/2/3 (exact captured poses)
  test     spline through 5 (or 3) consecutive held-out cameras (every 8th image), which sit on frames 16,20,..,32 (16,24,32)
  interp   path between two real cameras >= MIN_SPATIAL_MULT x median spacing apart, 30 % through a third camera near
           the midpoint
Real cameras = every image of the unmodified COLMAP model. Poses are stored in the SPARSE world frame (the frame of
gs_op/K*.ply); the dense model lives in the full model's normalised frame, and "dense_from_sparse" (4x4 similarity, apply
with datasets.normalize.transform_cameras) maps poses into it (identity when no shadow model was needed).
Output: <scene>/traj_v3_K{K}.json.   Usage: python datagen/gen_trajectories.py <hash> [<hash> ...]   (CPU)
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

C.enter_recon()
from datasets.colmap_debug import Parser  # noqa: E402
from datasets.normalize import transform_cameras  # noqa: E402
from gsfixer.extrapolation.outpaint.sparse import interp_traj  # noqa: E402

N_TOTAL = 200
N_SEQ_MAX = 100
N_TEST = 40
N_ELL_EXTRA = 11
WIN = 17
MIN_SPATIAL_MULT = 5.0
WAYPOINT3_PROB = 0.3


def nearest_ref(c2w_vs, q):  # = gen_traj.nearest_ref (OutpaintSparse.get_ref_views, k=1)
    mf = q[:3, 2] / np.linalg.norm(q[:3, 2])
    score = np.linalg.norm(c2w_vs[:, :3, 3] - q[:3, 3], axis=1) + 0.5 * (1 - c2w_vs[:, :3, 2] @ mf)
    return int(np.argmin(score))


def bridge(a, b, n):
    """interp_traj([a, b], n) as in v1/GSFixer: n - 1 poses from a towards b, then b. a == b (path starts on its
    reference view) -> n copies."""
    if np.abs(a - b).max() < 1e-6:
        return np.repeat(hom(a[None]), n, axis=0)
    try:
        return hom(interp_traj(np.stack([a, b]), n_inserts=n))[:n]
    except ValueError:  # splprep rejects near-duplicate keyframes
        w = np.linspace(0, 1, n - 1, endpoint=False)[:, None]
        out = np.repeat(hom(a[None]), n, axis=0)
        out[:n - 1, :3, 3] = (1 - w) * a[:3, 3] + w * b[:3, 3]
        out[-1] = hom(b[None])[0]
        return out


def hom(p):  # [N, 3|4, 4] -> [N, 4, 4]
    p = np.asarray(p, dtype=np.float64)
    if p.shape[1] == 4:
        return p
    b = np.zeros((len(p), 1, 4))
    b[:, 0, 3] = 1
    return np.concatenate([p, b], axis=1)


def sequences(names, h):
    """Capture sequences as lists of indices into the full model's (sorted) image list, and the held-out views."""
    idx = list(range(len(names)))
    return [idx], set(idx[::C.TEST_EVERY])


def make(h):
    ps = Parser(data_dir=C.scene_dir(h), factor=4, normalize=True, test_every=C.TEST_EVERY)      # sparse frame (v1)
    same = os.path.realpath(C.scene_dir(h)) == os.path.realpath(C.source_dir(h))
    pf = ps if same else Parser(data_dir=C.source_dir(h), factor=4, normalize=True, test_every=C.TEST_EVERY)
    names_s, names_f = list(ps.image_names), list(pf.image_names)
    assert names_f == sorted(names_f) and set(names_s) <= set(names_f)
    S = pf.transform @ np.linalg.inv(ps.transform)                    # sparse frame -> dense(full) frame
    Sinv = np.linalg.inv(S)
    # check on the shared cameras, then express every real camera in the sparse frame
    chk = transform_cameras(S, ps.camtoworlds.copy())
    ref = pf.camtoworlds[[names_f.index(n) for n in names_s]]
    err = float(np.abs(chk - ref).max())
    assert err < 1e-3, f"{h}: frame mapping error {err}"
    real = transform_cameras(Sinv, pf.camtoworlds.copy())             # [Nf, 4, 4] sparse frame
    seqs, test = sequences(names_f, h)
    pos = real[:, :3, 3]
    d = np.linalg.norm(pos[:, None] - pos[None], axis=-1)
    np.fill_diagonal(d, np.inf)
    min_dist = MIN_SPATIAL_MULT * float(np.median(d.min(1)))
    np.fill_diagonal(d, 0)

    # seq candidates (shared by all K): (stride, [17 camera indices])
    seq_c = []
    for sq in seqs:
        for stride, step in ((1, 4), (2, 6), (3, 8)):
            span = (WIN - 1) * stride + 1
            if len(sq) < span:
                continue
            starts = list(range(0, len(sq) - span + 1, step))
            if starts[-1] != len(sq) - span:
                starts.append(len(sq) - span)
            seq_c += [(stride, [sq[s + j * stride] for j in range(WIN)]) for s in starts]
    covered = set(i for st, c in seq_c if st == 1 for i in c)
    assert test <= covered or any(len(sq) < WIN for sq in seqs), f"{h}: test views not covered"

    out = {}
    for k in C.KS:
        v1 = json.load(open(f"{C.OUT}/{h}/traj_K{k}.json"))
        vs = v1["sparse_views"]
        assert [names_s[i] for i in vs] == v1["sparse_names"]
        c2w_vs = ps.camtoworlds[vs]
        rng = np.random.default_rng(C.seed_for(h, k, "v2"))

        def wrap(mid, **meta):
            mid = hom(mid)
            assert mid.shape == (WIN, 4, 4), mid.shape
            i0, i1 = nearest_ref(c2w_vs, mid[0]), nearest_ref(c2w_vs, mid[-1])
            b0 = bridge(c2w_vs[i0], mid[0], WIN - 1)
            b1 = bridge(mid[-1], c2w_vs[i1], WIN - 1)
            poses = np.concatenate([b0, mid, b1], axis=0)
            assert poses.shape == (C.NF, 4, 4) and np.isfinite(poses).all(), poses.shape
            return dict(ref=[vs[i0], vs[i1]], ref_names=[names_s[vs[i0]], names_s[vs[i1]]], same_ref=bool(i0 == i1),
                        c2w=poses.tolist(), **meta)

        trajs = [dict(t, kind="ellipse") for t in v1["trajectories"]]
        assert [t["id"] for t in trajs] == list(range(len(trajs)))
        # seq: all stride-1 windows first (test coverage), then a seeded subset of the wider strides
        s1 = [c for c in seq_c if c[0] == 1]
        rest = [c for c in seq_c if c[0] != 1]
        if len(s1) > N_SEQ_MAX:
            s1 = [s1[i] for i in np.round(np.linspace(0, len(s1) - 1, N_SEQ_MAX)).astype(int)]
        n_rest = max(0, min(len(rest), N_SEQ_MAX - len(s1)))
        rest = [rest[i] for i in sorted(rng.choice(len(rest), size=n_rest, replace=False).tolist())] if n_rest else []
        for stride, cams in s1 + rest:
            trajs.append(wrap(real[cams], kind="seq", stride=stride, cams=cams, cam_names=[names_f[i] for i in cams],
                              n_test=int(sum(i in test for i in cams))))
        # interp: fill up to N_TOTAL
        seen, tries = set(), 0
        while len(trajs) < N_TOTAL:
            tries += 1
            a = int(rng.integers(len(real)))
            far = np.where(d[a] >= min_dist)[0]
            if len(far) == 0:
                continue
            b = int(rng.choice(far))
            if frozenset((a, b)) in seen and tries < 20 * N_TOTAL:
                continue
            seen.add(frozenset((a, b)))
            try:
                if rng.random() < WAYPOINT3_PROB:
                    m = int(np.argmin(np.linalg.norm(pos - (pos[a] + pos[b]) / 2, axis=1)
                                      + 1e9 * np.isin(np.arange(len(pos)), [a, b])))
                    mid = hom(interp_traj(real[[a, m, b]], n_inserts=(WIN + 1) // 2))   # 2 x 8 + 1
                    cams = [a, m, b]
                else:
                    mid = hom(interp_traj(real[[a, b]], n_inserts=WIN))              # 16 + 1
                    cams = [a, b]
            except ValueError:
                continue
            if not np.isfinite(mid).all():
                continue
            trajs.append(wrap(mid, kind="interp", cams=cams, cam_names=[names_f[i] for i in cams]))
        assert len(trajs) == N_TOTAL
        # test (ids N_TOTAL..): spline through 5 (or 3) consecutive held-out cameras (each 8th image)
        tc = []
        tl = sorted(test)
        tc += [("p5", tl[i:i + 5]) for i in range(len(tl) - 4)]
        tc += [("p3", tl[i:i + 3]) for i in range(len(tl) - 2)]
        if len(tc) > N_TEST:
            tc = [tc[i] for i in np.round(np.linspace(0, len(tc) - 1, N_TEST)).astype(int)]
        for mode, cams in tc:
            try:
                mid = real[cams] if mode == "exact" else hom(interp_traj(real[cams], n_inserts=5 if mode == "p5" else 9))
            except ValueError:
                continue
            if mid.shape != (WIN, 4, 4) or not np.isfinite(mid).all():
                continue
            trajs.append(wrap(mid, kind="test", mode=mode, cams=cams, cam_names=[names_f[i] for i in cams], n_test=len(cams)))
        # extra ellipses (appended last so earlier ids stay): deployment-like paths = all 7 windows of N_ELL_EXTRA new
        # ellipses with new z_phases (a fresh z_phase is drawn at deployment), rounds 0/1/2 about 5/5/1
        from types import SimpleNamespace
        from gen_traj import ellipse, N_ELL_POSES
        from gsfixer.extrapolation.outpaint.base import OutpaintBase
        starts, _ = OutpaintBase.generate_overlapping_indices(SimpleNamespace(args=SimpleNamespace(num_frames=C.NF)), N_ELL_POSES)
        for j, r in enumerate((0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 2)[:N_ELL_EXTRA]):
            e = C.N_ELLIPSE + j
            ell, z_var, z_phase = ellipse(c2w_vs, r, C.seed_for(h, k, "ellipse", e))
            for s0 in starts:
                t1 = min(s0 + WIN, len(ell))
                if t1 - s0 != WIN:
                    continue
                trajs.append(wrap(ell[s0:t1], kind="ellipse", extra=True, ellipse=e, round=r, z_variation=z_var,
                                  z_phase=z_phase, window=[int(s0), int(t1)]))
        for j, t in enumerate(trajs):
            t["id"] = j
        out[k] = dict(scene=h, K=k, version=2, sparse_views=vs, sparse_names=v1["sparse_names"], n_images=len(names_s),
                      n_images_full=len(names_f), test_names=[names_f[i] for i in sorted(test)],
                      intrinsics=v1["intrinsics"], width=v1["width"], height=v1["height"], out_hw=[C.H, C.W],
                      dense_from_sparse=S.tolist(), frame_check_err=err, min_spatial_dist=min_dist, trajectories=trajs)
    return out


def main():
    for h in sys.argv[1:]:
        od = f"{C.OUT}/{h}"
        for k, dd in make(h).items():
            dd["version"] = 3
            tmp = f"{od}/traj_v3_K{k}.json.tmp"
            json.dump(dd, open(tmp, "w"))
            os.replace(tmp, f"{od}/traj_v3_K{k}.json")
            kinds = [t["kind"] for t in dd["trajectories"]]
            cov = set(n for t in dd["trajectories"] if t["kind"] == "seq" for n in t["cam_names"])
            print(f"{h[:20]} K={k}: {len(kinds)} trajectories (ellipse {kinds.count('ellipse')}, seq {kinds.count('seq')}, "
                  f"interp {kinds.count('interp')}, test {kinds.count('test')}), held-out views covered "
                  f"{len(cov & set(dd['test_names']))}/{len(dd['test_names'])}, frame err {dd['frame_check_err']:.1e}", flush=True)


if __name__ == "__main__":
    main()
