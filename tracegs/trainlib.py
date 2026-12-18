"""Distributed setup, dataset over the cache, stateless sampler, checkpoints."""
import glob
import hashlib
import json
import os
import shutil
import subprocess
import time

import torch
import torch.distributed as dist
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from . import core as C
from . import paths

SCENE_LISTS = f"{paths.REPO}/configs"


def read_scenes(name):
    """Scene keys of configs/<name> (one per line, # comments allowed)."""
    return [s.split("#")[0].strip() for s in open(f"{SCENE_LISTS}/{name}") if s.split("#")[0].strip()]


def training_scenes():
    """configs/scenes_train.txt (or $TRACEGS_SCENES); refuses any overlap with the DL3DV-Benchmark evaluation scenes."""
    scenes = read_scenes(os.path.basename(os.environ.get("TRACEGS_SCENES", "scenes_train.txt")))
    if not scenes:
        raise RuntimeError(f"no training scenes in {SCENE_LISTS}/scenes_train.txt")
    overlap = set(scenes) & set(read_scenes("scenes_dl3dv_benchmark.txt"))
    if overlap:
        raise RuntimeError(f"{len(overlap)} training scene(s) are DL3DV-Benchmark evaluation scenes: {sorted(overlap)[:3]} ...")
    return scenes


# ----------------------------------------------------------------------------------------------- distributed
def init_dist():
    """One process per GPU, launched by torchrun (RANK / WORLD_SIZE / LOCAL_RANK) or by Slurm srun (SLURM_PROCID /
    SLURM_NTASKS / SLURM_LOCALID; possibly several nodes). A single plain `python` process runs with world 1.
    Returns rank, world."""
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
        local = int(os.environ.get("LOCAL_RANK", 0))
    else:
        rank, world = int(os.environ.get("SLURM_PROCID", 0)), int(os.environ.get("SLURM_NTASKS", 1))
        local = int(os.environ.get("SLURM_LOCALID", 0))
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    torch.cuda.set_device(0 if len(vis.split(",")) == 1 and vis else local)
    if world > 1:
        if "MASTER_ADDR" not in os.environ:            # srun without torchrun: first host of the allocation
            hosts = subprocess.check_output(["scontrol", "show", "hostnames", os.environ["SLURM_JOB_NODELIST"]],
                                            text=True).split()
            os.environ["MASTER_ADDR"] = hosts[0]
            os.environ["MASTER_PORT"] = str(20000 + int(os.environ.get("SLURM_JOB_ID", 0)) % 20000)
        dist.init_process_group("nccl", rank=rank, world_size=world)
    return rank, world


def allreduce_grads(params, world):
    """Average gradients across ranks with one flat fp32 buffer (no DDP wrapper: adapter switching + N backwards)."""
    gs = [p.grad if p.grad is not None else torch.zeros_like(p) for p in params]
    if world > 1:
        flat = torch.cat([g.reshape(-1).float() for g in gs])
        dist.all_reduce(flat)
        flat /= world
        o = 0
        for p, g in zip(params, gs):
            p.grad = flat[o:o + g.numel()].view_as(p).to(p.dtype)
            o += g.numel()
    else:
        for p, g in zip(params, gs):
            p.grad = g


def allreduce_scalars(d, world):
    if world == 1:
        return {k: float(v) for k, v in d.items()}
    t = torch.tensor([float(v) for v in d.values()], device="cuda")
    dist.all_reduce(t)
    return {k: float(x) / world for k, x in zip(d.keys(), t.tolist())}


def barrier(world):
    if world > 1:
        dist.barrier()


# ----------------------------------------------------------------------------------------------- data
class Pool:
    """Base class: collates loaded items into a batch on the GPU."""

    def __len__(self):
        return len(self.items)

    def batch(self, idx, device="cuda"):
        ds = [self.load(int(i)) for i in idx]
        out = {k: torch.stack([d[k] for d in ds]) for k in ds[0] if k not in ("dino", "vggt")}
        out["dino"] = torch.cat([d["dino"] for d in ds])        # [2B, 925, 1024], rows b0r0, b0r1, b1r0, ...
        out["vggt"] = torch.cat([d["vggt"] for d in ds])
        return {k: v.to(device, non_blocking=True) for k, v in out.items()}


class TrajectoryPool(Pool):
    """Training items over the scenes of configs/scenes_train.txt: one item per (trajectory of traj_v3_K{K}.json, on-policy
    snapshot op07000 / op17000 / op27000). Latents: CACHE/<scene>/K{K}_t{id:03d}.lat.safetensors; text / reference features
    are shared per scene (text/<ref0>.safetensors, refs/<ref0>__<ref1>.safetensors; complete once SHARED3_DONE exists).
    I_T = Rd (lat_pt = lat_d).

    Sampling is hierarchical and stateless (indices()): trajectory kind group (kind_w: ellipse / seq + test / interp) ->
    on-policy snapshot (snap_w) -> uniform item of that bucket."""
    SNAPS = ("op07000", "op17000", "op27000")
    GROUPS = ("ellipse", "seqtest", "interp")
    GROUP_OF = {"ellipse": "ellipse", "seq": "seqtest", "test": "seqtest", "interp": "interp"}

    def __init__(self, split="train", need_pt=False, kind_w=(0.15, 0.75, 0.10), snap_w=(0.4, 0.4, 0.2)):
        self.root = C.CACHE
        self.scenes = training_scenes() if split == "train" else []
        self.items, self.kinds, self.buckets, expected = [], {}, {}, 0
        for key in self.scenes:
            shared = os.path.exists(f"{self.root}/{key}/SHARED3_DONE")
            have = set(os.listdir(f"{self.root}/{key}")) if os.path.isdir(f"{self.root}/{key}") else set()
            for k in (3, 6, 9):
                for t in json.load(open(f"{C.POOL}/{key}/traj_v3_K{k}.json"))["trajectories"]:
                    expected += len(self.SNAPS)
                    name = f"K{k}_t{t['id']:03d}"
                    if not shared or f"{name}.lat.safetensors" not in have:
                        continue
                    stem = [os.path.splitext(n)[0] for n in t["ref_names"]]
                    self.kinds[t["kind"]] = self.kinds.get(t["kind"], 0) + 1
                    for snap in self.SNAPS:
                        self.buckets.setdefault((self.GROUP_OF[t["kind"]], snap), []).append(len(self.items))
                        self.items.append((key, name, snap, stem[0], f"{stem[0]}__{stem[1]}"))
        self.expected, self.n_unique = expected, len(self.items)
        if split == "train" and len(self.items) != expected and not os.environ.get("TRACEGS_ALLOW_PARTIAL"):
            raise RuntimeError(f"dataset incomplete: {len(self.items)}/{expected} items (set TRACEGS_ALLOW_PARTIAL=1 for smoke tests)")
        self.kind_w, self.snap_w = tuple(map(float, kind_w)), tuple(map(float, snap_w))
        assert len(self.kind_w) == 3 and len(self.snap_w) == 3
        self.sampler = {"kind_w": list(self.kind_w), "snap_w": list(self.snap_w)}
        self.need_pt = need_pt

    def indices(self, seed, step, rank, world, b):
        """Stateless draw of the global batch world*b (identical across resumes); returns this rank's slice. Empty buckets
        fall back to the nearest non-empty choice, so partial pools (smoke tests) still work."""
        g = torch.Generator().manual_seed(seed * 1_000_003 + step)
        u = torch.rand(world * b, 4, generator=g).tolist()       # column 0 is unused (kept so the draws stay unchanged)
        out = []
        for _, u_kind, u_snap, u_item in u:
            kw = [w if any((gk, s) in self.buckets for s in self.SNAPS) else 0.0 for gk, w in zip(self.GROUPS, self.kind_w)]
            gk = self._pick(self.GROUPS, kw, u_kind)
            sw = [w if (gk, s) in self.buckets else 0.0 for s, w in zip(self.SNAPS, self.snap_w)]
            bucket = self.buckets[(gk, self._pick(self.SNAPS, sw, u_snap))]
            out.append(bucket[min(int(u_item * len(bucket)), len(bucket) - 1)])
        return out[rank * b:(rank + 1) * b]

    @staticmethod
    def _pick(names, weights, u):
        tot = sum(weights)
        acc = 0.0
        for n, w in zip(names, weights):
            acc += w / tot
            if u < acc:
                return n
        return [n for n, w in zip(names, weights) if w > 0][-1]

    def load(self, i):
        key, name, snap, r0, pair = self.items[i]
        d = {}
        with safe_open(f"{self.root}/{key}/{name}.lat.safetensors", "pt") as f:
            d["lat_d"] = f.get_tensor("lat_rd30000")
            d["lat_s"] = f.get_tensor(f"lat_{snap}")
        with safe_open(local_copy(self.root, f"{key}/text/{r0}.safetensors"), "pt") as f:
            d["t5"] = f.get_tensor("t5")
        with safe_open(local_copy(self.root, f"{key}/refs/{pair}.safetensors"), "pt") as f:
            d["dino"], d["vggt"] = f.get_tensor("dino"), f.get_tensor("vggt")
        if self.need_pt:
            d["lat_pt"] = d["lat_d"]
        return d


def pool_for(a, need_pt):
    """Trainer pool over configs/scenes_train.txt."""
    return TrajectoryPool("train", need_pt=need_pt, kind_w=a.kind_w, snap_w=a.snap_w)


def rank_gen(seed, step, rank, device="cuda", salt=0):
    g = torch.Generator(device=device)
    g.manual_seed(((seed * 7919 + step) * 131 + rank) * 17 + salt)
    return g


# ----------------------------------------------------------------------------------------------- checkpoints
LOCAL = os.environ.get("TRACEGS_LOCAL", f"{os.environ.get('SLURM_TMPDIR', '/tmp')}/tracegs_local")


def local_copy(root, rel):
    """Optional node-local mirror of the shared text/ and refs/ files: if $TRACEGS_LOCAL/<rel> exists it is read instead of
    <root>/<rel> (useful on network filesystems with slow small-file reads, e.g. rsync <cache>/<scene>/{text,refs} there)."""
    p = f"{LOCAL}/{rel}"
    return p if os.path.exists(p) else f"{root}/{rel}"


def code_hash():
    h = hashlib.sha1()
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for f in sorted(glob.glob(f"{root}/tracegs/*.py") + glob.glob(f"{root}/train/*.py")):
        h.update(open(f, "rb").read())
    return h.hexdigest()[:12]


def save_ckpt(run_dir, step, lora_sd, opt, state, keep=2, tries=8, wait=30, extra=None):
    # Network filesystems can report transient ENOSPC / IO errors; the save is atomic (latest only moves after a complete
    # write), so retry for <= ~4 min (other ranks wait in a NCCL barrier), then skip this save.
    for i in range(tries):
        try:
            return _save_ckpt_once(run_dir, step, lora_sd, opt, state, keep, extra)
        except OSError as e:
            print(f"save_ckpt step {step}: {e!r} (attempt {i + 1}/{tries})", flush=True)
            if i + 1 < tries:
                time.sleep(wait)
    print(f"save_ckpt step {step}: SKIPPED after {tries} attempts; latest unchanged", flush=True)


def _save_ckpt_once(run_dir, step, lora_sd, opt, state, keep, extra=None):
    d = f"{run_dir}/ckpt/step_{step:05d}"
    tmp = d + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    save_file(lora_sd, f"{tmp}/lora.safetensors")
    for name, sd in (extra or {}).items():                      # e.g. {"lora_ema.safetensors": state dict}
        save_file(sd, f"{tmp}/{name}")
    torch.save(opt.state_dict(), f"{tmp}/optim.pt")
    json.dump({**state, "step": step, "time": time.strftime("%F %T")}, open(f"{tmp}/state.json", "w"), indent=1)
    shutil.rmtree(d, ignore_errors=True)
    os.replace(tmp, d)
    with open(f"{run_dir}/ckpt/latest.tmp", "w") as f:
        f.write(os.path.basename(d))
    os.replace(f"{run_dir}/ckpt/latest.tmp", f"{run_dir}/ckpt/latest")
    full = sorted(glob.glob(f"{run_dir}/ckpt/step_?????"))
    for old in full[:-keep]:                                    # keep the last `keep` full checkpoints,
        if os.path.exists(f"{old}/optim.pt"):                   # older ones keep only their LoRA
            os.remove(f"{old}/optim.pt")


def latest_ckpt(run_dir):
    p = f"{run_dir}/ckpt/latest"
    if not os.path.exists(p):
        return None
    d = f"{run_dir}/ckpt/{open(p).read().strip()}"
    return d if os.path.exists(f"{d}/optim.pt") else None


def load_lora(path):
    return load_file(path)
