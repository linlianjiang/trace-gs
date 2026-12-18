"""TRACE-GS Stage 1: role-predictor warm-up of one shared LoRA adapter phi on the frozen GSFixer DiT.
  - data = trainlib.TrajectoryPool with hierarchical sampling (trajectory kind / on-policy snapshot weights)
  - caption dropout (p = 0.1) replaces the caption by an all-zero embedding; the mask is shared by both roles
  - the teacher-role pass (L_fm_T) and L_align run on the first --teacher_n samples of each rank's batch every step;
    the student-role loss L_fm_S runs on all samples
  - lr = --lr with linear warm-up, set every step (not pinned by the optimizer state on resume)
  - --stop_at for the mid-training mini evals; resume asserts batch / sampler / item count; a broken `latest` raises
One shared adapter phi (both roles), same z_t for both roles, I_T = Rd.
Launch (one process per GPU): torchrun --nproc_per_node=4 train/stage1.py --run_dir RUN_DIR ...   (see scripts/train.sh)
"""
import argparse
import hashlib
import json
import math
import os
import signal
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tracegs import core as C  # noqa: E402
from tracegs import trainlib as L  # noqa: E402

import torch  # noqa: E402

STOP = {"flag": False}
signal.signal(signal.SIGUSR1, lambda *_: STOP.update(flag=True))


def floats(s):
    return tuple(float(x) for x in s.split(","))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", dest="run", required=True)
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--b", type=int, default=4)
    ap.add_argument("--lr", type=float, default=4e-5)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--lam_align", type=float, default=1.0)
    ap.add_argument("--p_drop", type=float, default=0.1)
    ap.add_argument("--teacher_n", type=int, default=1, help="samples per rank that also get the teacher-role pass")
    ap.add_argument("--kind_w", type=floats, default=(0.35, 0.5, 0.15), help="ellipse,seq+test,interp")
    ap.add_argument("--snap_w", type=floats, default=(0.4, 0.4, 0.2), help="op07000,op17000,op27000")
    ap.add_argument("--decay_steps", type=int, default=0, help="v3: cosine decay of the lr to --lr_min over the last N steps")
    ap.add_argument("--lr_min", type=float, default=4e-6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ckpt_every", type=int, default=100)
    ap.add_argument("--init_from", default=None, help="checkpoint dir (step_XXXXX) of another Stage-1 run to continue from when "
                    "this run has no checkpoint yet (LoRA, optimizer state and step)")
    ap.add_argument("--init_lora", default=None, help="LoRA file to start from at step 0 (weights only, fresh optimizer)")
    ap.add_argument("--stop_at", type=int, default=0, help="save a checkpoint and exit once step reaches this (mini eval)")
    ap.add_argument("--max_steps_this_run", type=int, default=0, help="smoke tests: stop after N steps")
    a = ap.parse_args()
    rank, world = L.init_dist()
    os.makedirs(f"{a.run}/ckpt", exist_ok=True)
    sched = C.Sched()
    pool = L.pool_for(a, need_pt=True)
    assert len(pool) > 0 and 1 <= a.teacher_n <= a.b
    tf = C.load_transformer()
    C.add_adapters(tf, ["phi"])
    C.use_adapter(tf, "phi", trainable=True)
    params = C.adapter_params(tf, "phi")
    opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-2)
    cfg = {"b": a.b, "world": world, "items": len(pool), "sampler": pool.sampler, "teacher_n": a.teacher_n,
           "p_drop": a.p_drop, "lam_align": a.lam_align, "seed": a.seed, "init_from": a.init_from}
    if a.decay_steps:                                  # only then, so that dataset-v2 runs keep their saved configuration
        cfg |= {"iters": a.iters, "decay_steps": a.decay_steps, "lr_min": a.lr_min}
    if a.init_lora:
        cfg |= {"init_lora_sha": hashlib.sha1(open(a.init_lora, "rb").read()).hexdigest()[:12]}
    step = 0
    ck = L.latest_ckpt(a.run)
    if ck is None and os.path.exists(f"{a.run}/ckpt/latest"):
        raise RuntimeError(f"{a.run}/ckpt/latest exists but its checkpoint has no optim.pt; refusing to restart from step 0")
    if ck:
        st = json.load(open(f"{ck}/state.json"))
        assert st.get("cfg") == cfg, f"resume with a different configuration:\n saved {st.get('cfg')}\n now   {cfg}"
        C.load_adapter_state(tf, "phi", L.load_lora(f"{ck}/lora.safetensors"))
        opt.load_state_dict(torch.load(f"{ck}/optim.pt", map_location="cuda"))
        step = st["step"]
    elif a.init_lora:
        C.load_adapter_state(tf, "phi", L.load_lora(a.init_lora))
    elif a.init_from:
        C.load_adapter_state(tf, "phi", L.load_lora(f"{a.init_from}/lora.safetensors"))
        if os.path.exists(f"{a.init_from}/optim.pt"):
            opt.load_state_dict(torch.load(f"{a.init_from}/optim.pt", map_location="cuda"))
        step = json.load(open(f"{a.init_from}/state.json"))["step"]
    start = step
    if rank == 0:
        print(f"stage1: {len(pool)} items ({pool.kinds}) from {len(pool.scenes)} scenes, world {world}, resume step {step}, "
              f"sampler {pool.sampler}", flush=True)
        json.dump(vars(a) | cfg | {"code": L.code_hash()}, open(f"{a.run}/config_stage1.json", "w"), indent=1)
    state = {"stage": 1, "seed": a.seed, "code": L.code_hash(), "cfg": cfg}
    if a.stop_at and step >= a.stop_at:
        print(f"STAGE1_EXIT step {step}/{a.iters} (already at stop_at {a.stop_at})", flush=True)
        return
    n = a.teacher_n
    t_run = time.time()
    while step < a.iters:
        t0 = time.time()
        lr = a.lr * min(1.0, (step + 1) / max(1, a.warmup))
        if a.decay_steps and step >= a.iters - a.decay_steps:
            lr = a.lr_min + (a.lr - a.lr_min) * 0.5 * (1 + math.cos(math.pi * (step - (a.iters - a.decay_steps)) / a.decay_steps))
        for gr in opt.param_groups:
            gr["lr"] = lr
        b = pool.batch(pool.indices(a.seed, step, rank, world, a.b))
        g = L.rank_gen(a.seed, step, rank)
        x0 = b["lat_pt"].float()
        eps = torch.randn(x0.shape, generator=g, device="cuda")
        t = torch.randint(0, 1000, (a.b,), generator=g, device="cuda")
        zt = sched.add_noise(x0, eps, t).to(C.DT)
        vt = sched.v_target(x0, eps, t)
        keep = torch.rand(a.b, generator=g, device="cuda") > a.p_drop
        text = torch.where(keep[:, None, None], b["t5"], torch.zeros_like(b["t5"]))   # caption dropout to an all-zero embedding
        vT, _ = C.vel(tf, zt[:n], t[:n], b["lat_d"][:n], text[:n], b["dino"][:2 * n], b["vggt"][:2 * n])   # teacher role
        l_T = C.mse(vT, vt[:n])
        (l_T * n / a.b).backward()                    # same per-sample weight as the student-role terms
        vT = vT.detach()
        vS, _ = C.vel(tf, zt, t, b["lat_s"], text, b["dino"], b["vggt"])                                    # student role
        l_S = C.mse(vS, vt)
        l_al = C.mse(vS[:n], vT)
        (l_S + a.lam_align * l_al * n / a.b).backward()
        L.allreduce_grads(params, world)
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        logs = L.allreduce_scalars({"l_fm_S": l_S, "l_fm_T": l_T, "l_align": l_al, "gnorm": gn,
                                    "n_drop": (~keep).float().sum()}, world)
        if rank == 0:
            rec = {"step": step, **logs, "lr": lr, "s_per_it": time.time() - t0,
                   "mem_gb": torch.cuda.max_memory_allocated() / 2 ** 30}
            print(json.dumps(rec), flush=True)
            open(f"{a.run}/log_stage1.jsonl", "a").write(json.dumps(rec) + "\n")
        stop = STOP["flag"] or (a.max_steps_this_run and step - start >= a.max_steps_this_run) or (a.stop_at and step >= a.stop_at)
        stop_t = torch.tensor([float(stop)], device="cuda")
        if world > 1:
            torch.distributed.all_reduce(stop_t)
        if step % a.ckpt_every == 0 or step == a.iters or stop_t.item() > 0:
            if rank == 0:
                L.save_ckpt(a.run, step, C.adapter_state(tf, "phi"), opt, state)
            L.barrier(world)
        if stop_t.item() > 0:
            break
    if rank == 0:
        print(f"STAGE1_EXIT step {step}/{a.iters} after {time.time() - t_run:.0f}s", flush=True)


if __name__ == "__main__":
    main()
