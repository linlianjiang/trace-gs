"""TRACE-GS Stage 2: on-policy trajectory distillation (OPD) with a deployment-faithful student rollout.

phi_T = Freeze(Clone(phi)) with dense control Rd, phi_S = Clone(phi) with sparse control Rs, phi = Stage-1 adapter.
Per iteration, per sample:
  grid {t'_i}_{i=0..10} resampled from the 50-step deployment schedule; z_{t'_10} ~ N(0, I)
  for i = 10..1 (state z, t = t'_i):
     supervised text branch g_i = NEGATIVE prompt on exactly 2 of the 10 states (one with i in 6..10, one with i in 1..5),
                                  caption on the other 8; the other branch o_i is the complement
     u^T   = v_{phi_T}(z, t, Rd, text_g)      no grad
     u^S_o = v_{phi_S}(z, t, Rs, text_o)      no grad
     u^S_g = v_{phi_S}(z, t, Rs, text_g)      grad
     loss_i = ||u^S_g - sg[u^T]||^2 + lam_ret * ||n(F^S) - sg[n(F^T)]||^2     (paper Eq. 6, 8; mean-reduced MSE)
              F = reference cross-attention response of the final block before to_out.0 (Eq. 19-20),
              n = token-wise l2 normalisation over channels (Eq. 21), lam_ret = 0.15
     u_cfg  = u_neg + 6 * (u_cap - u_neg)                    (both from the student, as at deployment: CFG 6, negative prompt)
     z <- sg[DDIM_{t'_i -> t'_{i-1}}(z, u_cfg)]              (student-driven, eta = 0)
  L = (1/10) sum_i loss_i; one optimizer step; EMA(0.99) of the student is what gets deployed (lora_ema.safetensors).
No caption dropout in Stage 2. AdamW lr 1e-5 with linear warm-up over the first 100 iterations, batch 2 per GPU.
Logged per step: mean loss, L_traj and L_ret, per-state L_traj with its t. Before the first step the hand-off check logs the frozen
teacher's flow-matching loss on forward-noised Rd for caption and negative text.
Launch (one process per GPU): torchrun --nproc_per_node=4 train/stage2.py --run_dir RUN_DIR --phi STAGE1/ckpt/step_XXXXX/lora.safetensors
(see scripts/train.sh). The deployable adapter is RUN_DIR/ckpt/step_XXXXX/lora_ema.safetensors.
"""
import argparse
import hashlib
import json
import os
import signal
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tracegs import core as C  # noqa: E402
from tracegs import trainlib as L  # noqa: E402

import torch  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

STOP = {"flag": False}
signal.signal(signal.SIGUSR1, lambda *_: STOP.update(flag=True))


def floats(s):
    return tuple(float(x) for x in s.split(","))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", dest="run", required=True)
    ap.add_argument("--phi", required=True, help="Stage-1 lora.safetensors")
    ap.add_argument("--iters", type=int, default=600)
    ap.add_argument("--b", type=int, default=2)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--cfg", type=float, default=6.0, help="guidance scale of the student rollout (deployment: 6.0)")
    ap.add_argument("--ema", type=float, default=0.99)
    ap.add_argument("--lam_ret", type=float, default=0.15, help="weight of the retrieval-alignment loss L_ret")
    ap.add_argument("--x0_weight", type=int, default=0, help="1: weight each state's loss by (1 - abar_t) (paper: 0)")
    ap.add_argument("--kind_w", type=floats, default=(0.15, 0.75, 0.10))
    ap.add_argument("--snap_w", type=floats, default=(0.4, 0.4, 0.2))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ckpt_every", type=int, default=25)
    ap.add_argument("--max_steps_this_run", type=int, default=0)
    ap.add_argument("--stop_at", type=int, default=0, help="save a checkpoint and exit once step reaches this (mini eval)")
    a = ap.parse_args()
    assert a.n == 10
    rank, world = L.init_dist()
    os.makedirs(f"{a.run}/ckpt", exist_ok=True)
    sched = C.Sched()
    pool = L.pool_for(a, need_pt=False)
    neg = load_file(f"{C.CACHE}/_global.safetensors")["neg_t5"].to("cuda", C.DT)       # [226, 4096]
    tf = C.load_transformer()
    C.add_adapters(tf, ["teacher", "student"])
    phi = L.load_lora(a.phi)
    C.load_adapter_state(tf, "teacher", phi)
    C.load_adapter_state(tf, "student", phi)
    phi_sha = hashlib.sha1(open(a.phi, "rb").read()).hexdigest()[:12]
    params = C.adapter_params(tf, "student")
    opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-2)
    cfg = {"b": a.b, "world": world, "items": len(pool), "sampler": pool.sampler, "cfg": a.cfg, "ema": a.ema,
           "x0_weight": a.x0_weight, "lam_ret": a.lam_ret, "seed": a.seed, "phi_sha": phi_sha}
    ema = {k: v.clone() for k, v in C.adapter_state(tf, "student").items()} if rank == 0 else None   # fp32, cpu
    step = 0
    ck = L.latest_ckpt(a.run)
    if ck is None and os.path.exists(f"{a.run}/ckpt/latest"):
        raise RuntimeError(f"{a.run}/ckpt/latest exists but its checkpoint has no optim.pt; refusing to restart from step 0")
    if ck:
        st = json.load(open(f"{ck}/state.json"))
        assert st.get("cfg") == cfg, f"resume with a different configuration:\n saved {st.get('cfg')}\n now   {cfg}"
        C.load_adapter_state(tf, "student", L.load_lora(f"{ck}/lora.safetensors"))
        opt.load_state_dict(torch.load(f"{ck}/optim.pt", map_location="cuda"))
        if rank == 0:
            ema = L.load_lora(f"{ck}/lora_ema.safetensors")
        step = st["step"]
    start = step
    if rank == 0:
        print(f"stage2: {len(pool)} items from {len(pool.scenes)} scenes, world {world}, resume step {step}, cfg {a.cfg}, "
              f"sampler {pool.sampler}", flush=True)
        json.dump(vars(a) | cfg | {"code": L.code_hash()}, open(f"{a.run}/config_stage2.json", "w"), indent=1)
    state = {"stage": 2, "seed": a.seed, "code": L.code_hash(), "phi_sha": phi_sha, "cfg": cfg}
    if a.stop_at and step >= a.stop_at:
        print(f"STAGE2_EXIT step {step}/{a.iters} (already at stop_at {a.stop_at})", flush=True)
        return

    if step == 0:   # hand-off check: the frozen teacher on forward-noised Rd, caption vs negative text (expected <= ~0.02)
        C.use_adapter(tf, "teacher", trainable=False)
        with torch.no_grad():
            b = pool.batch(pool.indices(a.seed + 99, 0, rank, world, a.b))
            g = L.rank_gen(a.seed + 99, 0, rank)
            x0 = b["lat_d"].float()
            eps = torch.randn(x0.shape, generator=g, device="cuda")
            t = torch.full((a.b,), 499, device="cuda", dtype=torch.long)
            zt, vt = sched.add_noise(x0, eps, t).to(C.DT), sched.v_target(x0, eps, t)
            h = {}
            for name, text in (("caption", b["t5"]), ("negative", neg[None].expand_as(b["t5"]))):
                h[name] = C.mse(C.vel(tf, zt, t, b["lat_d"], text, b["dino"], b["vggt"])[0], vt)
        h = L.allreduce_scalars(h, world)
        if rank == 0:
            msg = f"HANDOFF teacher l_fm_T at t=499: caption {h['caption']:.4f}, negative {h['negative']:.4f}"
            print(msg + ("" if max(h.values()) <= 0.02 else "  WARNING: above 0.02, the teacher is a weak copier"), flush=True)
            open(f"{a.run}/handoff.json", "w").write(json.dumps(h))

    lo, hi = list(range(1, a.n // 2 + 1)), list(range(a.n // 2 + 1, a.n + 1))        # grid indices 1..5 and 6..10
    while step < a.iters:
        t0 = time.time()
        for gr in opt.param_groups:
            gr["lr"] = a.lr * min(1.0, (step + 1) / max(1, a.warmup))
        b = pool.batch(pool.indices(a.seed, step, rank, world, a.b))
        g = L.rank_gen(a.seed, step, rank)
        gcpu = torch.Generator().manual_seed(((a.seed * 7919 + step) * 131 + rank) * 17 + 1)
        grid = sched.resample_grid(gcpu, a.n)                                     # [t'_0 .. t'_N]
        negm = torch.zeros(a.n + 1, a.b, dtype=torch.bool, device="cuda")        # [i, sample]: NEG is the supervised branch
        for s in range(a.b):
            negm[lo[int(torch.randint(len(lo), (1,), generator=gcpu))], s] = True
            negm[hi[int(torch.randint(len(hi), (1,), generator=gcpu))], s] = True
        cap, negb = b["t5"], neg[None].expand_as(b["t5"])
        z = torch.randn(b["lat_s"].shape, generator=g, device="cuda").to(C.DT)
        tot, tot_traj, tot_ret, per = 0.0, 0.0, 0.0, {}
        want_F = a.lam_ret > 0
        for i in range(a.n, 0, -1):
            t = torch.full((a.b,), grid[i], device="cuda", dtype=torch.long)
            m = negm[i][:, None, None]
            text_g, text_o = torch.where(m, negb, cap), torch.where(m, cap, negb)
            C.use_adapter(tf, "teacher", trainable=False)
            with torch.no_grad():
                uT, FT = C.vel(tf, z, t, b["lat_d"], text_g, b["dino"], b["vggt"], want_F=want_F)
            C.use_adapter(tf, "student", trainable=True)                          # stays active for the backward recompute
            with torch.no_grad():
                uS_o, _ = C.vel(tf, z, t, b["lat_s"], text_o, b["dino"], b["vggt"])
            uS_g, FS = C.vel(tf, z, t, b["lat_s"], text_g, b["dino"], b["vggt"], want_F=want_F)
            raw = C.mse(uS_g, uT)
            ret = C.mse(C.token_norm(FS), C.token_norm(FT.detach())) if want_F else torch.zeros((), device="cuda")
            w = float(1.0 - sched.a(t)[0].item()) if a.x0_weight else 1.0
            ((w * raw + a.lam_ret * ret) / a.n).backward()
            tot += (w * raw.item() + a.lam_ret * ret.item()) / a.n
            tot_traj += raw.item() / a.n
            tot_ret += ret.item() / a.n
            per[f"s{i:02d}"] = raw.item()
            with torch.no_grad():
                m5 = negm[i][:, None, None, None, None]
                ug, uo = uS_g.detach().float(), uS_o.float()
                u_cap, u_neg = torch.where(m5, uo, ug), torch.where(m5, ug, uo)
                u = u_neg + a.cfg * (u_cap - u_neg)
                tp = torch.full((a.b,), grid[i - 1], device="cuda", dtype=torch.long)
                z = sched.ddim_jump(z.float(), u, t, tp).to(C.DT)
            del uS_g, uS_o, uT, FS, FT
        L.allreduce_grads(params, world)
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        logs = L.allreduce_scalars({"loss": tot, "l_traj": tot_traj, "l_ret": tot_ret, "gnorm": gn, **per}, world)
        if rank == 0:
            cur = C.adapter_state(tf, "student")
            for k in ema:
                ema[k].mul_(a.ema).add_(cur[k], alpha=1 - a.ema)
            rec = {"step": step, "loss": logs["loss"], "l_traj": logs["l_traj"], "l_ret": logs["l_ret"], "gnorm": logs["gnorm"],
                   "lr": opt.param_groups[0]["lr"],
                   "per_state": [[int(grid[i]), logs[f"s{i:02d}"]] for i in range(a.n, 0, -1)], "z_std": float(z.float().std()),
                   "s_per_it": time.time() - t0, "mem_gb": torch.cuda.max_memory_allocated() / 2 ** 30}
            print(json.dumps(rec), flush=True)
            open(f"{a.run}/log_stage2.jsonl", "a").write(json.dumps(rec) + "\n")
        stop = STOP["flag"] or (a.max_steps_this_run and step - start >= a.max_steps_this_run) or (a.stop_at and step >= a.stop_at)
        stop_t = torch.tensor([float(stop)], device="cuda")
        if world > 1:
            torch.distributed.all_reduce(stop_t)
        if step % a.ckpt_every == 0 or step == a.iters or stop_t.item() > 0:
            if rank == 0:
                L.save_ckpt(a.run, step, C.adapter_state(tf, "student"), opt, state,
                            extra={"lora_ema.safetensors": {k: v.contiguous() for k, v in ema.items()}})
            L.barrier(world)
        if stop_t.item() > 0:
            break
    if rank == 0:
        print(f"STAGE2_EXIT step {step}/{a.iters}", flush=True)


if __name__ == "__main__":
    main()
