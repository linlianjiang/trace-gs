"""Text / reference features shared by the trajectories of a scene.

  CACHE/<scene>/text/<ref0>.safetensors          {t5 [226, 4096] bf16}, metadata caption  (BLIP-2 caption of ref0 + REFINE)
  CACHE/<scene>/refs/<ref0>__<ref1>.safetensors  {dino [2, 925, 1024], vggt [2, 925, 2048]} bf16
for every (ref0, ref1) used by a trajectory; CACHE/_global.safetensors {neg_t5} (negative-prompt T5 embedding).
Usage: python datagen/build_shared.py [--rank r --world n] [--scenes key ...]   (one GPU per rank; shards scenes)
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tracegs import core as C  # noqa: E402
from tracegs import trainlib as TL  # noqa: E402

import imageio  # noqa: E402
from PIL import Image  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

CACHE2 = C.CACHE
TRAJ = os.environ.get("TRACEGS_TRAJ", "traj_v3")
MARK = os.environ.get("TRACEGS_SHARED_MARK", "SHARED3_DONE")


def stem(n):
    return os.path.splitext(n)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world", type=int, default=1)
    ap.add_argument("--scenes", nargs="*", default=None)
    a = ap.parse_args()
    scenes = a.scenes or TL.training_scenes()
    enc = None
    for key in scenes[a.rank::a.world]:
        if os.path.exists(f"{CACHE2}/{key}/{MARK}"):
            continue
        pairs = sorted({tuple(t["ref_names"]) for k in (3, 6, 9)
                        for t in json.load(open(f"{C.POOL}/{key}/{TRAJ}_K{k}.json"))["trajectories"]})
        if any(not os.path.exists(f"{C.POOL}/{key}/refs/{n}") for p in pairs for n in p):
            print(f"{key}: reference photos not written yet (datagen/gen_clips.py writes them); skipped", flush=True)
            continue
        if enc is None:
            enc = C.Encoders()
            g = f"{CACHE2}/_global.safetensors"
            if a.rank == 0 and not os.path.exists(g):
                save_file({"neg_t5": enc.t5_embed(C.NEG).cpu()}, g + ".tmp", metadata={"neg": C.NEG})
                os.replace(g + ".tmp", g)
        os.makedirs(f"{CACHE2}/{key}/text", exist_ok=True)
        os.makedirs(f"{CACHE2}/{key}/refs", exist_ok=True)
        img = {}
        def pil(n):
            if n not in img:
                img[n] = Image.fromarray(imageio.imread(f"{C.POOL}/{key}/refs/{n}")[..., :3])
            return img[n]
        for r0 in sorted({p[0] for p in pairs}):
            dst = f"{CACHE2}/{key}/text/{stem(r0)}.safetensors"
            if not os.path.exists(dst):
                cap = enc.caption(pil(r0))
                save_file({"t5": enc.t5_embed(cap).cpu().contiguous()}, dst + ".tmp", metadata={"caption": cap})
                os.replace(dst + ".tmp", dst)
        for r0, r1 in pairs:
            dst = f"{CACHE2}/{key}/refs/{stem(r0)}__{stem(r1)}.safetensors"
            if not os.path.exists(dst):
                d, v = enc.ref_feats(pil(r0), pil(r1))
                save_file({"dino": d.cpu().contiguous(), "vggt": v.cpu().contiguous()}, dst + ".tmp")
                os.replace(dst + ".tmp", dst)
        open(f"{CACHE2}/{key}/{MARK}", "w").write(str(len(pairs)))
        print(f"{key}: {len(pairs)} reference pairs, {len({p[0] for p in pairs})} captions", flush=True)
    print(f"[rank {a.rank}] SHARED_V2_DONE", flush=True)


if __name__ == "__main__":
    main()
