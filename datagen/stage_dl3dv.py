"""Download the DL3DV-Benchmark inputs the pipeline reads (nerfstudio/images_4 + nerfstudio/colmap/sparse/0) for the
scenes in a list into $DL3DV_ROOT/<hash>/nerfstudio/ (the layout evaluation and datagen/common.py read).
Re-running skips files that already exist with the right size. DL3DV is gated on Hugging Face: accept its terms and log in
(`huggingface-cli login`) or set HF_TOKEN first.

Usage: python datagen/stage_dl3dv.py configs/scenes_train.txt [workers]
"""
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from huggingface_hub import HfApi, get_token, hf_hub_url

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

REPO = "DL3DV/DL3DV-Benchmark"
TOKEN = os.environ.get("HF_TOKEN") or get_token()
KEEP = ("nerfstudio/images_4/", "nerfstudio/colmap/sparse/0/")


def wanted(path):
    rel = path.split("/", 1)[1]
    return rel.startswith(KEEP) and not rel.endswith("database.db")


def fetch(path, size, tries=8):
    dst = f"{C.DATA}/{path}"
    if os.path.exists(dst) and os.path.getsize(dst) == size:
        return 0
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    for i in range(tries):
        try:
            req = urllib.request.Request(hf_hub_url(REPO, path, repo_type="dataset"),
                                         headers={"Authorization": f"Bearer {TOKEN}"})
            with urllib.request.urlopen(req, timeout=120) as r, open(dst + ".part", "wb") as f:
                while chunk := r.read(1 << 22):
                    f.write(chunk)
            if os.path.getsize(dst + ".part") != size:
                raise IOError("size mismatch")
            os.replace(dst + ".part", dst)
            return size
        except Exception as e:  # 429 rate limits included
            print(f"retry {i + 1}/{tries} {path}: {e}", flush=True)
            time.sleep(10 * (i + 1))
    raise RuntimeError(f"failed: {path}")


def main():
    scenes = [s.strip() for s in open(sys.argv[1]) if s.strip()]
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    api = HfApi(token=TOKEN)
    pool = ThreadPoolExecutor(workers)
    t0, tot = time.time(), 0
    for k, s in enumerate(scenes, 1):
        if os.path.exists(f"{C.DATA}/{s}/STAGED"):
            continue
        files = [(f.path, f.size) for f in api.list_repo_tree(REPO, path_in_repo=s, recursive=True, repo_type="dataset")
                 if f.__class__.__name__ == "RepoFile" and wanted(f.path)]
        tot += sum(pool.map(lambda x: fetch(*x), files))
        open(f"{C.DATA}/{s}/STAGED", "w").write(f"{len(files)}\n")
        print(f"[{k}/{len(scenes)}] {s[:10]} {len(files)} files  {tot / 1e9:.1f} GB  {(time.time() - t0) / 60:.1f} min", flush=True)
    print("STAGE_DONE", flush=True)


if __name__ == "__main__":
    main()
