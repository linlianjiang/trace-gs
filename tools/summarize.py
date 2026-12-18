"""Average the per-scene results of scripts/eval_dataset.sh: for every number of input views, the mean over scenes of each
scene's PSNR / SSIM / LPIPS (each scene's value is already the mean over its test views).

Reads <out dir>/<scene>/<views>v/model/results.json. Usage: python tools/summarize.py <out dir> [--per_scene]
"""
import argparse
import glob
import json
import os
import re

KEYS = ("PSNR", "SSIM", "LPIPS")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--per_scene", action="store_true", help="also print every scene")
    a = ap.parse_args()
    res = {}                                                   # views -> {scene: {PSNR, SSIM, LPIPS}}
    for f in sorted(glob.glob(os.path.join(a.out, "*", "*v", "model", "results.json"))):
        run = os.path.dirname(os.path.dirname(f))
        m = re.fullmatch(r"(\d+)v", os.path.basename(run))
        if not m:
            continue
        r = list(json.load(open(f)).values())[0]               # {"<method>": {"SSIM", "PSNR", "LPIPS"}}
        res.setdefault(int(m.group(1)), {})[os.path.basename(os.path.dirname(run))] = r
    if not res:
        print(f"no results under {a.out}")
        return
    print(f"| views | scenes | PSNR ↑ | SSIM ↑ | LPIPS ↓ |\n|---|---|---|---|---|")
    for nv in sorted(res):
        rs = res[nv].values()
        mean = {k: sum(r[k] for r in rs) / len(rs) for k in KEYS}
        print(f"| {nv} | {len(rs)} | {mean['PSNR']:.2f} | {mean['SSIM']:.3f} | {mean['LPIPS']:.3f} |")
    if a.per_scene:
        print(f"\n| views | scene | PSNR | SSIM | LPIPS |\n|---|---|---|---|---|")
        for nv in sorted(res):
            for s, r in sorted(res[nv].items()):
                print(f"| {nv} | {s} | {r['PSNR']:.2f} | {r['SSIM']:.3f} | {r['LPIPS']:.3f} |")


if __name__ == "__main__":
    main()
