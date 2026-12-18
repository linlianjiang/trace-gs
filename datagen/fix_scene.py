"""Shadow copy of a DL3DV scene whose COLMAP model registers frames that are missing from images_4 (the scene parser
raises KeyError on them).
The shadow dir symlinks images_4 and holds a COLMAP model with those images removed and their observations
dropped from the point tracks; nothing else changes. common.scene_dir() picks the shadow dir once it exists.

Usage: python datagen/fix_scene.py <hash> [<hash> ...]
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

import shutil  # noqa: E402
import struct  # noqa: E402


def _images(path):
    """Yield (image_id, name, raw record bytes) from a COLMAP images.bin."""
    b = open(path, "rb").read()
    n, = struct.unpack_from("<Q", b, 0)
    o = 8
    for _ in range(n):
        s = o
        iid, = struct.unpack_from("<i", b, o)
        o += 4 + 8 * 7 + 4
        e = b.index(b"\0", o)
        name = b[o:e].decode()
        o = e + 1
        n2d, = struct.unpack_from("<Q", b, o)
        o += 8 + n2d * 24
        yield iid, name, b[s:o]


def _points(path):
    """Yield (head bytes without track length, track int32 array [L, 2]) from a COLMAP points3D.bin."""
    b = open(path, "rb").read()
    n, = struct.unpack_from("<Q", b, 0)
    o = 8
    for _ in range(n):
        head = b[o:o + 43]
        L, = struct.unpack_from("<Q", b, o + 43)
        o += 51
        yield head, np.frombuffer(b, dtype="<i4", count=2 * L, offset=o).reshape(L, 2)
        o += 8 * L


def fix(h):
    src = C.source_dir(h)
    dst = f"{C.SHADOW}/{h}/nerfstudio"
    on_disk = set(os.listdir(f"{src}/images_4"))
    sp, dp = C.colmap_dir(src), f"{dst}/colmap/sparse/0"
    imgs = list(_images(f"{sp}/images.bin"))
    gone = {iid: name for iid, name, _ in imgs if name not in on_disk}
    if not gone:
        print(f"{h[:12]}: nothing missing, no shadow needed")
        return
    os.makedirs(dp, exist_ok=True)
    shutil.copy(f"{sp}/cameras.bin", f"{dp}/cameras.bin")
    keep = [r for iid, _, r in imgs if iid not in gone]
    with open(f"{dp}/images.bin", "wb") as f:
        f.write(struct.pack("<Q", len(keep)) + b"".join(keep))
    pts, dropped = [], 0
    for head, tr in _points(f"{sp}/points3D.bin"):
        tr = tr[~np.isin(tr[:, 0], list(gone))]
        if len(tr) == 0:
            dropped += 1
            continue
        pts.append(head + struct.pack("<Q", len(tr)) + tr.astype("<i4").tobytes())
    with open(f"{dp}/points3D.bin", "wb") as f:
        f.write(struct.pack("<Q", len(pts)) + b"".join(pts))
    if os.path.islink(f"{dst}/images_4"):
        os.remove(f"{dst}/images_4")
    os.symlink(f"{src}/images_4", f"{dst}/images_4")
    names = sorted(gone.values())
    with open(f"{dst}/missing_frames.txt", "w") as f:
        f.write("\n".join(names) + "\n")
    print(f"{h[:12]}: removed {len(names)} registered frames (missing from images_4 or eval capture) {names[:6]}...; "
          f"{dropped} points lost all observations")


if __name__ == "__main__":
    for h in sys.argv[1:]:
        fix(h)
