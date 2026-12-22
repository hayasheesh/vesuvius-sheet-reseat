#!/usr/bin/env python3
"""Flattened view of one patch: CT on the traced surface, winding offset, and CT on the reseated patch.

    python render.py --patch runs/new/REGION/patches/seed_5 --split split/REGION/seed_5 --ct https://.../0 --origin 0 0 13056 --out seed_5.png
"""
import argparse, sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tifffile
from scipy.ndimage import map_coordinates

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sheet_split import CT, SIDE, load_patch

ap = argparse.ArgumentParser()
for x in ("patch", "split", "out"):
    ap.add_argument("--" + x, type=Path, required=True)
ap.add_argument("--ct", required=True); ap.add_argument("--cache", default="ct_cache"); ap.add_argument("--origin", type=float, nargs=3, default=(0, 0, 0)); ap.add_argument("--tol", type=float, default=0.3)
a = ap.parse_args()
p = load_patch(next(iter(sorted(a.patch.rglob("x.tif")))).parent, np.asarray(a.origin, np.float32))
off = tifffile.imread(a.split / "winding_offset.tif")
q = load_patch(a.split / f"{a.split.name}_reseated", np.asarray(a.origin, np.float32))
ys, xs = np.where(p["v"])
cut = np.s_[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
off, up, ct = off[cut], 10, CT(a.ct, a.cache)      # grid step 20 voxels -> one pixel per 2 voxels
big = lambda z, m=cv2.INTER_LINEAR: cv2.resize(z.astype(np.float32), (z.shape[1] * up, z.shape[0] * up), interpolation=m)


def texture(p):
    """Brightest CT value within 2 voxels of the surface, on the patch grid."""
    g, v, n = p["g"][cut], p["v"][cut], p["n"][cut]
    ok = big(v) > 0.999
    P, M = big(np.where(v[..., None], g, 0))[ok], big(np.where(v[..., None], n, 0))[ok]
    cell, val = np.floor(P[:, ::-1] / (SIDE - 16)).astype(int), np.zeros(len(P), np.float32)
    for b in np.unique(cell, axis=0):             # sample cube by cube
        m, lo = (cell == b).all(1), b * (SIDE - 16) - 8
        cube = ct.read(lo).astype(np.float32)
        val[m] = np.max([map_coordinates(cube, ((P[m] + d * M[m])[:, ::-1] - lo).T, order=1, mode="nearest") for d in (-2, -1, 0, 1, 2)], 0)
    out = np.full(ok.shape, np.nan, np.float32)
    out[ok] = val
    return out


gray, new = texture(p), texture(q)
ok, lim = np.isfinite(gray), np.nanpercentile(np.where(gray > 0, gray, np.nan), [2, 99.5])
k = np.round(np.nan_to_num(off, nan=99))
on = np.abs(np.nan_to_num(off, nan=99) - k) < a.tol
ks = big(np.where(on, k, 99), cv2.INTER_NEAREST)
fig, ax = plt.subplots(1, 3, figsize=(16, 16 / 3 * ok.shape[0] / ok.shape[1] + 0.9), dpi=110)
cm = plt.get_cmap("gray").copy(); cm.set_bad("white")
for e, t in zip(ax, ("traced patch", "winding offset from the seed's sheet", "patch moved back to the seed's sheet")):
    e.set_title(t, fontsize=12); e.set_xticks([]); e.set_yticks([])
ax[0].imshow(gray, cmap=cm, vmin=lim[0], vmax=lim[1])
ax[1].imshow(gray, cmap=cm, vmin=lim[0], vmax=lim[1])
ov = np.zeros(ok.shape + (4,)); col = {0: (0.23, 0.63, 1), 1: (1, 0.55, 0.15), -1: (0.9, 0.25, 0.3)}
for i in np.unique(ks[ok]):
    if i == 99: continue
    ov[ok & (ks == i)] = (*col.get(int(i), (0.6, 0.35, 0.8)), 0.42)
ax[1].imshow(ov)
for i, name in ((0, "0"), (1, "+1"), (-1, "-1"), (2, "2 or more")):
    ax[1].plot([], [], "s", color=col.get(i, (0.6, 0.35, 0.8)), label=name)
ax[1].legend(loc="lower right", fontsize=10, framealpha=0.85)
ax[2].imshow(new, cmap=cm, vmin=lim[0], vmax=lim[1])
fig.tight_layout(); fig.savefig(a.out)
