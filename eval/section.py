#!/usr/bin/env python3
"""XY cross-sections, one row per region: CT with the ground truth, the traced patch, the part four reruns agree on, and the reseated patch.

    python section.py --root runs --regions REGION_A REGION_B ... --ct REGION_A=https://.../0 ... --out sections.png
The patch of a row is chosen by rule: most nodes on the wrong sheet among the patches that start on the right one. The last row is the patch
with most wrong nodes left after reseating, over all regions; if a region would show that patch, its row shows the next one."""
import argparse, json, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tifffile
from scipy.spatial import cKDTree

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
from evaluate import dense, load, status
from sheet_split import CT, SIDE

ap = argparse.ArgumentParser()
ap.add_argument("--root", type=Path, required=True); ap.add_argument("--regions", nargs="+", required=True); ap.add_argument("--ct", nargs="+", required=True)
ap.add_argument("--cache", type=Path, default=Path("ct_cache")); ap.add_argument("--out", type=Path, required=True); ap.add_argument("--size", type=int, default=220)
a = ap.parse_args()
url, W = dict(x.split("=", 1) for x in a.ct), a.root
COL = {0: "#3aa0ff", 1: "#ff4b33", 2: "#e8d24a", -1: "#ffffff"}


class Region:
    def __init__(self, name):
        self.name, self.S, G = name, json.load(open(W / f"seeds_{name}.json")), np.load(W / f"seeds_{name}_gt.npz")
        self.X, self.N, self.I, self.z0 = G["X"], G["N"], G["I"], self.S["z_range"][0]

    def patch(self, k, run):
        return load(W / run / self.name / "patches" / f"seed_{k}", self.z0)

    def reseated(self, k):
        d = W / "split" / self.name / f"seed_{k}" / f"seed_{k}_reseated"
        return load(d, self.z0) if d.exists() else None

    def counts(self, k):
        """start offset, wrong nodes before, wrong nodes after"""
        t, r = self.patch(k, "new"), self.reseated(k)
        if t is None or r is None:
            return 9.0, 0, 0
        off = tifffile.imread(W / "split" / self.name / f"seed_{k}" / "winding_offset.tif")
        m = self.I == self.S["gt_patch"][k]
        before, after = (status(dense(*q), self.X[m], self.N[m])[0] for q in (t, r))
        return abs(float(off[t[1]][cKDTree(t[0][t[1]]).query(self.S["seeds_xyz"][k])[1]])), int((before == 1).sum()), int((after == 1).sum())


regions = [Region(name) for name in a.regions]
C = {R.name: [R.counts(k) for k in range(len(R.S["seeds_xyz"]))] for R in regions}
_, bad, kbad = max(((c[2], R, k) for R in regions for k, c in enumerate(C[R.name])), key=lambda x: x[0])
rows = []
for R in regions:
    k = int(np.argmax([b if s < 0.4 and (R, i) != (bad, kbad) else -1 for i, (s, b, _) in enumerate(C[R.name])]))
    rows.append((R, k, ""))
    print(R.name, "patch", k, "wrong nodes before, after", C[R.name][k][1:], flush=True)
rows.append((bad, kbad, "  (worst result)"))
print("worst after reseating:", bad.name, kbad, C[bad.name][kbad][1:])
fig, ax = plt.subplots(len(rows), 4, figsize=(16, 4.2 * len(rows)), dpi=100)
for r, (R, k, note) in enumerate(rows):
    m = R.I == R.S["gt_patch"][k]
    X, N, (g, v) = R.X[m], R.N[m], R.patch(k, "new")
    D, T = dense(g, v), cKDTree(X)
    ag = np.sum([cKDTree(dense(*q)).query(D, distance_upper_bound=3)[0] <= 3 if (q := R.patch(k, f"nr{i}")) else np.zeros(len(D), bool) for i in (1, 2, 3, 4)], 0)
    sets = [("traced by GrowPatch (2026-12-21)", D), ("kept where 4 reruns agree", D[ag == 4]), ("reseated by winding phase", dense(*R.reseated(k)))]

    def side(P):                                  # status of surface points, seen from the nearest ground-truth node
        d, i = T.query(P, distance_upper_bound=40)
        ok = np.isfinite(d)
        h = np.zeros(len(P)); h[ok] = np.abs(((P[ok] - X[i[ok]]) * N[i[ok]]).sum(1))
        return np.where(~ok, -1, np.where(d <= 3, 0, np.where((d > 5) & (h > 0.8 * np.where(ok, d, 1)), 1, 2)))

    s, z = side(D), np.rint(D[:, 2]).astype(int)  # slice that shows the step from the right sheet to the wrong one
    b0, b1 = (np.bincount(z[s == i], minlength=z.max() + 1) for i in (0, 1))
    z = int(np.where(b0 >= min(15, b0.max()), b1, -1).argmax())
    on = np.abs(D[:, 2] - z) < 1
    p0, p1 = D[on & (s == 0)][:, :2], D[on & (s == 1)][:, :2]
    mid = p1[cKDTree(p0).query(p1)[0].argmin()] if len(p0) else p1.mean(0)
    x0, y0 = (mid - a.size / 2).astype(int)
    ct, im = CT(url[R.name], a.cache / R.name.split("_")[0]), np.zeros((a.size,) * 2, np.uint8)
    for y in range(0, a.size, SIDE):
        for x in range(0, a.size, SIDE):
            w = ct.read(np.array([z, y0 + y, x0 + x]))[0]
            im[y:y + SIDE, x:x + SIDE] = w[:a.size - y, :a.size - x]
    lo, hi = np.percentile(im[im > 0], [2, 99.5])
    for e in ax[r]:
        e.imshow(im, cmap="gray", vmin=lo, vmax=hi, extent=(x0, x0 + a.size, y0 + a.size, y0), interpolation="bilinear")
        e.set_xticks([]); e.set_yticks([])
    for q, c, w in ((~m, "#b9b9b9", 1.2), (m, "#35c46a", 3)):
        q = q & (np.abs(R.X[:, 2] - z) < 1)
        ax[r, 0].scatter(R.X[q, 0], R.X[q, 1], s=w, c=c, lw=0)
    ax[r, 0].set_ylabel(f"{R.name.split('_')[0]}, seed {k}, z={z}{note}", fontsize=10)
    for e, (title, P) in zip(ax[r, 1:], sets):
        st, q = side(P), np.abs(P[:, 2] - z) < 1
        for i in (-1, 2, 0, 1):
            e.scatter(P[q & (st == i), 0], P[q & (st == i), 1], s=9, c=COL[i], lw=0)
        n = status(P, X, N)[0]
        e.text(0.02, 0.03, f"wrong sheet {100 * (n == 1).sum() / max(1, np.isin(n, (0, 1)).sum()):.0f}%   ground truth covered {100 * (n == 0).mean():.0f}%",
               transform=e.transAxes, fontsize=10, color="w", bbox=dict(fc="k", ec="none", alpha=0.65, pad=3))
    for e, t in zip(ax[r], ["CT and ground truth"] + [t for t, _ in sets]):
        e.set_xlim(x0, x0 + a.size); e.set_ylim(y0 + a.size, y0)
        if r == 0:
            e.set_title(t, fontsize=12)
fig.text(0.5, 0.004, "green: ground-truth sheet of the seed   grey: other ground truth   blue: on that sheet   red: on a neighbouring sheet   yellow: in between   white: no ground truth", ha="center", fontsize=11)
fig.tight_layout(rect=(0, 0.013, 1, 1))
fig.savefig(a.out)
