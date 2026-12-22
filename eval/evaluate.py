#!/usr/bin/env python3
"""Score traced patches, and the pieces made by sheet_split.py, against the hand-checked sheets of ATLAS-15k.

    python evaluate.py --gt seeds_REGION_gt.npz --seeds seeds_REGION.json --run runs/new/REGION/patches \
                       --split split/REGION --reruns runs/nr1/REGION/patches runs/nr2/REGION/patches ... --out result.json

1. Seed sheet. Every seed lies on a known ground-truth patch. For each node of that patch: is the traced surface within 3 voxels (right sheet),
   or 5-40 voxels away along the sheet normal (neighbouring sheet)? Patches that already start on another sheet are listed separately.
2. Offsets. Height of the pieces over the seed's sheet, by winding offset.
3. Pairs. Two nodes of one ground-truth sheet, 200-400 voxels apart: how often is the surface on that sheet at one and off it at the other?
4. Reseated. All patches, also those that start on another sheet, and all nodes of the seed's sheet the traced patch comes within 40 voxels of:
   share on the wrong sheet, and share covered within 3 voxels.
"""
import argparse, json
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import tifffile
from scipy.spatial import cKDTree

UP, NEAR, FAR, REACH = 5, 3.0, 5.0, 40.0       # patch upsampling; voxels: on the sheet, off the sheet, search radius


def load(folder, z0, least=9):
    f = next(iter(sorted(Path(folder).rglob("x.tif"))), None)
    if f is None:
        return None
    g = np.stack([tifffile.imread(f.with_name(f"{c}.tif")).astype(np.float32) for c in "xyz"], -1)
    v = (g[..., 0] > 0) & np.isfinite(g).all(-1)
    g[..., 2] += z0 * v
    return (g, v) if v.sum() >= least else None


def dense(g, v):
    size = (v.shape[1] * UP, v.shape[0] * UP)
    return cv2.resize(np.where(v[..., None], g, 0), size)[cv2.resize(v.astype(np.float32), size) > 0.999]


def status(D, X, N):
    """0: surface on the sheet, 1: on a neighbour, 2: in between, -1: not there; plus the nearest surface point and signed height."""
    d, i = cKDTree(D).query(X, distance_upper_bound=REACH)
    ok = np.isfinite(d)
    P = np.where(ok[:, None], D[np.where(ok, i, 0)], np.nan)
    h = np.nan_to_num(((P - X) * N).sum(1))
    s = np.where(d <= NEAR, 0, np.where((d > FAR) & (np.abs(h) > 0.8 * np.where(ok, d, 1)), 1, 2))
    return np.where(ok, s, -1), P, d


def one(k):
    r = load(a.run / f"seed_{k}", Z0)
    if r is None:
        return None
    (g, v), seed, own = r, np.array(S["seeds_xyz"][k], float), S["gt_patch"][k]
    D, T = dense(g, v), cKDTree(g[v])
    off = tifffile.imread(a.split / f"seed_{k}" / "winding_offset.tif") if a.split else np.zeros(v.shape, np.float32)
    c = np.flatnonzero(I == own)
    s, P, _ = status(D, X[c], N[c])
    m = s >= 0
    c, s, P = c[m], s[m], P[m]
    f = a.split / f"seed_{k}" / f"seed_{k}_reseated" if a.split else None
    new = load(f, Z0) if f and f.exists() else None
    E = dense(*new) if new else np.zeros((0, 3))
    s2 = status(E, X[c], N[c])[0] if len(E) else np.full(len(c), -1)
    vert = T.query(P)[1]
    runs = [load(q / f"seed_{k}", Z0) for q in a.reruns]
    agree = np.sum([cKDTree(dense(*q)).query(P, distance_upper_bound=NEAR)[0] <= NEAR if q else np.zeros(len(P), bool) for q in runs], 0) if runs else np.zeros(len(P))
    out = dict(k=k, start=float(off[v][T.query(seed)[1]]), s=s, off=off[v][vert], agree=agree, height=[], pairs=None, s2=s2, kept=(float(v.sum()), float(new[1].sum()) if new else 0.0))
    if not a.split:
        return out

    n = np.cross(np.gradient(g, axis=1), np.gradient(g, axis=0))[v]
    piece = -np.ones(v.shape, int)
    for j, p in enumerate(x for x in PIECES if x["patch"] == f"seed_{k}"):
        q = load(a.split / f"seed_{k}" / p["piece"], Z0, 1)
        piece[q[1]] = j
        E = dense(*q)
        if len(E) < 50:
            continue
        d, i = cKDTree(E).query(X[c], distance_upper_bound=60.0)
        f = np.isfinite(d)
        e = E[i[f]] - X[c][f]
        al = np.abs((e * N[c][f]).sum(1)) / (d[f] + 1e-9)
        f2 = (al > 0.8) | (d[f] < NEAR)
        if f2.sum() >= 200:                      # height along the patch normal, the direction in which offsets are counted
            w = n[T.query(E[i[f]])[1]]
            out["height"].append((p["winding_offset"], float(np.median((e * w).sum(1)[f2] / (np.linalg.norm(w[f2], axis=1) + 1e-9)))))

    box = ((X >= D.min(0) - REACH) & (X <= D.max(0) + REACH)).all(1)
    c = np.flatnonzero(box)
    s, P, _ = status(D, X[c], N[c])
    m = (s == 0) | (s == 1)
    c, s, L = c[m], s[m], piece[v][T.query(P[m])[1]]
    z = status(E, X[c], N[c])[0] if len(E) else np.full(len(c), -1)
    rng, res = np.random.default_rng(k), np.zeros((3, 2))
    for t in np.unique(I[c]):
        q = np.flatnonzero(I[c] == t)
        if len(q) < 200:
            continue
        i, j = q[rng.integers(0, len(q), (2, 6000))]
        dist = np.linalg.norm(X[c[i]] - X[c[j]], axis=1)
        far, bad = (dist >= 200) & (dist < 400), s[i] != s[j]
        for r_, sel in enumerate((far, far & (L[i] == L[j]) & (L[i] >= 0))):
            res[r_] += len(q) / 6000 * np.array([(sel & bad).sum(), sel.sum()])
        sel = far & np.isin(z[i], (0, 1)) & np.isin(z[j], (0, 1))
        res[2] += len(q) / 6000 * np.array([(sel & (z[i] != z[j])).sum(), sel.sum()])
    out["pairs"] = res
    return out


def table(rows, keep):
    """Wrong-sheet share with a bootstrap over patches, and the share of right-sheet nodes that is kept."""
    c = np.array([[((r["s"] == 1) & keep(r)).sum(), ((r["s"] < 2) & keep(r)).sum(), ((r["s"] == 0) & keep(r)).sum(), (r["s"] == 0).sum()] for r in rows], float)
    rng = np.random.default_rng(0)
    b = np.array([c[rng.integers(0, len(c), len(c))].sum(0) for _ in range(1000)])
    t = c.sum(0)
    return dict(wrong_sheet=round(100 * t[0] / max(t[1], 1), 1), ci95=np.percentile(100 * b[:, 0] / np.maximum(b[:, 1], 1), [2.5, 97.5]).round(1).tolist(),
                right_sheet_kept=round(100 * t[2] / t[3], 1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", required=True); ap.add_argument("--seeds", required=True); ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--split", type=Path); ap.add_argument("--reruns", type=Path, nargs="*", default=[]); ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    S, G = json.load(open(a.seeds)), np.load(a.gt)
    X, N, I, Z0 = G["X"], G["N"], G["I"], S["z_range"][0]
    PIECES = json.load(open(a.split / "pieces.json")) if a.split else []
    with Pool(8) as p:                           # fork: workers see the globals above
        R = [r for r in p.map(one, range(len(S["seeds_xyz"]))) if r and len(r["s"])]
    ok = [r for r in R if abs(r["start"]) < 0.4]
    res = dict(patches=len(R), start_on_other_sheet=len(R) - len(ok), traced=table(ok, lambda r: r["s"] >= 0))
    for n in range(1, len(a.reruns) + 1):
        res[f"agree_{n}_of_{len(a.reruns)}"] = table(ok, lambda r: r["agree"] >= n)
    if a.split:
        for t in (0.2, 0.3, 0.4):
            res[f"split_tol_{t}"] = table(ok, lambda r: np.abs(r["off"]) < t)
        H = np.array([h for r in R for h in r["height"]])
        res["offset_height_vx"] = {f"{int(k):+d}": dict(pieces=int((H[:, 0] == k).sum()), median=round(float(np.median(H[H[:, 0] == k, 1])), 1)) for k in np.unique(H[:, 0])}
        z = H[H[:, 0] != 0]
        res["offset_sign_correct"] = [int((np.sign(z[:, 0]) == np.sign(z[:, 1])).sum()), len(z)]
        q = sum(r["pairs"] for r in R)
        res["pairs_200_400_on_two_sheets"] = dict(traced=round(100 * q[0, 0] / q[0, 1], 1), same_piece=round(100 * q[1, 0] / q[1, 1], 1), reseated=round(100 * q[2, 0] / max(q[2, 1], 1), 1))
        for name, key in (("all_traced", "s"), ("all_reseated", "s2")):
            c = np.array([[(r[key] == 1).sum(), (r[key] == 0).sum(), len(r[key])] for r in R], float)
            b = np.array([c[g].sum(0) for g in np.random.default_rng(0).integers(0, len(c), (1000, len(c)))])
            w, ci = lambda x: 100 * x[..., 0] / (x[..., 0] + x[..., 1]), lambda x: np.percentile(x, [2.5, 97.5]).round(1).tolist()
            t = c.sum(0)
            res[name] = dict(wrong_sheet=round(w(t), 1), ci95=ci(w(b)), covered=round(100 * t[1] / t[2], 1), covered_ci95=ci(100 * b[:, 1] / b[:, 2]))
        res["vertices_after_reseating"] = round(100 * sum(r["kept"][1] for r in R) / sum(r["kept"][0] for r in R), 1)
    print(json.dumps(res, indent=1))
    if a.out:
        a.out.write_text(json.dumps(res, indent=1))
