#!/usr/bin/env python3
"""Keep traced tifxyz patches on one sheet, with the winding-surface model v3.

A patch grown by vc_grow_seg_from_seed can move onto a neighbouring sheet part-way. The model predicts, in every
192^3 cube of CT, a phase that rises by one per winding and is an integer on the recto of every sheet. This tool reads the
phase under the patch and integrates it over the patch grid into a winding offset per vertex. It then
  - moves the vertices along the normal back to the sheet of the seed ("reseated" patch), and
  - cuts the unchanged patch into pieces that each stay on one winding, with the winding offset of every piece.

    python sheet_split.py --patches runs/patches --ct https://.../volume.zarr/0 --ckpt winding_surface_model_v3.pt --out pieces

Output, per input patch <name>:
    <out>/<name>/winding_offset.tif     float32, winding offset of every vertex (nan: not covered)
    <out>/<name>/<name>_reseated/       tifxyz patch moved back to the seed's sheet, same grid as the input
    <out>/<name>/<name>_w+0_0/          tifxyz piece on the starting sheet, same grid as the input
    <out>/<name>/<name>_w-1_0/ ...      pieces on neighbouring sheets
    <out>/pieces.json                   winding offset, area and vertex count of every piece
Offset 0 is the sheet of the seed stored in meta.json when that seed is within two grid steps of the patch, otherwise the most common winding offset.
The sign follows the patch normal (cross product of the grid's column and row directions).
"""
import argparse, json, os, queue, shutil, threading, time, urllib.error, urllib.request, uuid
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import tifffile
import torch
from numcodecs import get_codec
from scipy.ndimage import generic_filter, label, uniform_filter
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve

SIDE, STEP, MARGIN = 192, 128, 24          # cube side, cube lattice, border of a cube that is not used
REACH = np.arange(-40, 41, dtype=np.float32)  # voxels along the normal searched when a vertex is moved back to its sheet


class CT:
    """uint8 zarr v2 array (local path or http), read through an on-disk chunk cache."""

    def __init__(self, url, cache):
        self.url, self.http, self.cache = url.rstrip("/"), url.startswith("http"), Path(cache)
        meta = json.loads(self._get(".zarray"))
        self.shape, self.chunk = meta["shape"], meta["chunks"][0]
        assert meta["dtype"] == "|u1" and len(set(meta["chunks"])) == 1, "expects uint8 data in cubic chunks"
        self.sep = meta.get("dimension_separator", ".")
        self.codec = get_codec(meta["compressor"]) if meta["compressor"] else None
        self.cache.mkdir(parents=True, exist_ok=True)

    def _get(self, key):
        if not self.http:
            p = Path(self.url) / key
            return p.read_bytes() if p.exists() else b""
        for t in range(6):
            try:
                return urllib.request.urlopen(f"{self.url}/{key}", timeout=60).read()
            except urllib.error.HTTPError as e:
                if e.code in (403, 404):
                    return b""              # chunk not stored: outside the mask
            except Exception:
                pass
            time.sleep(2 ** t)
        raise RuntimeError(f"cannot read {self.url}/{key}")

    def fetch(self, k):
        f = self.cache / ".".join(map(str, k))
        if not f.exists():
            tmp = f.with_suffix(f.suffix + f".{uuid.uuid4().hex[:8]}.part")
            tmp.write_bytes(self._get(self.sep.join(map(str, k))))
            os.replace(tmp, f)
        return f

    def read(self, lo):
        """SIDE^3 cube whose first voxel is lo (z, y, x); zero outside the volume."""
        out, c, lo = np.zeros((SIDE,) * 3, np.uint8), self.chunk, np.asarray(lo)
        a, b = np.maximum(lo, 0) // c, (np.minimum(lo + SIDE, self.shape) - 1) // c
        for k in np.ndindex(*np.maximum(b - a + 1, 0)):
            k = a + k
            raw = self.fetch(tuple(int(i) for i in k)).read_bytes()
            if not raw:
                continue
            d = np.frombuffer(self.codec.decode(raw) if self.codec else raw, np.uint8).reshape(c, c, c)
            u, w = np.maximum(k * c, lo), np.minimum(k * c + c, lo + SIDE)
            out[tuple(slice(i, j) for i, j in zip(u - lo, w - lo))] = d[tuple(slice(i, j) for i, j in zip(u - k * c, w - k * c))]
        return out


def load_model(path):
    from vesuvius.neural_tracing.winding_models.atlas_surface.model import AtlasV9Model
    ck = torch.load(path, map_location="cpu", weights_only=True)
    c = ck["cfg"]
    m = AtlasV9Model(init_backbone="none", pooled_phasor_grid=int(c.get("pooled_phasor_grid", 0)),
                     pooled_phasor_max_turns=float(c.get("pooled_phasor_max_turns", 0.55)),
                     vit_attention_mode=str(c.get("vit_attention_mode", "full")),
                     decoder_96_only=bool(c.get("decoder_96_only", False)), ct_norm=str(c.get("ct_norm", "zscore")))
    m.load_state_dict({k.replace("_orig_mod.", "").replace("module.", ""): v for k, v in ck["ema_model"].items()})
    m = m.cuda().eval()
    m.enable_channels_last_3d()
    return m


def phase(model, cube):
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        return model(torch.from_numpy(cube).cuda()[None, None])["phi_192"].float()[0, 0]


def sample(vol, xyz):
    """Trilinear samples of a SIDE^3 field at local x, y, z voxel coordinates."""
    c = torch.from_numpy(((np.atleast_2d(xyz) + 0.5) / (SIDE / 2) - 1).astype(np.float32)).cuda()[None, :, None, None]
    return torch.nn.functional.grid_sample(vol[None, None], c, align_corners=False, padding_mode="border")[0, 0, :, 0, 0].cpu().numpy()


def orientation(vol, xyz, n):
    """The sign of the phase is arbitrary per cube; make it rise along the patch normal."""
    return 1.0 if np.median(sample(vol, xyz + 4 * n) - sample(vol, xyz - 4 * n)) >= 0 else -1.0


def load_patch(path, shift):
    g = np.stack([tifffile.imread(path / f"{c}.tif").astype(np.float32) for c in "xyz"], -1)
    v = (g[..., 0] > 0) & np.isfinite(g).all(-1)
    if v.sum() < 9 or min(v.shape) < 2:
        return None
    g[v] += shift
    n = np.cross(np.gradient(g, axis=1), np.gradient(g, axis=0))
    n = np.nan_to_num(n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9))
    meta = json.loads((path / "meta.json").read_text()) if (path / "meta.json").exists() else {}
    seed = np.asarray(meta["seed"], np.float32) + shift if meta.get("seed") else None
    step = float(np.median(np.linalg.norm(np.diff(g, axis=1), axis=-1)[v[:, 1:] & v[:, :-1]]))
    m = np.stack([uniform_filter(np.where(v, n[..., c], 0), 5, mode="constant") for c in range(3)], -1)
    m = m / (np.linalg.norm(m, axis=-1, keepdims=True) + 1e-9)      # smooth direction: steps between sheets tilt n
    return dict(path=path, g=g, v=v, n=n, m=m, step=step, meta=meta, seed=seed, edges=[], lines=[])


def add_edges(p, lo, vol):
    """Phase differences between grid neighbours, both inside the usable part of this cube."""
    q = p["g"] - lo
    u = p["v"] & ((q >= MARGIN) & (q < SIDE - MARGIN)).all(-1)
    if u.sum() < 4:
        return
    f = np.full(u.shape, np.nan, np.float32)
    s = orientation(vol, q[u], p["n"][u])
    f[u] = sample(vol, q[u]) * s
    i = np.arange(u.size).reshape(u.shape)
    t = q[u][:, None] + REACH[None, :, None] * p["m"][u][:, None]
    line = np.where(((t >= 2) & (t < SIDE - 2)).all(-1), sample(vol, t.reshape(-1, 3)).reshape(t.shape[:2]) * s, np.nan)
    p["lines"].append((i[u], line.astype(np.float16)))
    for a, b, ia, ib in ((f[:-1], f[1:], i[:-1], i[1:]), (f[:, :-1], f[:, 1:], i[:, :-1], i[:, 1:])):
        w = np.isfinite(a) & np.isfinite(b)
        p["edges"].append((ia[w], ib[w], (b - a)[w]))


def integrate(p, root):
    """Winding offset of every vertex relative to root: L1-like least squares over the averaged edge differences."""
    v = p["v"]
    N = v.size
    i, j, d = (np.concatenate(x) for x in zip(*p["edges"]))
    cnt = coo_matrix((np.ones(len(i)), (i, j)), shape=(N, N)).tocsr()
    dif = coo_matrix((d, (i, j)), shape=(N, N)).tocsr()
    cnt = cnt.tocoo()
    r, c, w = cnt.row, cnt.col, np.asarray(dif[cnt.row, cnt.col]).ravel() / cnt.data
    lab = connected_components(coo_matrix((np.ones(len(r)), (r, c)), shape=(N, N)), directed=False)[1]
    keep = np.flatnonzero((lab == lab[root]) & v.ravel())
    at = -np.ones(N, int)
    at[keep] = np.arange(len(keep))
    e = at[r] >= 0
    r, c, w, M, x = at[r[e]], at[c[e]], w[e], len(keep), np.ones(e.sum())
    pin = diags(np.where(np.arange(M) == at[root], 1.0, 1e-9))
    for _ in range(4):
        L = coo_matrix((np.r_[x, x, -x, -x], (np.r_[r, c, r, c], np.r_[r, c, c, r])), shape=(M, M)).tocsr() + pin
        y = spsolve(L.tocsc(), np.bincount(c, x * w, M) - np.bincount(r, x * w, M))
        x = 1 / np.maximum(np.abs(y[c] - y[r] - w), 0.02)
    out = np.full(N, np.nan, np.float32)
    out[keep] = y - y[at[root]]
    return out.reshape(v.shape)


def seed_offset(p, root, ct, model):
    """Winding offset of the patch vertex next to the seed: GrowPatch may already start on a neighbouring sheet."""
    lo = np.round(p["seed"]).astype(int) - SIDE // 2
    vol, q = phase(model, ct.read(lo[::-1])), p["g"] - lo
    near = p["v"] & ((q >= 8) & (q < SIDE - 8)).all(-1) & (np.linalg.norm(p["g"] - p["seed"], axis=-1) < 60)
    near[root] = p["v"][root]
    s = orientation(vol, q[near], p["n"][near])
    at = sample(vol, p["seed"] - lo)[0]
    p["seed_phase"] = float(at - np.round(at))      # 0 on the recto of a sheet, +-0.5 half-way to the next one
    if abs(p["seed_phase"]) > 0.25:
        print(f"{p['path'].name}: WARNING the seed lies between two sheets (phase {p['seed_phase']:+.2f}), check which one is meant", flush=True)
    return float(s * (sample(vol, q[root])[0] - at))


def reseat(p, off):
    """Move every vertex along the normal onto the winding of the seed.

    The model puts the recto of every sheet at an integer phase. In each cube the seed's sheet is the integer closest to
    phase - offset, so the vertex goes to the nearest point of its normal where the phase has that value."""
    N, mid = p["v"].size, len(REACH) // 2
    idx = np.concatenate([a for a, _ in p["lines"]])
    F = np.concatenate([b for _, b in p["lines"]]).astype(np.float32)
    level = F[:, mid] - off.ravel()[idx]
    goal = np.round(level)
    good = np.abs(level - goal) < 0.35
    d = F - goal[:, None]
    up = (d[:, :-1] <= 0) & (d[:, 1:] > 0)          # the phase rises along the normal
    pos = REACH[:-1] + np.where(up, -d[:, :-1] / np.where(up, d[:, 1:] - d[:, :-1], 1), np.inf)
    j = np.abs(pos).argmin(1)
    move = np.where(good, pos[np.arange(len(j)), j], np.inf)
    tot, cnt = (np.bincount(idx, np.where(np.isfinite(move), x, 0), N) for x in (np.nan_to_num(move, posinf=0), np.ones(len(move))))
    t = np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan).reshape(p["v"].shape)
    med = generic_filter(t, lambda x: np.nanmedian(x) if np.isfinite(x).any() else np.nan, 5, mode="constant", cval=np.nan)
    h = p["g"] + np.nan_to_num(np.where(np.abs(t - med) < 6, t, np.nan))[..., None] * p["m"]
    v = np.abs(t - med) < 6
    for _ in range(2):                              # drop vertices that still sit on a step
        bad = np.zeros_like(v)
        for a, b in ((np.s_[:-1], np.s_[1:]), (np.s_[:, :-1], np.s_[:, 1:])):
            w = v[a] & v[b]
            e = w & (np.linalg.norm(h[a] - h[b], axis=-1) > 1.6 * np.linalg.norm(p["g"][a] - p["g"][b], axis=-1).clip(p["step"] * 0.8))
            bad[a] |= e
            bad[b] |= e
        v &= ~bad
    lab, _ = label(v)
    if p["seed"] is not None and v.any():           # the connected part next to the seed
        c = np.unravel_index(np.argmin(np.where(v, np.linalg.norm(h - p["seed"], axis=-1), np.inf)), v.shape)
        v = lab == lab[c]
    return h, v


def cell_area(g, v):
    """Area per vertex in voxel^2: a quarter of every valid quad goes to each of its corners."""
    q = v[:-1, :-1] & v[1:, :-1] & v[:-1, 1:] & v[1:, 1:]
    a = 0.5 * np.linalg.norm(np.cross(g[1:, 1:] - g[:-1, :-1], g[1:, :-1] - g[:-1, 1:]), axis=-1) * q / 4
    out = np.zeros(v.shape)
    for y, x in ((0, 0), (0, 1), (1, 0), (1, 1)):
        out[y:y + a.shape[0], x:x + a.shape[1]] += a
    return out


def write_tifxyz(d, p, g, m, shift, offset, area):
    d.mkdir()
    for c, ch in enumerate("xyz"):
        tifffile.imwrite(d / f"{ch}.tif", np.where(m, g[..., c] - shift[c], -1).astype(np.float32))
    pts = g[m] - shift
    meta = {x: y for x, y in p["meta"].items() if x in ("scale", "target_volume", "type", "format")}
    meta |= dict(uuid=d.name, source="sheet_split", parent=p["meta"].get("uuid", p["path"].name), winding_offset=offset, area_vx2=area, seed_phase=p.get("seed_phase"),
                 bbox=[pts.min(0).tolist(), pts.max(0).tolist()])
    (d / "meta.json").write_text(json.dumps(meta, indent=1))


def write_pieces(p, off, args, shift):
    name, rows, area = p["path"].name, [], cell_area(p["g"], p["v"])
    top = args.out / name
    shutil.rmtree(top, ignore_errors=True)
    top.mkdir(parents=True)
    tifffile.imwrite(top / "winding_offset.tif", off)
    h, ok = reseat(p, off)
    seated = float(cell_area(h, ok).sum())
    if ok.sum() > 9:
        write_tifxyz(top / f"{name}_reseated", p, h, ok, shift, 0, seated)
    lo, hi = (int(np.round(f(off[np.isfinite(off)]))) for f in (np.min, np.max))
    for k in range(lo, hi + 1):
        lab, n = label(np.abs(np.nan_to_num(off, nan=1e9) - k) < args.tol)
        part = sorted(((area[lab == i].sum(), i) for i in range(1, n + 1)), reverse=True)
        for r, (a, i) in enumerate(x for x in part if x[0] >= args.min_area):
            m, piece = lab == i, f"{name}_w{k:+d}_{r}"
            write_tifxyz(top / piece, p, np.where(m[..., None], p["g"], 0), m, shift, k, float(a))
            rows.append(dict(patch=name, piece=piece, winding_offset=k, area_vx2=float(a), vertices=int(m.sum()),
                             offset_spread=float(np.std(off[m]))))
    kept = sum(x["area_vx2"] for x in rows)
    print(f"{name}: reseated {100 * seated / max(area.sum(), 1e-9):.0f}% of the area", end="; ")
    print(f"{len(rows)} pieces, offsets {sorted({x['winding_offset'] for x in rows})}, {100 * kept / max(area.sum(), 1e-9):.0f}% of the area kept", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--patches", type=Path, required=True, help="folder searched for tifxyz patches (x.tif, y.tif, z.tif)")
    ap.add_argument("--ct", required=True, help="full resolution uint8 zarr v2 array, about 8-9.5 um per voxel (url or path)")
    ap.add_argument("--ckpt", required=True, help="winding_surface_model_v3.pt")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache", default="ct_cache", help="folder for downloaded CT chunks")
    ap.add_argument("--tol", type=float, default=0.3, help="a vertex belongs to winding k when |offset - k| < tol (default 0.3)")
    ap.add_argument("--min-area", type=float, default=4000, help="smallest piece to write, voxel^2 (default 4000)")
    ap.add_argument("--origin", type=float, nargs=3, default=(0, 0, 0), metavar=("X", "Y", "Z"),
                    help="position of the patches' coordinate origin in the CT, when they were traced in a crop")
    args = ap.parse_args()
    shift = np.asarray(args.origin, np.float32)
    paths = sorted({f.parent for f in args.patches.rglob("x.tif")})
    P = [p for p in (load_patch(f, shift) for f in paths) if p]
    ct, model = CT(args.ct, args.cache), load_model(args.ckpt)

    need = defaultdict(list)                 # lattice cube -> patches that cross its central STEP^3
    for p in P:
        for b in np.unique(np.floor((p["g"][p["v"]][:, ::-1] + STEP / 2) / STEP).astype(int), axis=0):
            need[tuple(b)].append(p)
    print(f"{len(P)} patches, {len(need)} cubes", flush=True)
    todo, ready = list(need), queue.Queue(12)

    def produce():
        try:
            with ThreadPoolExecutor(8) as ex:
                for i in range(0, len(todo), 32):
                    los = [np.array(b) * STEP - SIDE // 2 for b in todo[i:i + 32]]
                    for item in zip(todo[i:i + 32], los, ex.map(ct.read, los)):
                        ready.put(item)
            ready.put(None)
        except Exception as e:               # hand a read error to the main thread instead of waiting forever
            ready.put(e)

    threading.Thread(target=produce, daemon=True).start()
    t, n = time.time(), 0
    while (item := ready.get()) is not None:
        if isinstance(item, Exception):
            raise item
        b, lo, cube = item
        n += 1
        if cube.max() > 0:
            vol = phase(model, cube)
            for p in need[b]:
                add_edges(p, lo[::-1].astype(np.float32), vol)
        if n % 500 == 0:
            print(f"{n}/{len(todo)} cubes, {time.time() - t:.0f} s", flush=True)

    rows = []
    for p in P:
        if not p["edges"]:
            print(f"{p['path'].name}: no CT under the patch, skipped", flush=True)
            continue
        if p["seed"] is not None:
            dist = np.where(p["v"], np.linalg.norm(p["g"] - p["seed"], axis=-1), np.inf)
            root = np.unravel_index(np.argmin(dist), p["v"].shape)
            if dist[root] > 2 * p["step"]:       # a cropped or cleaned patch can keep the seed of the original trace
                print(f"{p['path'].name}: the seed is {dist[root]:.0f} voxels away from the patch, ignored", flush=True)
                p["seed"] = None
        if p["seed"] is not None:
            off = integrate(p, int(np.ravel_multi_index(root, p["v"].shape))) + seed_offset(p, root, ct, model)
        else:                                # no seed: offset 0 is the most common phase
            off = integrate(p, int(np.flatnonzero(p["v"])[p["v"].sum() // 2]))
            h, e = np.histogram(off[np.isfinite(off)], np.arange(np.nanmin(off) - 0.05, np.nanmax(off) + 0.1, 0.05))
            off -= e[h.argmax()] + 0.025
        rows += write_pieces(p, off, args, shift)
    (args.out / "pieces.json").write_text(json.dumps(rows, indent=1))
    print(f"wrote {len(rows)} pieces from {len(P)} patches in {time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
