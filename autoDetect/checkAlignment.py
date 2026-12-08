#!/usr/bin/env python3
"""
Check how well detectCalvingEvents.py steadied the camera (run it after detection).

Reads the alignment shifts stored in the detection cache (cache_index.csv) and writes,
to <detection output>/alignment_check/:

  alignment_shifts.png     camera shift (x, y; full-res px) and alignment quality over
                           the whole record. Slow drift is normal (tripod settling,
                           temperature); sudden jumps mean the camera was knocked;
                           red marks are frames where alignment failed (left out of
                           detection).
  alignment_examples.jpg   for a few frames: edges compared with the reference frame
                           (cyan = this frame, red = reference, white = both), without
                           and with the alignment correction. Top: the whole alignment
                           area. Bottom: full-resolution close-ups of the sharpest edge
                           in the alignment area and on the ice front, where a shift
                           shows as doubled red/cyan edges. If alignment works, the
                           "aligned" close-ups are white. (The ice front itself changes
                           over time, so it never matches perfectly.)
  alignment_check.csv      per example frame: shift, and how much of the edge
                           mismatch with the reference the correction removed
                           (stable ground, if used, and ice front)

Frames shown: the largest shifts, the largest jumps between consecutive frames, and
frames spread over the record. Choose your own with --frames.

Usage
  python checkAlignment.py
  python checkAlignment.py --frames 108CANON/IMG_6371,109CANON/IMG_0026
  python checkAlignment.py --start 2026-08-02T06:00 --end 2026-08-02T08:00
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import deployment  # noqa: E402
from detectCalvingEvents import (READ_FLAG, SCALE, edge_image, geometry,  # noqa: E402
                                 load_inputs)

N_LARGEST, N_JUMPS, N_SPREAD = 2, 3, 3     # example frames of each kind
PANEL_W = 640                              # width of each panel in the examples image
ZOOM_W, ZOOM_H, ZOOM = 128, 64, 2.5        # close-ups: full-res window and enlargement


def edges(gray, box, sigma=1.0):
    y0, y1, x0, x1 = box
    e = edge_image(gray[y0:y1, x0:x1])
    return cv2.GaussianBlur(e, (0, 0), sigma)


def overlay(e_frame, e_ref):
    """Edges of the frame in cyan and of the reference in red: white where they agree."""
    def norm(e):
        return np.clip(e / (np.percentile(e, 99) + 1e-6) * 255, 0, 255).astype(np.uint8)
    a, b = norm(e_frame), norm(e_ref)
    return cv2.merge([a, a, b])                       # BGR: frame -> blue+green, ref -> red


def mismatch(e_frame, e_ref, weight):
    """Edge mismatch with the reference: 0 = identical edges, ~1.4 = no overlap."""
    a = e_frame / (np.sqrt((e_frame ** 2 * weight).sum() / weight.sum()) + 1e-6)
    b = e_ref / (np.sqrt((e_ref ** 2 * weight).sum() / weight.sum()) + 1e-6)
    return float(np.sqrt(((a - b) ** 2 * weight).sum() / weight.sum()))


def shift(img, dx, dy):
    M = np.float32([[1, 0, -dx], [0, 1, -dy]])
    return cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)


def panel(img, title, w=PANEL_W):
    h = max(1, int(img.shape[0] * w / img.shape[1]))
    p = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    head = np.full((22, w, 3), 255, np.uint8)
    cv2.putText(head, title, (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (20, 20, 20), 1, cv2.LINE_AA)
    return np.vstack([head, p])


def sharpest_point(e, w, box):
    """Full-res (x, y) of the strongest edge area inside the weights (1/4-scale box)."""
    score = cv2.GaussianBlur(e * (w > 0.5), (0, 0), 4)
    yq, xq = np.unravel_index(np.argmax(score), score.shape)
    return int((box[2] + xq) * SCALE), int((box[0] + yq) * SCALE)


def closeup(full_frame, full_ref, centre, dx, dy, title):
    """Full-res edge overlay around `centre`, with the frame shifted back by (dx, dy)."""
    cx, cy = centre
    m = 40
    x0, y0 = cx - ZOOM_W // 2 - m, cy - ZOOM_H // 2 - m
    x1, y1 = x0 + ZOOM_W + 2 * m, y0 + ZOOM_H + 2 * m

    def cut(img):
        H, W = img.shape[:2]
        out = np.zeros((y1 - y0, x1 - x0), np.float32)
        xa, ya, xb, yb = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        out[ya - y0:yb - y0, xa - x0:xb - x0] = img[ya:yb, xa:xb]
        return out
    f = cut(full_frame)
    if dx or dy:
        f = shift(f, dx, dy)
    ef, er = edge_image(f)[m:-m, m:-m], edge_image(cut(full_ref))[m:-m, m:-m]
    o = overlay(ef, er)
    o = cv2.resize(o, (int(ZOOM_W * ZOOM), int(ZOOM_H * ZOOM)), interpolation=cv2.INTER_NEAREST)
    return panel(o, title, w=o.shape[1])


def plot_shifts(sel, out_png, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    fig, ax = plt.subplots(3, 1, figsize=(11, 6.5), sharex=True,
                           gridspec_kw={"height_ratios": [2, 2, 1.3], "hspace": 0.12})
    ok, bad = sel[sel["align_ok"]], sel[~sel["align_ok"]]
    for a, c, lab in [(ax[0], "dx_full", "x shift (px)"), (ax[1], "dy_full", "y shift (px)")]:
        a.plot(ok["t"], ok[c], ".", ms=1.5, color="#257de0", rasterized=True)
        if len(bad):
            a.plot(bad["t"], np.zeros(len(bad)), "|", ms=8, color="#e0402f",
                   label=f"alignment failed ({len(bad)} frames)")
            a.legend(loc="upper right", frameon=False, fontsize=8)
        a.set_ylabel(lab)
        a.grid(color="#e6e6e6", lw=0.8)
    ax[2].plot(sel["t"], sel["align_resp"], ".", ms=1.5, color="#666666", rasterized=True)
    ax[2].set_ylabel("quality\n(peak)")
    ax[2].grid(color="#e6e6e6", lw=0.8)
    loc = mdates.AutoDateLocator()
    ax[2].xaxis.set_major_locator(loc)
    ax[2].xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
    ax[2].set_xlabel("Time (UTC)")
    fig.suptitle(title, x=0.07, ha="left", fontsize=11)
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    deployment.add_config_arg(ap)
    ap.add_argument("--cache-dir", type=Path, default=None,
                    help="detection cache (default: from the config)")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="where to write (default: <detection output>/alignment_check)")
    ap.add_argument("--frames", default="", help="comma-separated frame_ids to show")
    ap.add_argument("--start", help="only from this UTC time, e.g. 2026-08-02T06:00")
    ap.add_argument("--end", help="only up to this UTC time")
    args = ap.parse_args()

    cfg = deployment.load(args.config)
    P = deployment.paths(cfg)
    cache_dir = args.cache_dir or P["cache"]
    out_dir = args.out_dir or P["detect"] / "alignment_check"
    idx_p = cache_dir / "cache_index.csv"
    if not idx_p.exists():
        sys.exit(f"ERROR: {idx_p} not found. Run autoDetect/detectCalvingEvents.py first.")
    out_dir.mkdir(parents=True, exist_ok=True)

    meta, mask, m, stable = load_inputs(P["preprocess"])
    # Which alignment built this cache: from the last detection run, else as the detector
    # would choose now
    dm_p = P["detect"] / "detection_meta.json"
    used = json.loads(dm_p.read_text()).get("align_region") if dm_p.exists() else None
    if used is None:
        used = "stable" if (stable is not None and
                            cfg["detection"]["align_region"] != "front") else "front"
    if used == "stable" and stable is None:
        sys.exit("ERROR: the last detection run aligned on stable ground, but "
                 "stableMask.json is gone. Re-run detection first.")
    full_w, full_h = int(mask["image_width"]), int(mask["image_height"])
    geo = geometry(mask, full_w, full_h, stable if used == "stable" else None)
    al = geo["align"]
    print(f"Alignment used for this cache: {'stable ground' if used == 'stable' else 'ice front'}")

    idx = pd.read_csv(idx_p)
    idx = idx[idx["done"]].merge(m[["frame_id", "path", "t"]], on="frame_id", how="left")
    idx = idx.sort_values("t").reset_index(drop=True)
    if args.start:
        idx = idx[idx["t"] >= pd.Timestamp(args.start.rstrip("Z"))]
    if args.end:
        idx = idx[idx["t"] <= pd.Timestamp(args.end.rstrip("Z"))]
    if idx.empty:
        sys.exit("No cached frames in the selected time range.")
    idx = idx.reset_index(drop=True)
    idx["dx_full"], idx["dy_full"] = idx["dx"] * SCALE, idx["dy"] * SCALE
    ok = idx[idx["align_ok"]]
    jump = np.hypot(ok["dx_full"].diff(), ok["dy_full"].diff())

    # Summary
    print(f"Frames: {len(idx)} ({idx['t'].min()} -> {idx['t'].max()} UTC); "
          f"alignment failed for {int((~idx['align_ok']).sum())}")
    print(f"Shift (full-res px): x {ok['dx_full'].min():.1f} to {ok['dx_full'].max():.1f}, "
          f"y {ok['dy_full'].min():.1f} to {ok['dy_full'].max():.1f}; "
          f"median |shift| {np.median(np.hypot(ok['dx_full'], ok['dy_full'])):.1f}")
    print(f"Jump between consecutive frames: median {jump.median():.2f} px, "
          f"95th percentile {jump.quantile(0.95):.2f} px, max {jump.max():.1f} px")

    plot_shifts(idx, out_dir / "alignment_shifts.png",
                f"{cfg['site'] or 'Camera'}: alignment shifts "
                f"({'stable ground' if used == 'stable' else 'ice front'})")
    print(f"Wrote {out_dir / 'alignment_shifts.png'}")

    # Example frames
    if args.frames:
        ids = [f.strip() for f in args.frames.split(",") if f.strip()]
        missing = [f for f in ids if f not in set(idx["frame_id"])]
        if missing:
            sys.exit(f"ERROR: not in the cache (or time range): {', '.join(missing)}")
        picks = [(f, "chosen") for f in ids]
    else:
        picks = []
        for f in ok.assign(s=np.hypot(ok["dx_full"], ok["dy_full"])).nlargest(N_LARGEST, "s")["frame_id"]:
            picks.append((f, "largest shift"))
        for i in jump.nlargest(N_JUMPS).index:
            picks.append((ok.loc[i, "frame_id"], f"jump {jump[i]:.1f} px"))
        for i in np.linspace(0, len(ok) - 1, N_SPREAD + 2)[1:-1].round().astype(int):
            picks.append((ok.iloc[i]["frame_id"], "spread over record"))
        seen, uniq = set(), []
        for f, why in picks:
            if f not in seen:
                seen.add(f)
                uniq.append((f, why))
        picks = uniq

    raw_dir = Path(meta["raw_dir"])
    ref = cv2.imread(str(raw_dir / m.loc[m["frame_id"] == mask["reference_frame_id"], "path"].iloc[0]),
                     READ_FLAG)
    a_box = (al["y0"], al["y1"], al["x0"], al["x1"])
    f_box = (geo["y0"], geo["y1"], geo["x0"], geo["x1"])
    a_w = al["weight"] if al["weight"] is not None else np.ones((al["y1"] - al["y0"], al["x1"] - al["x0"]), np.float32)
    f_w = geo["crop_mask"].astype(np.float32)
    e_ref_a, e_ref_f = edges(ref, a_box), edges(ref, f_box)
    a_name = "stable ground" if used == "stable" else "alignment strip"
    ref_full = cv2.imread(str(raw_dir / m.loc[m["frame_id"] == mask["reference_frame_id"],
                                              "path"].iloc[0]), cv2.IMREAD_GRAYSCALE)
    pt_a = sharpest_point(e_ref_a, a_w, a_box)
    pt_f = sharpest_point(e_ref_f, f_w, f_box)

    rows, sheets = [], []
    for fid, why in picks:
        r = idx[idx["frame_id"] == fid].iloc[0]
        img = cv2.imread(str(raw_dir / r["path"]), READ_FLAG)
        if img is None:
            print(f"  cannot read {fid}, skipped")
            continue
        dx, dy = (r["dx"], r["dy"]) if r["align_ok"] else (0.0, 0.0)
        alg = shift(img, dx, dy)
        res = {"frame_id": fid, "t_utc": str(r["t"]), "why": why, "align_ok": bool(r["align_ok"]),
               "dx_px": round(r["dx_full"], 2), "dy_px": round(r["dy_full"], 2)}
        tiles = []
        full = cv2.imread(str(raw_dir / r["path"]), cv2.IMREAD_GRAYSCALE)
        zooms = []
        for name, pt in [(a_name, pt_a), ("ice front", pt_f)]:
            zooms += [closeup(full, ref_full, pt, 0, 0, f"{name} close-up: not aligned"),
                      closeup(full, ref_full, pt, dx * SCALE, dy * SCALE,
                              f"{name} close-up: aligned")]
        for name, box, e_ref, w in [(a_name, a_box, e_ref_a, a_w), ("ice front", f_box, e_ref_f, f_w)]:
            e0, e1 = edges(img, box), edges(alg, box)
            mm0, mm1 = mismatch(e0, e_ref, w), mismatch(e1, e_ref, w)
            key = "stable" if name == "stable ground" else ("strip" if name == "alignment strip" else "front")
            res[f"{key}_mismatch_not_aligned"] = round(mm0, 3)
            res[f"{key}_mismatch_aligned"] = round(mm1, 3)
            o0, o1 = overlay(e0, e_ref), overlay(e1, e_ref)
            if name == "stable ground":                 # outline the stable areas
                cnts, _ = cv2.findContours((w > 0).astype(np.uint8), cv2.RETR_EXTERNAL,
                                           cv2.CHAIN_APPROX_SIMPLE)
                for o in (o0, o1):
                    cv2.drawContours(o, cnts, -1, (0, 200, 0), 1)
            tiles += [panel(o0, f"{name}: not aligned (mismatch {mm0:.2f})"),
                      panel(o1, f"{name}: aligned (mismatch {mm1:.2f})")]
        rows.append(res)
        top = np.hstack(tiles[:2])
        bot = np.hstack(zooms)
        w_ = max(top.shape[1], bot.shape[1])
        head = np.full((26, w_, 3), 235, np.uint8)
        cv2.putText(head, f"{fid}  {r['t']:%Y-%m-%d %H:%M:%S} UTC  shift ({r['dx_full']:.1f}, "
                    f"{r['dy_full']:.1f}) px  [{why}]" + ("" if r["align_ok"] else "  ALIGNMENT FAILED"),
                    (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 1, cv2.LINE_AA)
        sheets.append(np.vstack([head, top, bot, np.full((8, w_, 3), 255, np.uint8)]))
    if sheets:
        w_ = max(s.shape[1] for s in sheets)
        sheets = [cv2.copyMakeBorder(s, 0, 0, 0, w_ - s.shape[1], cv2.BORDER_CONSTANT,
                                     value=(255, 255, 255)) for s in sheets]
        cv2.imwrite(str(out_dir / "alignment_examples.jpg"), np.vstack(sheets),
                    [cv2.IMWRITE_JPEG_QUALITY, 90])
        tab = pd.DataFrame(rows)
        tab.to_csv(out_dir / "alignment_check.csv", index=False)
        print(f"Wrote {out_dir / 'alignment_examples.jpg'} ({len(sheets)} frames) and "
              f"{out_dir / 'alignment_check.csv'}")
        print("Edge mismatch with the reference frame (0 = identical; lower after alignment "
              "means the correction works):")
        print(tab.drop(columns=["t_utc"]).to_string(index=False))


if __name__ == "__main__":
    main()
