#!/usr/bin/env python3
"""
Detect calving events in the raw timelapse images.

Needs the outputs of the two preprocessing steps:
  ../preprocess/output/manifest.csv (+ manifest_meta.json)   buildManifest.py
  ../preprocess/output/glacierMask.json                      createMask.py

How it works
  Pass 1 (slow, once): read every usable raw image at 1/4 resolution, align it to
     the mask's reference frame (phase correlation of edge images, from the
     mountains down to the ice front, to remove camera shake and drift; edges
     keep this reliable when the sun is low), crop to the ice front and store the
     crop in a cache. The raw images are read only once; later runs reuse the
     cache. Interrupted runs resume where they stopped.
  Pass 2 (fast): for every frame t, compare the median of the 3 frames BEFORE
     t with the median of the 3 frames FROM t onwards (same segment only, never
     across a gap). Each frame is first divided by a blurred copy of itself, so
     exposure steps and passing cloud shadows cancel out. Changes that persist
     (ice gone, new ice face, a lasting plume) survive the medians; one-frame
     noise (birds, waves, spray) does not. Pixels that changed by more than
     K_SIGMA x the frame's noise level are grouped into connected areas; the
     largest area is the frame's score.
  Events: frames whose largest changed area >= MIN_AREA_FULLRES_PX are grouped
     into events when they are close in time and position. Each event gets a
     before/after/difference preview image built from the full-resolution files.

Outputs (in ./output)
  events.csv            one row per detected event (times in UTC, positions and
                        areas in full-resolution pixels of the raw images)
  events_hourly.csv     events per clock hour, with hours actually observed and
                        the rate per observed hour (from coverage_hourly.csv)
  frame_scores.csv      per-frame scores, for tuning thresholds
  event_previews/       one image per event: before | after | difference
  detection_meta.json   settings used for this run

Usage
  python detectCalvingEvents.py                       # whole record
  python detectCalvingEvents.py --start 2026-07-29T12:00 --end 2026-07-29T14:00
  python detectCalvingEvents.py --min-area 1200       # re-threshold (pass 2 only, fast)
"""

import argparse
import hashlib
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

# =================================================================================
# Config
# =================================================================================
SCRIPT_DIR = Path(__file__).resolve().parent
PREPROCESS_DIR = (SCRIPT_DIR / "../preprocess/output").resolve()
OUT_DIR = SCRIPT_DIR / "output"
CACHE_DIR = SCRIPT_DIR / "cache"

SCALE = 4                       # analyse at 1/4 resolution (JPEG decoder scaling, fast)
READ_FLAG = cv2.IMREAD_REDUCED_GRAYSCALE_4
CROP_MARGIN = 24                # px (at 1/4 scale) kept around the mask's bounding box
MASK_EDGE_PX = -3               # px (1/4 scale) to grow (+) or shrink (-) the mask; shrinking
                                # keeps drifting brash ice at the waterline out of the analysis

# Alignment (camera shake)
ALIGN_STRIP_HEIGHT = 200        # px (1/4 scale) above the mask added to the alignment region
                                # (region = this strip + the ice-front crop)
ALIGN_METHOD = "edges-v2"       # part of the cache key: change it to force a rebuild
MAX_SHIFT_PX = 20               # larger shifts (1/4 scale) are treated as failed alignment
MIN_ALIGN_RESPONSE = 0.03       # phase-correlation peak below this = failed alignment

# Change detection
N_BEFORE, N_AFTER = 3, 3        # frames in the before/after medians (need >= 2 each)
MAX_WINDOW_S = 20.0             # before/after frames must be within this time of frame t
FLAT_SIGMA = 15                 # px (1/4 scale): blur used to flatten illumination
K_SIGMA = 5.0                   # change threshold = K_SIGMA x robust noise of the frame
MIN_ABS_CHANGE = 0.06           # ...but at least a 6% change in normalised brightness
MIN_AREA_FULLRES_PX = 800       # changed area (full-res px) for a frame to be flagged

# Grouping flagged frames into events
MERGE_GAP_S = 15.0              # flagged frames closer than this in time...
MERGE_DIST_FULLRES_PX = 400     # ...and this in position belong to the same event

PREVIEW_MIN_W, PREVIEW_MIN_H = 600, 400   # full-res px window around each event
PREVIEW_PANEL_H = 360


# =================================================================================
# Inputs
# =================================================================================
def load_inputs(prep_dir: Path):
    meta_p, mask_p = prep_dir / "manifest_meta.json", prep_dir / "glacierMask.json"
    for p, step in [(meta_p, "buildManifest.py"), (mask_p, "createMask.py")]:
        if not p.exists():
            sys.exit(f"ERROR: {p} not found. Run preprocess/{step} first.")
    meta = json.loads(meta_p.read_text())
    mask = json.loads(mask_p.read_text())
    m = pd.read_csv(prep_dir / "manifest.csv",
                    usecols=["frame_idx", "frame_id", "path", "t_utc", "segment_id",
                             "usable", "width", "height", "exposure_change"])
    m["t"] = pd.to_datetime(m["t_utc"].str.rstrip("Z"), errors="coerce")
    return meta, mask, m


def geometry(mask, full_w, full_h):
    """Crop box and masks at 1/4 scale, from the full-res mask polygon."""
    w, h = full_w // SCALE, full_h // SCALE
    poly = np.array(mask["polygon_xy_fullres"], dtype=np.float64) / SCALE
    x0 = max(0, int(np.floor(poly[:, 0].min())) - CROP_MARGIN)
    x1 = min(w, int(np.ceil(poly[:, 0].max())) + CROP_MARGIN + 1)
    y0 = max(0, int(np.floor(poly[:, 1].min())) - CROP_MARGIN)
    y1 = min(h, int(np.ceil(poly[:, 1].max())) + CROP_MARGIN + 1)
    crop_mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(crop_mask, [np.round(poly - [x0, y0]).astype(np.int32)], 1)
    if MASK_EDGE_PX:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * abs(MASK_EDGE_PX) + 1,) * 2)
        crop_mask = (cv2.dilate if MASK_EDGE_PX > 0 else cv2.erode)(crop_mask, k)
    a0, a1 = max(0, y0 - ALIGN_STRIP_HEIGHT), y1
    return {"w": w, "h": h, "x0": x0, "x1": x1, "y0": y0, "y1": y1,
            "align_y0": a0, "align_y1": a1, "crop_mask": crop_mask}


# =================================================================================
# Pass 1: read, align, crop -> cache
# =================================================================================
_G = {}


def edge_image(gray):
    """Gradient magnitude: alignment on edges ignores changes in light and shadow."""
    a = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 1.5)
    return cv2.magnitude(cv2.Sobel(a, cv2.CV_32F, 1, 0), cv2.Sobel(a, cv2.CV_32F, 0, 1))


def _init_pass1(ref_strip, geo, stack_path, shape):
    _G["ref"] = ref_strip
    _G["hann"] = cv2.createHanningWindow(ref_strip.shape[::-1], cv2.CV_32F)
    _G["geo"] = geo
    _G["stack"] = np.load(stack_path, mmap_mode="r+")
    assert _G["stack"].shape == shape


def _pass1_one(job):
    row, path = job
    g = _G["geo"]
    img = cv2.imread(path, READ_FLAG)
    if img is None or img.shape != (g["h"], g["w"]):
        return row, np.nan, np.nan, 0.0, False
    strip = edge_image(img[g["align_y0"]:g["align_y1"]])
    # phaseCorrelate modifies its inputs in place (OpenCV 4.11): always pass copies,
    # or the shared reference degrades with every call.
    (dx, dy), resp = cv2.phaseCorrelate(_G["ref"].copy(), strip, _G["hann"].copy())
    ok = abs(dx) <= MAX_SHIFT_PX and abs(dy) <= MAX_SHIFT_PX and resp >= MIN_ALIGN_RESPONSE
    if ok:
        # img is the reference shifted by (dx, dy): shift back, then crop
        M = np.float32([[1, 0, -dx], [0, 1, -dy]])
        aligned = cv2.warpAffine(img, M, (g["w"], g["h"]), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_REPLICATE)
        _G["stack"][row] = aligned[g["y0"]:g["y1"], g["x0"]:g["x1"]]
    return row, float(dx), float(dy), float(resp), bool(ok)


def run_pass1(frames, raw_dir, geo, ref_path, cache_dir, workers, rebuild):
    """Fill the cache for `frames` (rows of the full usable-frame list)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    stack_path = cache_dir / "crops_u8.npy"
    index_path = cache_dir / "cache_index.csv"
    shape = (frames.attrs["n_total"], geo["y1"] - geo["y0"], geo["x1"] - geo["x0"])
    key = frames.attrs["cache_key"]

    meta_path = cache_dir / "cache_meta.json"
    valid = (not rebuild and stack_path.exists() and index_path.exists()
             and meta_path.exists() and json.loads(meta_path.read_text()).get("key") == key)
    if not valid:
        print(f"Creating cache {stack_path} {shape} "
              f"({np.prod(shape) / 1e9:.1f} GB) ...")
        np.lib.format.open_memmap(stack_path, mode="w+", dtype=np.uint8, shape=shape).flush()
        idx = pd.DataFrame({"frame_id": frames.attrs["all_frame_ids"], "done": False,
                            "dx": np.nan, "dy": np.nan, "align_resp": np.nan,
                            "align_ok": False})
        idx.to_csv(index_path, index=False)
        meta_path.write_text(json.dumps({"key": key, "shape": shape}, indent=2))
    idx = pd.read_csv(index_path)

    todo = frames[~idx.loc[frames["row"], "done"].values]
    if todo.empty:
        print(f"Pass 1: all {len(frames)} frames already cached.")
        return idx

    ref = cv2.imread(str(ref_path), READ_FLAG)
    ref_strip = edge_image(ref[geo["align_y0"]:geo["align_y1"]])
    jobs = [(int(r), str(raw_dir / p)) for r, p in zip(todo["row"], todo["path"])]
    print(f"Pass 1: reading {len(jobs)} raw images with {workers} workers "
          f"({len(frames) - len(jobs)} already cached) ...")
    t0, done, last_save = time.time(), 0, time.time()
    with Pool(workers, initializer=_init_pass1,
              initargs=(ref_strip, geo, str(stack_path), shape)) as pool:
        for row, dx, dy, resp, ok in pool.imap_unordered(_pass1_one, jobs, chunksize=16):
            idx.loc[row, ["done", "dx", "dy", "align_resp", "align_ok"]] = [True, dx, dy, resp, ok]
            done += 1
            if time.time() - last_save > 30 or done == len(jobs):
                idx.to_csv(index_path, index=False)
                last_save = time.time()
                rate = done / (time.time() - t0)
                eta = (len(jobs) - done) / rate / 60
                print(f"  {done}/{len(jobs)}  {rate:.1f} img/s  ~{eta:.0f} min left", flush=True)
    idx.to_csv(index_path, index=False)
    return idx


# =================================================================================
# Pass 2: change scores from the cache
# =================================================================================
def _init_pass2(stack_path, crop_mask, before, after, k_sigma):
    _G["k_sigma"] = k_sigma
    _G["stack"] = np.load(stack_path, mmap_mode="r")
    _G["mask"] = crop_mask.astype(bool)
    _G["mask_sub"] = _G["mask"][::2, ::2]
    _G["before"], _G["after"] = before, after
    _G["kernel"] = np.ones((3, 3), np.uint8)
    _G["norm_cache"] = {}


def _norm(row):
    c = _G["norm_cache"]
    if row not in c:
        f = _G["stack"][row].astype(np.float32)
        c[row] = f / (cv2.GaussianBlur(f, (0, 0), FLAT_SIGMA) + 1.0)
        if len(c) > 64:
            for k in sorted(c)[:32]:
                del c[k]
    return c[row]


def _median(rows):
    a = [_norm(r) for r in rows]
    if len(a) == 2:
        return 0.5 * (a[0] + a[1])
    x, y, z = a
    return np.maximum(np.minimum(x, y), np.minimum(np.maximum(x, y), z))


def _pass2_one(row):
    b, a = _G["before"][row], _G["after"][row]
    D = _median(a) - _median(b)
    d = D[::2, ::2][_G["mask_sub"]]
    noise = 1.4826 * float(np.median(np.abs(d - np.median(d))))
    thr = max(_G["k_sigma"] * noise, MIN_ABS_CHANGE)
    changed = ((np.abs(D) > thr) & _G["mask"]).astype(np.uint8)
    changed = cv2.morphologyEx(changed, cv2.MORPH_OPEN, _G["kernel"])
    n, lab, stats, cents = cv2.connectedComponentsWithStats(changed, connectivity=8)
    total = int(changed.sum())
    if n <= 1:
        return row, noise, thr, total, 0, np.nan, np.nan, 0, 0, 0, 0, np.nan, np.nan
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h, area = stats[k]
    blob = lab == k
    mean_abs = float(np.abs(D[blob]).mean())
    signed = float(D[blob].mean())
    return (row, noise, thr, total, int(area), float(cents[k][0]), float(cents[k][1]),
            int(x), int(y), int(w), int(h), mean_abs, signed)


def neighbours(frames):
    """Before/after rows for each frame, same segment, within MAX_WINDOW_S."""
    rows = frames["row"].to_numpy()
    seg = frames["segment_id"].to_numpy()
    t = frames["t"].to_numpy().astype("datetime64[ms]").astype(np.int64) / 1000.0
    before, after = {}, {}
    n = len(rows)
    for i in range(n):
        b = [j for j in range(i - 1, max(-1, i - 1 - N_BEFORE), -1)
             if seg[j] == seg[i] and t[i] - t[j] <= MAX_WINDOW_S][::-1]
        a = [j for j in range(i, min(n, i + N_AFTER))
             if seg[j] == seg[i] and t[j] - t[i] <= MAX_WINDOW_S]
        if len(b) >= 2 and len(a) >= 2:
            before[int(rows[i])] = [int(rows[j]) for j in b]
            after[int(rows[i])] = [int(rows[j]) for j in a]
    return before, after


def run_pass2(frames, geo, cache_dir, workers, k_sigma):
    before, after = neighbours(frames)
    todo = sorted(before)
    print(f"Pass 2: scoring {len(todo)} frames ({len(frames) - len(todo)} lack enough "
          "neighbours in their segment, e.g. at gaps) ...")
    t0 = time.time()
    chunks = [todo[i:i + 500] for i in range(0, len(todo), 500)]
    out = []
    with Pool(workers, initializer=_init_pass2,
              initargs=(str(cache_dir / "crops_u8.npy"), geo["crop_mask"], before, after,
                        k_sigma)) as pool:
        for res in pool.imap(_pass2_chunk, chunks):
            out.extend(res)
    print(f"  done in {time.time() - t0:.0f} s")
    cols = ["row", "noise", "threshold", "changed_px", "blob_px", "blob_cx", "blob_cy",
            "blob_x", "blob_y", "blob_w", "blob_h", "blob_mean_abs_change", "blob_mean_change"]
    return pd.DataFrame(out, columns=cols), before, after


def _pass2_chunk(rows):
    return [_pass2_one(r) for r in rows]


# =================================================================================
# Events
# =================================================================================
def to_fullres(scores, geo):
    s2 = SCALE * SCALE
    df = scores.copy()
    df["changed_area_px"] = df["changed_px"] * s2
    df["blob_area_px"] = df["blob_px"] * s2
    df["x"] = (df["blob_cx"] + geo["x0"]) * SCALE
    df["y"] = (df["blob_cy"] + geo["y0"]) * SCALE
    df["bbox_x0"] = (df["blob_x"] + geo["x0"]) * SCALE
    df["bbox_y0"] = (df["blob_y"] + geo["y0"]) * SCALE
    df["bbox_x1"] = df["bbox_x0"] + df["blob_w"] * SCALE
    df["bbox_y1"] = df["bbox_y0"] + df["blob_h"] * SCALE
    return df


def group_events(sc, before, after, min_area, row_to_id):
    flagged = sc[sc["blob_area_px"] >= min_area].sort_values("t")
    events, open_ev = [], []
    for r in flagged.itertuples():
        hit = None
        for ev in open_ev:
            if (ev["segment_id"] == r.segment_id
                    and (r.t - ev["t_last"]).total_seconds() <= MERGE_GAP_S
                    and np.hypot(r.x - ev["x"], r.y - ev["y"]) <= MERGE_DIST_FULLRES_PX):
                hit = ev
                break
        if hit is None:
            hit = {"segment_id": r.segment_id, "rows": [], "t_first": r.t}
            events.append(hit)
            open_ev.append(hit)
        hit["rows"].append(r.Index)
        hit["t_last"] = r.t
        if r.blob_area_px >= hit.get("peak_area", -1):
            hit.update(peak_area=r.blob_area_px, x=r.x, y=r.y, peak_index=r.Index)
        open_ev = [e for e in open_ev if (r.t - e["t_last"]).total_seconds() <= MERGE_GAP_S]

    rows = []
    for i, ev in enumerate(events, start=1):
        g = sc.loc[ev["rows"]]
        p = sc.loc[ev["peak_index"]]
        first, last = g.iloc[0], g.iloc[-1]
        b_row = before[int(first["row"])][-1]          # last frame before the change
        a_row = after[int(last["row"])][-1]            # last frame of the after window
        rows.append({
            "event_id": i,
            "t_start_utc": first["t_utc"],
            "t_peak_utc": p["t_utc"],
            "t_end_utc": last["t_utc"],
            "duration_s": round((last["t"] - first["t"]).total_seconds(), 1),
            "n_flagged_frames": len(g),
            "segment_id": int(ev["segment_id"]),
            "peak_frame_id": p["frame_id"],
            "before_frame_id": row_to_id[b_row],
            "after_frame_id": row_to_id[a_row],
            "peak_area_px": int(p["blob_area_px"]),
            "peak_changed_area_px": int(p["changed_area_px"]),
            "peak_mean_abs_change": round(float(p["blob_mean_abs_change"]), 3),
            "peak_mean_change": round(float(p["blob_mean_change"]), 3),
            "x": round(float(p["x"])), "y": round(float(p["y"])),
            "bbox_x0": int(g["bbox_x0"].min()), "bbox_y0": int(g["bbox_y0"].min()),
            "bbox_x1": int(g["bbox_x1"].max()), "bbox_y1": int(g["bbox_y1"].max()),
            "exposure_change_in_window": bool(g["exposure_change"].any()),
        })
    return pd.DataFrame(rows)


# =================================================================================
# Previews
# =================================================================================
def _read_window(path, x0, y0, x1, y1, shift):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        return None
    H, W = img.shape[:2]
    sx, sy = int(round(shift[0])), int(round(shift[1]))
    xa, ya = max(0, x0 + sx), max(0, y0 + sy)
    xb, yb = min(W, x1 + sx), min(H, y1 + sy)
    out = np.zeros((y1 - y0, x1 - x0, 3), np.uint8)
    out[ya - (y0 + sy):yb - (y0 + sy), xa - (x0 + sx):xb - (x0 + sx)] = img[ya:yb, xa:xb]
    return out


def _preview_job(job):
    (eid, title, b_path, a_path, b_shift, a_shift, win, box, out_path) = job
    x0, y0, x1, y1 = win
    b = _read_window(b_path, x0, y0, x1, y1, b_shift)
    a = _read_window(a_path, x0, y0, x1, y1, a_shift)
    if b is None or a is None:
        return eid, False
    diff = cv2.absdiff(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), cv2.cvtColor(b, cv2.COLOR_BGR2GRAY))
    diff = cv2.applyColorMap(cv2.convertScaleAbs(diff, alpha=3.0), cv2.COLORMAP_INFERNO)
    s = PREVIEW_PANEL_H / (y1 - y0)
    panels = []
    for img, label in [(b, "before"), (a, "after"), (diff, "difference x3")]:
        p = cv2.resize(img, (int((x1 - x0) * s), PREVIEW_PANEL_H), interpolation=cv2.INTER_AREA)
        bx0, by0, bx1, by1 = [int((v - o) * s) for v, o in zip(box, (x0, y0, x0, y0))]
        cv2.rectangle(p, (bx0, by0), (bx1, by1), (0, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(p, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        panels.append(p)
    sheet = np.hstack([np.pad(p, ((0, 0), (0, 4), (0, 0)), constant_values=255) for p in panels])
    head = np.full((34, sheet.shape[1], 3), 255, np.uint8)
    cv2.putText(head, title, (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (25, 25, 25), 1, cv2.LINE_AA)
    cv2.imwrite(out_path, np.vstack([head, sheet]), [cv2.IMWRITE_JPEG_QUALITY, 88])
    return eid, True


def make_previews(events, m, idx, raw_dir, full_w, full_h, out_dir, workers):
    pdir = out_dir / "event_previews"
    pdir.mkdir(parents=True, exist_ok=True)
    for old in pdir.glob("event_*.jpg"):
        old.unlink()
    path_of = dict(zip(m["frame_id"], m["path"]))
    shift_of = {f: (dx * SCALE, dy * SCALE)
                for f, dx, dy in zip(idx["frame_id"], idx["dx"], idx["dy"])}
    jobs = []
    for e in events.itertuples():
        bw, bh = e.bbox_x1 - e.bbox_x0, e.bbox_y1 - e.bbox_y0
        ww = max(PREVIEW_MIN_W, int(bw * 2.5))
        wh = max(PREVIEW_MIN_H, int(bh * 2.5), int(ww / 1.6))
        ww = max(ww, int(wh * 1.5))
        cx, cy = (e.bbox_x0 + e.bbox_x1) // 2, (e.bbox_y0 + e.bbox_y1) // 2
        x0 = int(np.clip(cx - ww // 2, 0, max(0, full_w - ww)))
        y0 = int(np.clip(cy - wh // 2, 0, max(0, full_h - wh)))
        win = (x0, y0, min(full_w, x0 + ww), min(full_h, y0 + wh))
        title = (f"Event {e.event_id}  peak {e.t_peak_utc}  area {e.peak_area_px:,} px  "
                 f"({e.before_frame_id} -> {e.after_frame_id})")
        jobs.append((e.event_id, title,
                     str(raw_dir / path_of[e.before_frame_id]), str(raw_dir / path_of[e.after_frame_id]),
                     shift_of[e.before_frame_id], shift_of[e.after_frame_id], win,
                     (e.bbox_x0, e.bbox_y0, e.bbox_x1, e.bbox_y1),
                     str(pdir / f"event_{e.event_id:04d}.jpg")))
    print(f"Writing {len(jobs)} event previews to {pdir} ...")
    with Pool(workers) as pool:
        ok = sum(r for _, r in pool.imap_unordered(_preview_job, jobs))
    print(f"  {ok} written")


# =================================================================================
# Main
# =================================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preprocess-dir", type=Path, default=PREPROCESS_DIR)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    ap.add_argument("--start", help="only analyse from this UTC time, e.g. 2026-07-29T12:00")
    ap.add_argument("--end", help="only analyse up to this UTC time")
    ap.add_argument("--min-area", type=float, default=MIN_AREA_FULLRES_PX,
                    help="changed area (full-res px) to flag a frame (default %(default)s)")
    ap.add_argument("--k-sigma", type=float, default=K_SIGMA,
                    help="change threshold in noise units (default %(default)s)")
    ap.add_argument("--no-previews", action="store_true")
    ap.add_argument("--rebuild-cache", action="store_true")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = ap.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    meta, mask, m = load_inputs(args.preprocess_dir)
    raw_dir = Path(meta["raw_dir"])
    full_w, full_h = int(mask["image_width"]), int(mask["image_height"])
    geo = geometry(mask, full_w, full_h)
    print(f"Raw images: {raw_dir}")
    print(f"Analysis crop (1/{SCALE} scale): x {geo['x0']}-{geo['x1']}, y {geo['y0']}-{geo['y1']}; "
          f"alignment strip y {geo['align_y0']}-{geo['align_y1']}")

    # All usable frames of the right size, in time order: these are the cache rows
    usable = m[m["usable"] & (m["width"] == full_w) & (m["height"] == full_h)].reset_index(drop=True)
    usable["row"] = np.arange(len(usable))
    key_src = json.dumps([list(usable["frame_id"]), mask["polygon_xy_fullres"], SCALE,
                          CROP_MARGIN, ALIGN_STRIP_HEIGHT, ALIGN_METHOD,
                          mask["reference_frame_id"]])
    frames = usable
    if args.start:
        frames = frames[frames["t"] >= pd.Timestamp(args.start.rstrip("Z"))]
    if args.end:
        frames = frames[frames["t"] <= pd.Timestamp(args.end.rstrip("Z"))]
    frames = frames.copy()
    frames.attrs.update(n_total=len(usable), all_frame_ids=list(usable["frame_id"]),
                        cache_key=hashlib.sha1(key_src.encode()).hexdigest())
    if frames.empty:
        sys.exit("No usable frames in the selected time range.")
    print(f"Frames to analyse: {len(frames)} ({frames['t'].min()} -> {frames['t'].max()} UTC)")

    ref_row = m[m["frame_id"] == mask["reference_frame_id"]]
    ref_path = raw_dir / ref_row["path"].iloc[0]

    # Pass 1
    idx = run_pass1(frames, raw_dir, geo, ref_path, args.cache_dir, args.workers, args.rebuild_cache)
    st = idx.loc[frames["row"]]
    bad_align = int((~st["align_ok"]).sum())
    print(f"Alignment: median |shift| {np.nanmedian(np.hypot(st['dx'], st['dy'])) * SCALE:.1f} full-res px, "
          f"{bad_align} frames failed alignment (excluded)")
    frames = frames[st["align_ok"].values]

    # Pass 2
    scores, before, after = run_pass2(frames, geo, args.cache_dir, args.workers, args.k_sigma)
    sc = scores.merge(frames[["row", "frame_id", "t_utc", "t", "segment_id", "exposure_change"]],
                      on="row", how="left")
    sc = to_fullres(sc, geo).sort_values("t").reset_index(drop=True)
    row_to_id = dict(zip(usable["row"], usable["frame_id"]))
    sc = sc.merge(idx[["dx", "dy", "align_resp"]], left_on="row", right_index=True, how="left")
    sc["flagged"] = sc["blob_area_px"] >= args.min_area
    keep = ["frame_id", "t_utc", "segment_id", "flagged", "blob_area_px", "changed_area_px",
            "blob_mean_abs_change", "blob_mean_change", "x", "y", "bbox_x0", "bbox_y0",
            "bbox_x1", "bbox_y1", "noise", "threshold", "exposure_change", "dx", "dy", "align_resp"]
    sc[keep].round(4).to_csv(out_dir / "frame_scores.csv", index=False)

    # Events
    events = group_events(sc, before, after, args.min_area, row_to_id)
    events.to_csv(out_dir / "events.csv", index=False)
    print(f"Flagged frames: {int(sc['flagged'].sum())}  ->  events: {len(events)}")

    # Events per observed hour
    cov_p = args.preprocess_dir / "coverage_hourly.csv"
    if cov_p.exists() and len(events):
        cov = pd.read_csv(cov_p)
        hrs = pd.to_datetime(events["t_peak_utc"].str.rstrip("Z")).dt.strftime("%Y-%m-%dT%H:00Z")
        cnt = hrs.value_counts().rename("n_events")
        cov = cov.merge(cnt, left_on="hour_start_utc", right_index=True, how="left")
        cov["n_events"] = cov["n_events"].fillna(0).astype(int)
        lo, hi = frames["t"].min().floor("h"), frames["t"].max()
        ht = pd.to_datetime(cov["hour_start_utc"].str.rstrip("Z"))
        cov = cov[(ht >= lo) & (ht <= hi)]
        cov["events_per_observed_h"] = (cov["n_events"] / cov["observed_h"].where(
            cov["observed_h"] >= 0.05)).round(2)
        cov[["hour_start_utc", "observed_h", "coverage_pct", "n_events",
             "events_per_observed_h"]].to_csv(out_dir / "events_hourly.csv", index=False)
        tot_h = cov["observed_h"].sum()
        print(f"Observed {tot_h:.1f} h in the analysed period: "
              f"{len(events) / max(tot_h, 1e-9):.2f} events per observed hour")

    (out_dir / "detection_meta.json").write_text(json.dumps({
        "run": pd.Timestamp.now().isoformat(timespec="seconds"),
        "start": args.start, "end": args.end, "n_frames": int(len(frames)),
        "scale": SCALE, "n_before": N_BEFORE, "n_after": N_AFTER, "max_window_s": MAX_WINDOW_S,
        "mask_edge_px": MASK_EDGE_PX, "flat_sigma": FLAT_SIGMA, "k_sigma": args.k_sigma, "min_abs_change": MIN_ABS_CHANGE,
        "min_area_fullres_px": args.min_area, "merge_gap_s": MERGE_GAP_S,
        "merge_dist_fullres_px": MERGE_DIST_FULLRES_PX,
        "mask_reference_frame": mask["reference_frame_id"], "n_events": int(len(events)),
    }, indent=2) + "\n")

    if len(events) and not args.no_previews:
        make_previews(events, m, idx, raw_dir, full_w, full_h, out_dir, args.workers)
    print(f"\nResults in {out_dir}: events.csv, events_hourly.csv, frame_scores.csv, event_previews/")


if __name__ == "__main__":
    main()
