#!/usr/bin/env python3
"""
Detect calving events in the raw timelapse images.

Needs the outputs of the two preprocessing steps (in the preprocess output folder,
work_dir/preprocess or ../preprocess/output; see deployment.py):
  manifest.csv (+ manifest_meta.json)   buildManifest.py
  glacierMask.json                      createMask.py

How it works
  Pass 1 (slow, once): read every usable raw image at 1/4 resolution, align it to
     the mask's reference frame (phase correlation of edge images, to remove camera
     shake and drift; edges keep this reliable when the sun is low), crop to the ice
     front and store the crop in a cache. Alignment uses the stable-ground mask
     (stableMask.json, drawn with createMask.py --stable) when there is one, so
     that calving cannot disturb it; otherwise the ice front and the strip above
     it (detection.align_region in the config, or --align-region). The raw images are read only once; later runs reuse the
     cache. Interrupted runs resume where they stopped.
  Pass 2 (fast): for every frame t, compare the median of the 3 frames BEFORE
     t with the median of the 3 frames FROM t onwards (same segment only, never
     across a gap). Each frame is first divided by a blurred copy of itself, so
     exposure steps and passing cloud shadows cancel out. Changes that persist
     (ice gone, new ice face, a lasting plume) survive the medians; one-frame
     noise (birds, waves, spray) does not. Pixels that changed by more than
     K_SIGMA x the frame's noise level are grouped into connected areas. Every
     area above the size threshold is kept, so changes at several places in the
     same frame (simultaneous events) are all recorded.
  Events: changed areas above the size threshold (in full-resolution pixels, or
     in m2 when the deployment config gives the image scale) are grouped into
     events when they are close in time and position. Each event gets a
     before/after/difference preview image built from the full-resolution files.

Outputs (in work_dir/autoDetect, or ./output)
  events.csv            one row per detected event (times in UTC, positions and
                        areas in full-resolution pixels of the raw images; areas
                        also in m2 when the scale is known)
  events_hourly.csv     events per clock hour, with hours actually observed and
                        the rate per observed hour (from coverage_hourly.csv)
  frame_scores.csv      per-frame scores (largest changed area), for tuning thresholds
  event_previews/       one image per event: before | after | difference
  detection_meta.json   settings used for this run

Usage
  python detectCalvingEvents.py                       # whole record
  python detectCalvingEvents.py --start 2026-07-29T12:00 --end 2026-07-29T14:00
  python detectCalvingEvents.py --min-area 1200       # re-threshold (pass 2 only, fast)
  python detectCalvingEvents.py --min-area-m2 50      # threshold in m2 (needs the scale)
Thresholds default to the detection section of the deployment config.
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import deployment  # noqa: E402

# =================================================================================
# Config
# =================================================================================
SCALE = 4                       # analyse at 1/4 resolution (JPEG decoder scaling, fast)
READ_FLAG = cv2.IMREAD_REDUCED_GRAYSCALE_4
CROP_MARGIN = 24                # px (at 1/4 scale) kept around the mask's bounding box
MASK_EDGE_PX = -3               # px (1/4 scale) to grow (+) or shrink (-) the mask; shrinking
                                # keeps drifting brash ice at the waterline out of the analysis

# Alignment (camera shake)
ALIGN_STRIP_HEIGHT = 200        # px (1/4 scale) above the mask added to the alignment region
                                # (region = this strip + the ice-front crop)
ALIGN_METHOD = "edges-v2"       # part of the cache key: change it to force a rebuild
STABLE_RAMP_PX = 8              # px (1/4 scale): stable-ground weights fade to 0 over this
                                # distance inside the mask edge, so the edge itself does
                                # not look like a fixed feature to the phase correlation
MAX_SHIFT_PX = 20               # larger shifts (1/4 scale) are treated as failed alignment
MIN_ALIGN_RESPONSE = 0.03       # phase-correlation peak below this = failed alignment

# Change detection
N_BEFORE, N_AFTER = 3, 3        # frames in the before/after medians (need >= 2 each)
MAX_WINDOW_S = 20.0             # before/after frames must be within this time of frame t
FLAT_SIGMA = 15                 # px (1/4 scale): blur used to flatten illumination
MIN_ABS_CHANGE = 0.06           # change threshold is at least a 6% change in normalised
                                # brightness (K_SIGMA x noise otherwise; K_SIGMA and the
                                # minimum area are in the deployment config)

# Grouping flagged frames into events
MERGE_GAP_S = 15.0              # changed areas closer than this in time...
MERGE_DIST_FULLRES_PX = 400     # ...and either this close to the centre of the event's largest area
MERGE_BOX_GAP_FULLRES_PX = 100  # ...or this close to the event's outline so far belong to the
                                # same event (the outline keeps large collapses, their debris
                                # and spreading spray together)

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
    sp = prep_dir / "stableMask.json"
    stable = json.loads(sp.read_text()) if sp.exists() else None
    return meta, mask, m, stable


def stable_region(stable, w, h):
    """Bounding box (1/4 scale) and weights of the stable-ground areas."""
    polys = [np.array(pg, dtype=np.float64) / SCALE for pg in stable["polygons_xy_fullres"]]
    allp = np.vstack(polys)
    x0, y0 = max(0, int(np.floor(allp[:, 0].min()))), max(0, int(np.floor(allp[:, 1].min())))
    x1 = min(w, int(np.ceil(allp[:, 0].max())) + 1)
    y1 = min(h, int(np.ceil(allp[:, 1].max())) + 1)
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    for pg in polys:
        cv2.fillPoly(m, [np.round(pg - [x0, y0]).astype(np.int32)], 1)
    ramp = np.clip(cv2.distanceTransform(m, cv2.DIST_L2, 5) / STABLE_RAMP_PX, 0, 1)
    weight = (ramp * ramp * (3 - 2 * ramp)).astype(np.float32)        # smooth 0 -> 1
    if weight.sum() < 500:
        sys.exit("ERROR: the stable-ground areas are too small to align on; draw larger "
                 "ones (createMask.py --stable) or set detection.align_region: front.")
    return {"mode": "stable", "y0": y0, "y1": y1, "x0": x0, "x1": x1, "weight": weight}


def geometry(mask, full_w, full_h, stable=None):
    """Crop box and masks at 1/4 scale, from the full-res mask polygon. The alignment
    region is the stable-ground areas if `stable` is given, else the ice front and
    the ALIGN_STRIP_HEIGHT strip above it (full image width)."""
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
    if stable is not None:
        align = stable_region(stable, w, h)
    else:
        align = {"mode": "front", "y0": max(0, y0 - ALIGN_STRIP_HEIGHT), "y1": y1,
                 "x0": 0, "x1": w, "weight": None}
    return {"w": w, "h": h, "x0": x0, "x1": x1, "y0": y0, "y1": y1,
            "align": align, "crop_mask": crop_mask}


# =================================================================================
# Pass 1: read, align, crop -> cache
# =================================================================================
_G = {}


def edge_image(gray):
    """Gradient magnitude: alignment on edges ignores changes in light and shadow."""
    a = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 1.5)
    return cv2.magnitude(cv2.Sobel(a, cv2.CV_32F, 1, 0), cv2.Sobel(a, cv2.CV_32F, 0, 1))


def align_image(gray, al):
    """Edge image of the alignment region. With stable-ground weights, the edges are
    made zero-mean inside the areas and faded to zero outside them."""
    e = edge_image(gray[al["y0"]:al["y1"], al["x0"]:al["x1"]])
    w = al["weight"]
    if w is not None:
        e = (e - float((e * w).sum() / w.sum())) * w
    return e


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
    strip = align_image(img, g["align"])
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
    ref_strip = align_image(ref, geo["align"])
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
def _init_pass2(stack_path, crop_mask, before, after, k_sigma, min_blob):
    _G["k_sigma"] = k_sigma
    _G["min_blob"] = min_blob          # smallest area kept (1/4-scale px)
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


_NO_BLOB = (0, np.nan, np.nan, 0, 0, 0, 0, np.nan, np.nan)


def _pass2_one(row):
    """Returns (frame summary, [every changed area >= min_blob]).
    The summary describes the frame's largest area (for frame_scores.csv)."""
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
        return (row, noise, thr, total) + _NO_BLOB, []
    areas = stats[1:, cv2.CC_STAT_AREA]
    k_max = 1 + int(np.argmax(areas))
    keep = [1 + int(j) for j in np.flatnonzero(areas >= _G["min_blob"])]
    info = {}
    for k in set(keep) | {k_max}:
        x, y, w, h, area = stats[k]
        vals = D[y:y + h, x:x + w][lab[y:y + h, x:x + w] == k]
        info[k] = (int(area), float(cents[k][0]), float(cents[k][1]),
                   int(x), int(y), int(w), int(h),
                   float(np.abs(vals).mean()), float(vals.mean()))
    return (row, noise, thr, total) + info[k_max], [(row,) + info[k] for k in keep]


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


BLOB_COLS = ["blob_px", "blob_cx", "blob_cy", "blob_x", "blob_y", "blob_w", "blob_h",
             "blob_mean_abs_change", "blob_mean_change"]


def run_pass2(frames, geo, cache_dir, workers, k_sigma, min_blob):
    """Per-frame scores, and every changed area of at least min_blob (1/4-scale px)."""
    before, after = neighbours(frames)
    todo = sorted(before)
    print(f"Pass 2: scoring {len(todo)} frames ({len(frames) - len(todo)} lack enough "
          "neighbours in their segment, e.g. at gaps) ...")
    t0 = time.time()
    chunks = [todo[i:i + 500] for i in range(0, len(todo), 500)]
    out, blobs = [], []
    with Pool(workers, initializer=_init_pass2,
              initargs=(str(cache_dir / "crops_u8.npy"), geo["crop_mask"], before, after,
                        k_sigma, min_blob)) as pool:
        for res in pool.imap(_pass2_chunk, chunks):
            for summary, bl in res:
                out.append(summary)
                blobs.extend(bl)
    print(f"  done in {time.time() - t0:.0f} s")
    scores = pd.DataFrame(out, columns=["row", "noise", "threshold", "changed_px"] + BLOB_COLS)
    return scores, pd.DataFrame(blobs, columns=["row"] + BLOB_COLS), before, after


def _pass2_chunk(rows):
    return [_pass2_one(r) for r in rows]


# =================================================================================
# Events
# =================================================================================
def to_fullres(scores, geo, mpp_fn=None):
    """1/4-scale crop coordinates -> full-resolution image px (and m2 if mpp_fn is given)."""
    s2 = SCALE * SCALE
    df = scores.copy()
    if "changed_px" in df:
        df["changed_area_px"] = df["changed_px"] * s2
    df["blob_area_px"] = df["blob_px"] * s2
    df["x"] = (df["blob_cx"] + geo["x0"]) * SCALE
    df["y"] = (df["blob_cy"] + geo["y0"]) * SCALE
    df["bbox_x0"] = (df["blob_x"] + geo["x0"]) * SCALE
    df["bbox_y0"] = (df["blob_y"] + geo["y0"]) * SCALE
    df["bbox_x1"] = df["bbox_x0"] + df["blob_w"] * SCALE
    df["bbox_y1"] = df["bbox_y0"] + df["blob_h"] * SCALE
    if mpp_fn is not None:
        df["m_per_px"] = mpp_fn(df["x"].to_numpy())
        df["blob_area_m2"] = df["blob_area_px"] * df["m_per_px"] ** 2
    else:
        df["m_per_px"] = df["blob_area_m2"] = np.nan
    return df


def group_events(bl, sc, before, after, area_col, min_value, row_to_id):
    """Group changed areas into events.

    bl: one row per changed area (several per frame possible), sc: one row per frame.
    Areas with area_col >= min_value are flagged. A flagged area joins an open event
    of the same segment if it is within MERGE_GAP_S of the event's last area, and
    within MERGE_DIST_FULLRES_PX of the centre of the event's largest area or within
    MERGE_BOX_GAP_FULLRES_PX of the event's bounding box so far; otherwise it starts
    a new event. Areas in the same frame far apart therefore become separate events.
    Returns the events table, and bl with an event_id column (0 = not in an event).
    """
    bl = bl.copy()
    bl["event_id"] = 0
    flagged = bl[bl[area_col] >= min_value].sort_values(
        ["t", "blob_area_px"], ascending=[True, False], kind="mergesort")
    events, open_ev = [], []
    for r in flagged.itertuples():
        open_ev = [e for e in open_ev if (r.t - e["t_last"]).total_seconds() <= MERGE_GAP_S]
        hit = None
        for ev in open_ev:
            if ev["segment_id"] != r.segment_id:
                continue
            gx = max(0, r.bbox_x0 - ev["bx1"], ev["bx0"] - r.bbox_x1)
            gy = max(0, r.bbox_y0 - ev["by1"], ev["by0"] - r.bbox_y1)
            if (np.hypot(r.x - ev["x"], r.y - ev["y"]) <= MERGE_DIST_FULLRES_PX
                    or np.hypot(gx, gy) <= MERGE_BOX_GAP_FULLRES_PX):
                hit = ev
                break
        if hit is None:
            hit = {"segment_id": r.segment_id, "idx": [], "anchor_area": -1,
                   "bx0": r.bbox_x0, "by0": r.bbox_y0, "bx1": r.bbox_x1, "by1": r.bbox_y1}
            events.append(hit)
            open_ev.append(hit)
        hit["idx"].append(r.Index)
        hit["t_last"] = r.t
        hit.update(bx0=min(hit["bx0"], r.bbox_x0), by0=min(hit["by0"], r.bbox_y0),
                   bx1=max(hit["bx1"], r.bbox_x1), by1=max(hit["by1"], r.bbox_y1))
        if r.blob_area_px >= hit["anchor_area"]:          # position of the largest area
            hit.update(anchor_area=r.blob_area_px, x=r.x, y=r.y)

    fr = sc.set_index("row")
    rows = []
    for i, ev in enumerate(events, start=1):
        bl.loc[ev["idx"], "event_id"] = i
        g = bl.loc[ev["idx"]]
        per_frame = g.groupby("row")["blob_area_px"].sum().sort_index()   # rows = time order
        peak_row = int(per_frame.index[per_frame.to_numpy() == per_frame.max()][-1])
        first_row, last_row = int(per_frame.index[0]), int(per_frame.index[-1])
        p = g[g["row"] == peak_row]                    # the event's areas in its peak frame
        w = p["blob_area_px"].to_numpy(dtype=float)
        f_first, f_peak, f_last = fr.loc[first_row], fr.loc[peak_row], fr.loc[last_row]
        b_row = before[first_row][-1]                  # last frame before the change
        a_row = after[last_row][-1]                    # last frame of the after window
        x, y = np.average(p["x"], weights=w), np.average(p["y"], weights=w)
        area_m2 = p["blob_area_m2"].sum(min_count=1)
        rows.append({
            "event_id": i,
            "t_start_utc": f_first["t_utc"],
            "t_peak_utc": f_peak["t_utc"],
            "t_end_utc": f_last["t_utc"],
            "duration_s": round((f_last["t"] - f_first["t"]).total_seconds(), 1),
            "n_flagged_frames": len(per_frame),
            "segment_id": int(ev["segment_id"]),
            "peak_frame_id": f_peak["frame_id"],
            "before_frame_id": row_to_id[b_row],
            "after_frame_id": row_to_id[a_row],
            "peak_area_px": int(w.sum()),
            "peak_area_m2": round(float(area_m2), 1) if pd.notna(area_m2) else np.nan,
            "peak_n_areas": len(p),
            "peak_changed_area_px": int(f_peak["changed_area_px"]),
            "peak_mean_abs_change": round(float(np.average(p["blob_mean_abs_change"], weights=w)), 3),
            "peak_mean_change": round(float(np.average(p["blob_mean_change"], weights=w)), 3),
            "x": round(float(x)), "y": round(float(y)),
            "m_per_px": round(float(np.average(p["m_per_px"], weights=w)), 4)
            if p["m_per_px"].notna().all() else np.nan,
            "bbox_x0": int(g["bbox_x0"].min()), "bbox_y0": int(g["bbox_y0"].min()),
            "bbox_x1": int(g["bbox_x1"].max()), "bbox_y1": int(g["bbox_y1"].max()),
            "exposure_change_in_window": bool(fr.loc[per_frame.index, "exposure_change"].any()),
        })
    return pd.DataFrame(rows), bl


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
        m2 = f" ({e.peak_area_m2:,.0f} m2)" if pd.notna(e.peak_area_m2) else ""
        title = (f"Event {e.event_id}  peak {e.t_peak_utc}  area {e.peak_area_px:,} px{m2}  "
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
    deployment.add_config_arg(ap)
    ap.add_argument("--preprocess-dir", type=Path, default=None,
                    help="buildManifest/createMask outputs (default: from the config)")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--cache-dir", type=Path, default=None)
    ap.add_argument("--start", help="only analyse from this UTC time, e.g. 2026-07-29T12:00")
    ap.add_argument("--end", help="only analyse up to this UTC time")
    ap.add_argument("--min-area", type=float, default=None,
                    help="smallest changed area to flag, in full-res px "
                         "(default: detection.min_area_px in the config, else 800)")
    ap.add_argument("--min-area-m2", type=float, default=None,
                    help="smallest changed area to flag, in m2 (needs the scale in the config; "
                         "default: detection.min_area_m2)")
    ap.add_argument("--k-sigma", type=float, default=None,
                    help="change threshold in noise units (default: detection.k_sigma, else 5)")
    ap.add_argument("--align-region", choices=["auto", "stable", "front"], default=None,
                    help="what to align frames on: stable = the stable-ground mask, front = "
                         "the ice front and the strip above it, auto = stable if "
                         "stableMask.json exists (default: detection.align_region, else auto)")
    ap.add_argument("--no-previews", action="store_true")
    ap.add_argument("--rebuild-cache", action="store_true")
    deployment.add_workers_arg(ap)
    args = ap.parse_args()

    cfg = deployment.load(args.config)
    args.workers = deployment.workers(cfg, args.workers)
    P = deployment.paths(cfg)
    prep_dir = args.preprocess_dir or P["preprocess"]
    out_dir = args.out_dir or P["detect"]
    cache_dir = args.cache_dir or P["cache"]
    out_dir.mkdir(parents=True, exist_ok=True)
    det = cfg["detection"]
    k_sigma = float(args.k_sigma if args.k_sigma is not None else det["k_sigma"])
    if args.min_area is not None and args.min_area_m2 is not None:
        sys.exit("ERROR: give --min-area or --min-area-m2, not both.")
    if args.min_area_m2 is not None or (args.min_area is None and det["min_area_m2"] is not None):
        area_col, unit = "blob_area_m2", "m2"
        min_value = float(args.min_area_m2 if args.min_area_m2 is not None else det["min_area_m2"])
    else:
        area_col, unit = "blob_area_px", "px"
        min_value = float(args.min_area if args.min_area is not None else det["min_area_px"])
    mpp_fn = deployment.scale_function(cfg)
    if unit == "m2" and mpp_fn is None:
        sys.exit("ERROR: --min-area-m2 needs the image scale in the deployment config "
                 "(scale.m_per_px or scale.distance_to_front_m).")

    meta, mask, m, stable = load_inputs(prep_dir)
    raw_dir = Path(meta["raw_dir"])
    full_w, full_h = int(mask["image_width"]), int(mask["image_height"])
    align_region = args.align_region or det["align_region"] or "auto"
    if align_region not in ("auto", "stable", "front"):
        sys.exit(f"ERROR: detection.align_region must be auto, stable or front, not "
                 f"'{align_region}'.")
    if align_region == "stable" and stable is None:
        sys.exit(f"ERROR: alignment on stable ground needs {prep_dir / 'stableMask.json'}: "
                 "draw it with preprocess/createMask.py --stable, or use align_region front.")
    use_stable = stable is not None and align_region != "front"
    if use_stable and stable["reference_frame_id"] != mask["reference_frame_id"]:
        sys.exit(f"ERROR: stableMask.json was drawn on {stable['reference_frame_id']} but "
                 f"glacierMask.json on {mask['reference_frame_id']}; redraw the stable-ground "
                 "mask (createMask.py --stable) so both use the same reference frame.")
    geo = geometry(mask, full_w, full_h, stable if use_stable else None)
    al = geo["align"]
    print(f"Raw images: {raw_dir}")
    print(f"Analysis crop (1/{SCALE} scale): x {geo['x0']}-{geo['x1']}, y {geo['y0']}-{geo['y1']}")
    if use_stable:
        print(f"Alignment: on stable ground ({len(stable['polygons_xy_fullres'])} areas, "
              f"x {al['x0']}-{al['x1']}, y {al['y0']}-{al['y1']} at 1/{SCALE} scale)")
    else:
        print(f"Alignment: on the ice front and the strip above it (y {al['y0']}-{al['y1']} at "
              f"1/{SCALE} scale)" + ("; stableMask.json not used (align_region: front)"
                                    if stable is not None else ""))
    print(f"Scale: {deployment.scale_summary(cfg, full_w)}")
    # Smallest area (1/4-scale px) pass 2 must keep so that no area above the threshold is
    # missed; the exact threshold is applied when grouping.
    if unit == "px":
        min_blob = min_value / SCALE ** 2
    else:
        mpp_max = float(np.max(mpp_fn(np.linspace(geo["x0"] * SCALE, geo["x1"] * SCALE, 200))))
        min_blob = min_value / mpp_max ** 2 / SCALE ** 2
    min_blob = max(1.0, 0.999 * min_blob)
    print(f"Flagging changed areas >= {min_value:g} {unit}")

    # All usable frames of the right size, in time order: these are the cache rows
    usable = m[m["usable"] & (m["width"] == full_w) & (m["height"] == full_h)].reset_index(drop=True)
    usable["row"] = np.arange(len(usable))
    key_parts = [list(usable["frame_id"]), mask["polygon_xy_fullres"], SCALE,
                 CROP_MARGIN, ALIGN_STRIP_HEIGHT, ALIGN_METHOD, mask["reference_frame_id"]]
    if use_stable:                       # front alignment keeps the old key (old caches stay valid)
        key_parts += ["stable", stable["polygons_xy_fullres"], STABLE_RAMP_PX]
    key_src = json.dumps(key_parts)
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
    idx = run_pass1(frames, raw_dir, geo, ref_path, cache_dir, args.workers, args.rebuild_cache)
    st = idx.loc[frames["row"]]
    bad_align = int((~st["align_ok"]).sum())
    print(f"Alignment: median |shift| {np.nanmedian(np.hypot(st['dx'], st['dy'])) * SCALE:.1f} full-res px, "
          f"{bad_align} frames failed alignment (excluded)")
    frames = frames[st["align_ok"].values]

    # Pass 2
    scores, blobs, before, after = run_pass2(frames, geo, cache_dir, args.workers, k_sigma,
                                             min_blob)
    fcols = ["row", "frame_id", "t_utc", "t", "segment_id", "exposure_change"]
    sc = scores.merge(frames[fcols], on="row", how="left")
    sc = to_fullres(sc, geo, mpp_fn).sort_values("t").reset_index(drop=True)
    bl = to_fullres(blobs.merge(frames[fcols], on="row", how="left"), geo, mpp_fn)
    row_to_id = dict(zip(usable["row"], usable["frame_id"]))
    sc = sc.merge(idx[["dx", "dy", "align_resp"]], left_on="row", right_index=True, how="left")

    # Events
    events, bl = group_events(bl, sc, before, after, area_col, min_value, row_to_id)
    events.to_csv(out_dir / "events.csv", index=False)
    in_event = bl[bl["event_id"] > 0]
    sc["n_areas_flagged"] = sc["row"].map(in_event.groupby("row").size()).fillna(0).astype(int)
    sc["flagged"] = sc["n_areas_flagged"] > 0
    keep = ["frame_id", "t_utc", "segment_id", "flagged", "n_areas_flagged", "blob_area_px",
            "blob_area_m2", "changed_area_px", "blob_mean_abs_change", "blob_mean_change",
            "x", "y", "bbox_x0", "bbox_y0", "bbox_x1", "bbox_y1", "noise", "threshold",
            "exposure_change", "dx", "dy", "align_resp"]
    sc[keep].round(4).to_csv(out_dir / "frame_scores.csv", index=False)
    multi = int((in_event.groupby("row")["event_id"].nunique() > 1).sum())
    print(f"Flagged areas: {len(in_event)} in {int(sc['flagged'].sum())} frames  ->  "
          f"events: {len(events)}")
    if multi:
        print(f"  {multi} frames show changes at two or more separate places "
              "(each counted as its own event)")

    # Events per observed hour
    cov_p = prep_dir / "coverage_hourly.csv"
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
        "site": cfg["site"], "config": cfg["config_path"],
        "start": args.start, "end": args.end, "n_frames": int(len(frames)),
        "scale": SCALE, "n_before": N_BEFORE, "n_after": N_AFTER, "max_window_s": MAX_WINDOW_S,
        "align_region": al["mode"], "mask_edge_px": MASK_EDGE_PX, "flat_sigma": FLAT_SIGMA, "k_sigma": k_sigma, "min_abs_change": MIN_ABS_CHANGE,
        "min_area": min_value, "min_area_unit": unit,
        "image_scale": deployment.scale_summary(cfg, full_w), "merge_gap_s": MERGE_GAP_S,
        "merge_dist_fullres_px": MERGE_DIST_FULLRES_PX,
        "merge_box_gap_fullres_px": MERGE_BOX_GAP_FULLRES_PX,
        "mask_reference_frame": mask["reference_frame_id"], "n_events": int(len(events)),
    }, indent=2) + "\n")

    if len(events) and not args.no_previews:
        make_previews(events, m, idx, raw_dir, full_w, full_h, out_dir, args.workers)
    print(f"\nResults in {out_dir}: events.csv, events_hourly.csv, frame_scores.csv, event_previews/")


if __name__ == "__main__":
    main()
