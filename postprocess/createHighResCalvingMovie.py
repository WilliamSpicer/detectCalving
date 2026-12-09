#!/usr/bin/env python3
"""
High-resolution movie of the reviewed calving events, with UTC timestamps.

For each event (in time order):
  - a 1-second title card: event number, calving style, UTC time, size;
  - the images from CONTEXT_BEFORE frames before the change to CONTEXT_AFTER
    frames after it (never across a gap), at high resolution, steadied using
    the detection alignment, with a box around the event (or the refined
    location you clicked during review);
  - an enlarged full-resolution inset of the event area (top right), so small
    ice falls are visible;
  - the UTC time and image name on every frame.

Needs: events_reviewed.csv (from manualReviewCalving.py). Extra calving events added
during review (events_reviewed_extra.csv) are shown in their event's window: listed in
the title, and marked with a purple diamond from the frame where they happen. A window is
included if its main label or any of its extras is a calving style asked for, so a window
labelled false positive that contains an extra calving event is included too.
Use --source detected to make a movie of the detected events before reviewing.

Usage
  python createHighResCalvingMovie.py                       # reviewed calving events
  python createHighResCalvingMovie.py --styles sheet_collapse,stack_topple
  python createHighResCalvingMovie.py --source detected --min-area 1500
  python createHighResCalvingMovie.py --height 1080         # smaller file
  Add --config FILE to choose the deployment (see deployment.py).

Outputs (in work_dir/postprocess, or ./output)
  calving_events_highres.mp4          the movie
  calving_events_highres_index.csv    each calving event (main and extra): where its
                                      window starts and when it happens in the movie (s)
  With --styles the names get the styles as a suffix, e.g.
  calving_events_highres_sheet_collapse_stack_topple.mp4 (+ _index.csv).
"""

import argparse
import os
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import videoTools as vt

CONTEXT_BEFORE = 5        # images before the last pre-event image
CONTEXT_AFTER = 10        # images after the first post-event image
CARD_SECONDS = 1.0
NOT_CALVING = {"", "false_positive", "unsure"}
INSET_FRAC = 1 / 3        # inset width as a fraction of the video width
MIN_INSET_ZOOM = 1.5      # only show the inset when it enlarges the event at least this much
MIN_WIN_W, MIN_WIN_H = 600, 400   # full-res px around the event for the inset
BOX_COLOR = (40, 40, 255)
EXTRA_COLOR = (255, 80, 255)


# ---------------------------------------------------------------- geometry
def event_window(e, full_w, full_h):
    """Full-res crop (3:2) around the event for the inset."""
    bw, bh = e["bbox_x1"] - e["bbox_x0"], e["bbox_y1"] - e["bbox_y0"]
    ww = max(MIN_WIN_W, bw * 2.5)
    wh = max(MIN_WIN_H, bh * 2.5)
    ww, wh = max(ww, wh * 1.5), max(wh, ww / 1.5)
    ww, wh = int(min(ww, full_w)), int(min(wh, full_h))
    cx, cy = (e["bbox_x0"] + e["bbox_x1"]) / 2, (e["bbox_y0"] + e["bbox_y1"]) / 2
    x0 = int(np.clip(cx - ww / 2, 0, full_w - ww))
    y0 = int(np.clip(cy - wh / 2, 0, full_h - wh))
    return x0, y0, x0 + ww, y0 + wh


def event_box(e):
    """Box to draw (full-res px): refined location if set, else the detected bbox."""
    if pd.notna(e.get("refined_x")) and pd.notna(e.get("refined_y")):
        half = max(60, 0.5 * max(e["bbox_x1"] - e["bbox_x0"], e["bbox_y1"] - e["bbox_y0"]))
        return (e["refined_x"] - half, e["refined_y"] - half,
                e["refined_x"] + half, e["refined_y"] + half)
    pad = 0.15 * max(e["bbox_x1"] - e["bbox_x0"], e["bbox_y1"] - e["bbox_y0"], 100)
    return e["bbox_x0"] - pad, e["bbox_y0"] - pad, e["bbox_x1"] + pad, e["bbox_y1"] + pad


# ---------------------------------------------------------------- rendering
def _render(job):
    kind = job["kind"]
    w, h, full_w, full_h = job["w"], job["h"], job["full_w"], job["full_h"]
    s = h / 1080
    full = cv2.imread(job["path"], cv2.IMREAD_COLOR)
    if full is None:
        img = np.zeros((h, w, 3), np.uint8)
        vt.label(img, f"{job['frame_id']}: image could not be read", (40, 40), 1.0 * s)
        return [img.tobytes()] * job["repeat"]
    dx, dy = job["shift"]
    if dx or dy:
        M = np.float32([[1, 0, -dx], [0, 1, -dy]])
        full = cv2.warpAffine(full, M, (full.shape[1], full.shape[0]), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)
    img = cv2.resize(full, (w, h), interpolation=cv2.INTER_AREA)
    k = w / full_w                                   # full-res -> video scale

    if kind == "card":
        img = (img * 0.35).astype(np.uint8)
        lines = job["card_lines"]
        y = int(h * 0.38)
        for i, (txt, sc) in enumerate(lines):
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, sc * s, max(1, int(2 * sc * s)))
            cv2.putText(img, txt, ((w - tw) // 2, y), cv2.FONT_HERSHEY_SIMPLEX, sc * s,
                        (255, 255, 255), max(1, int(2 * sc * s)), cv2.LINE_AA)
            y += int(th * 2.2)
        return [img.tobytes()] * job["repeat"]

    # event box on the main view
    bx0, by0, bx1, by1 = [int(v * k) for v in job["box"]]
    cv2.rectangle(img, (bx0, by0), (bx1, by1), BOX_COLOR, max(2, int(3 * s)), cv2.LINE_AA)

    # inset: full-resolution crop of the event area, top right (only when it magnifies;
    # large events are already clear in the main view)
    x0, y0, x1, y1 = job["window"]
    iw = int(w * INSET_FRAC)
    ih = int(iw * (y1 - y0) / (x1 - x0))
    zoom = (iw / (x1 - x0)) / k
    m = int(16 * s)
    if zoom >= MIN_INSET_ZOOM:
        crop = cv2.resize(full[y0:y1, x0:x1], (iw, ih), interpolation=cv2.INTER_LINEAR)
        zb = [int((v - o) * iw / (x1 - x0)) for v, o in zip(job["box"], (x0, y0, x0, y0))]
        cv2.rectangle(crop, (zb[0], zb[1]), (zb[2], zb[3]), BOX_COLOR, max(1, int(2 * s)), cv2.LINE_AA)
        for mx, my, txt in job.get("marks", []):           # extra events, in the inset
            if x0 <= mx < x1 and y0 <= my < y1:
                p_ = (int((mx - x0) * iw / (x1 - x0)), int((my - y0) * iw / (x1 - x0)))
                cv2.drawMarker(crop, p_, EXTRA_COLOR, cv2.MARKER_DIAMOND, int(26 * s), max(2, int(3 * s)))
        ix, iy = w - iw - m, m
        cv2.rectangle(img, (ix - 3, iy - 3), (ix + iw + 2, iy + ih + 2), (255, 255, 255), 3)
        img[iy:iy + ih, ix:ix + iw] = crop
        vt.label(img, f"zoom x{zoom:.1f}", (ix, iy + ih + int(6 * s)), 0.6 * s)
        # where the inset comes from
        cv2.rectangle(img, (int(x0 * k), int(y0 * k)), (int(x1 * k), int(y1 * k)),
                      (255, 255, 255), max(1, int(1.5 * s)), cv2.LINE_AA)

    # extra calving events: marked from the frame where they happen
    for mx, my, txt in job.get("marks", []):
        p_ = (int(mx * k), int(my * k))
        cv2.drawMarker(img, p_, EXTRA_COLOR, cv2.MARKER_DIAMOND, int(30 * s), max(2, int(3 * s)))
        vt.label(img, txt, (p_[0] + int(20 * s), p_[1] - int(50 * s)), 0.6 * s, color=EXTRA_COLOR)

    # text
    vt.label(img, job["title"], (m, m), 0.85 * s)
    vt.label(img, job["phase"], (m, m + int(52 * s)), 0.65 * s,
             color=(80, 200, 255) if job["phase"].startswith("before") else (255, 255, 255))
    vt.label(img, job["ts"], (m, h - int(118 * s)), 1.15 * s)
    vt.label(img, job["frame_id"], (m, h - int(58 * s)), 0.6 * s, color=(220, 220, 220))
    return [img.tobytes()] * job["repeat"]


# ---------------------------------------------------------------- main
def load_extras(ev):
    """Extra calving events added during review, as a list per event (in time order)."""
    p = vt.REVIEW_DIR / "events_reviewed_extra.csv"
    if not p.exists():
        return [[] for _ in range(len(ev))]
    x = pd.read_csv(p, dtype={"parent_labelled_as": str, "calving_style": str, "frame_id": str,
                              "t_utc": str}).sort_values("t_utc")
    by = {k: g.to_dict("records") for k, g in x.groupby("parent_labelled_as")}
    lab = ev["labelled_as"].fillna("").astype(str) if "labelled_as" in ev else pd.Series("", index=ev.index)
    key = lab.where(lab != "", ev["event_key"])
    return [by.get(k, []) for k in key]


def load_events(source, styles, min_area, min_area_m2=None):
    if source == "reviewed":
        p = vt.REVIEW_DIR / "events_reviewed.csv"
        if not p.exists():
            raise SystemExit(f"ERROR: {p} not found. Review events with "
                             "manualReview/manualReviewCalving.py, or use --source detected.")
        ev = pd.read_csv(p, dtype={"calving_style": str, "labelled_as": str, "refined_frame_id": str,
                                   "refined_t_utc": str}).fillna({"calving_style": ""})
        ev["extras"] = load_extras(ev)
        main_ok = ~ev["calving_style"].isin(NOT_CALVING)
        if styles:
            main_ok &= ev["calving_style"].isin(styles)
        extra_ok = ev["extras"].map(lambda xs: any(not styles or x["calving_style"] in styles
                                                   for x in xs))
        ev = ev[main_ok | extra_ok].copy()
        ev["main_is_calving"] = ~ev["calving_style"].isin(NOT_CALVING)
    else:
        p = vt.DETECT_DIR / "events.csv"
        if not p.exists():
            raise SystemExit(f"ERROR: {p} not found. Run autoDetect/detectCalvingEvents.py first.")
        ev = pd.read_csv(p)
        ev["calving_style"] = "not reviewed"
        ev["extras"] = [[] for _ in range(len(ev))]
        ev["main_is_calving"] = True
    if "peak_area_m2" not in ev:
        ev["peak_area_m2"] = np.nan                  # events from an older detection run
    ev = ev[ev["peak_area_px"] >= min_area]
    if min_area_m2 is not None:
        ev = ev[ev["peak_area_m2"] >= min_area_m2]
    return ev.sort_values("t_peak_utc").reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["reviewed", "detected"], default="reviewed",
                    help="reviewed calving events (default) or all detected events")
    ap.add_argument("--styles", default="",
                    help="comma-separated calving styles to include (default: all calving)")
    ap.add_argument("--min-area", type=float, default=0,
                    help="only events at least this big (full-res px)")
    ap.add_argument("--min-area-m2", type=float, default=None,
                    help="only events at least this big in m2 (needs the image scale)")
    ap.add_argument("--fps", type=float, default=3, help="video frame rate (default 3)")
    ap.add_argument("--height", type=int, default=2304,
                    help="video height in px (default 2304 = 3456x2304, the largest H.264 "
                         "size for these 3:2 images)")
    ap.add_argument("--no-align", action="store_true", help="do not steady camera movement")
    ap.add_argument("--out", type=Path, default=None,
                    help="output file (default: calving_events_highres.mp4 in the output folder, "
                         "with the --styles as a suffix, e.g. calving_events_highres_ice_fall.mp4)")
    vt.deployment.add_config_arg(ap)
    ap.add_argument("--bitrate", default="40M")
    vt.deployment.add_workers_arg(ap)
    args = ap.parse_args()

    cfg = vt.configure(args.config)
    args.workers = vt.deployment.workers(cfg, args.workers, cap=8)
    styles = [s.strip() for s in args.styles.split(",") if s.strip()]
    if args.out is None:              # e.g. calving_events_highres_sheet_collapse_stack_topple.mp4
        suffix = "".join(f"_{s}" for s in styles)
        args.out = vt.OUT_DIR / f"calving_events_highres{suffix}.mp4"
    ev = load_events(args.source, styles, args.min_area, args.min_area_m2)
    if ev.empty:
        raise SystemExit("No events to include (check --source, --styles, --min-area).")
    meta, m = vt.load_manifest()
    raw_dir = Path(meta["raw_dir"])
    use = m[m["usable"] & m["t"].notna()].reset_index(drop=True)
    pos = {f: i for i, f in enumerate(use["frame_id"])}
    full_w, full_h = int(use["width"].iloc[0]), int(use["height"].iloc[0])
    w, h = vt.even_size(args.height * full_w / full_h, args.height)
    shifts = {} if args.no_align else vt.load_shifts()

    jobs, index, n_frames = [], [], 0
    card_repeat = max(1, int(round(CARD_SECONDS * args.fps)))
    for e in ev.to_dict("records"):
        i0, i1 = pos.get(e["before_frame_id"]), pos.get(e["after_frame_id"])
        if i0 is None or i1 is None:
            print(f"  skipping event {e['event_id']}: frames not in manifest")
            continue
        seg = use["segment_id"]
        extras = [dict(x, i=pos.get(x["frame_id"])) for x in e["extras"]]
        extras = [x for x in extras if x["i"] is not None and seg.iloc[x["i"]] == seg.iloc[i0]]
        lo, hi = min([i0] + [x["i"] for x in extras]), max([i1] + [x["i"] for x in extras])
        i_first, i_last = lo, hi
        while lo > 0 and i_first - lo < CONTEXT_BEFORE and seg.iloc[lo - 1] == seg.iloc[i0]:
            lo -= 1
        while hi < len(use) - 1 and hi - i_last < CONTEXT_AFTER and seg.iloc[hi + 1] == seg.iloc[i1]:
            hi += 1
        names = ([str(e["calving_style"])] if e["main_is_calving"] else []) + \
            [str(x["calving_style"]) for x in extras]
        style = " + ".join(n.replace("_", " ") for n in names)
        t_peak = pd.Timestamp(e["t_peak_utc"].rstrip("Z"))
        common = dict(w=w, h=h, full_w=full_w, full_h=full_h,
                      window=event_window(e, full_w, full_h), box=event_box(e))
        title = f"Event {e['event_id']}  -  {style}"
        start_s = n_frames / args.fps
        first_frame_s = (n_frames + card_repeat) / args.fps          # first image after the card
        if e["main_is_calving"]:
            rf = e.get("refined_frame_id")
            i_main = pos.get(rf) if isinstance(rf, str) and rf else pos.get(e.get("peak_frame_id"), i1)
            index.append({"event_id": e["event_id"], "calving_style": e["calving_style"],
                          "source": "detected",
                          "t_utc": e["refined_t_utc"] if isinstance(e.get("refined_t_utc"), str)
                          and e["refined_t_utc"] else e["t_peak_utc"],
                          "video_start_s": round(start_s, 2),
                          "video_time_s": round(first_frame_s + (min(max(i_main, lo), hi) - lo) / args.fps, 2)})
        for x in extras:
            index.append({"event_id": e["event_id"], "calving_style": x["calving_style"],
                          "source": "extra", "t_utc": x["t_utc"], "video_start_s": round(start_s, 2),
                          "video_time_s": round(first_frame_s + (x["i"] - lo) / args.fps, 2)})
        bf = use.iloc[i0]
        jobs.append(dict(common, kind="card", path=str(raw_dir / bf["path"]),
                         frame_id=bf["frame_id"], shift=shifts.get(bf["frame_id"], (0.0, 0.0)),
                         repeat=card_repeat,
                         card_lines=[(f"Event {e['event_id']}", 2.0), (style, 1.4),
                                     (t_peak.strftime("%Y-%m-%d %H:%M:%S UTC"), 1.1),
                                     (f"area {int(e['peak_area_px']):,} px"
                                      + (f"  ({e['peak_area_m2']:,.0f} m2)"
                                         if pd.notna(e["peak_area_m2"]) else ""), 0.8)]))
        n_frames += card_repeat
        for i in range(lo, hi + 1):
            r = use.iloc[i]
            phase = ("before" if i <= i0 else "after" if i >= i1 else "during") + \
                    f"   ({i - lo + 1}/{hi - lo + 1})"
            here = [str(x["calving_style"]).replace("_", " ") for x in extras if x["i"] == i]
            if here:
                phase += "   + " + ", ".join(here) + " here"
            marks = [(x["x"], x["y"], str(x["calving_style"]).replace("_", " "))
                     for x in extras if x["i"] <= i and pd.notna(x["x"]) and pd.notna(x["y"])]
            jobs.append(dict(common, kind="frame", path=str(raw_dir / r["path"]),
                             frame_id=r["frame_id"], shift=shifts.get(r["frame_id"], (0.0, 0.0)),
                             repeat=1, title=title, phase=phase, marks=marks,
                             ts=r["t"].strftime("%Y-%m-%d %H:%M:%S UTC")))
            n_frames += 1

    n_win = len({r["video_start_s"] for r in index})
    print(f"{n_win} event windows, {len(index)} calving events, {n_frames} video frames ({w}x{h} at {args.fps:g} fps = "
          f"{vt.fmt_duration(n_frames / args.fps)}); alignment: "
          f"{'from detection run' if shifts else 'none'}")
    writer = vt.open_writer(args.out, w, h, args.fps, args.bitrate, threads=args.workers)
    t0, last, done = time.time(), time.time(), 0
    with Pool(args.workers, initializer=vt.deployment.one_thread_worker) as pool:
        for frames in pool.imap(_render, jobs, chunksize=1):
            for fr in frames:
                writer.stdin.write(fr)
            done += 1
            if time.time() - last > 20 or done == len(jobs):
                print(f"  {done}/{len(jobs)} images  {done / (time.time() - t0):.1f}/s", flush=True)
                last = time.time()
    vt.close_writer(writer)
    idx_path = args.out.with_name(args.out.stem + "_index.csv")
    pd.DataFrame(index).to_csv(idx_path, index=False)
    print(f"Saved {args.out}\nSaved {idx_path}")


if __name__ == "__main__":
    main()
