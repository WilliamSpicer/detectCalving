#!/usr/bin/env python3
"""
Timelapse video of the complete record, with the UTC time on every frame.

Uses every usable image in the manifest (damaged and blown-out frames are left out),
in capture order, straight from the raw images: no downscaled copies are needed,
and missing images cannot cut the video short. After each gap in the record a
note shows how long the gap was. If the detection step has run, its alignment
shifts are used to steady the camera drift.

Needs: preprocess/buildManifest.py (and optionally autoDetect/detectCalvingEvents.py).

Usage
  python createTimelapseVideo.py                          # whole record, 25 fps, 1080p
  python createTimelapseVideo.py --fps 10                 # slower playback
  python createTimelapseVideo.py --start 2026-07-30T02:00 --end 2026-07-30T03:00
  python createTimelapseVideo.py --step 10                # every 10th image (quick look)

Output: timelapse_complete.mp4 in work_dir/postprocess or ./output (or --out)
Add --config FILE to choose the deployment (see deployment.py).
"""

import argparse
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

import videoTools as vt


def _render(job):
    path, shift, w, h, full_h, ts, sub, note, title = job
    img = vt.read_frame(path, w, h, shift, full_h)
    if img is None:
        img = np.zeros((h, w, 3), np.uint8)
        note = (note + "   " if note else "") + "image could not be read"
    s = h / 1080
    vt.label(img, ts, (int(20 * s), h - int(118 * s)), 1.15 * s)
    vt.label(img, sub, (int(20 * s), h - int(58 * s)), 0.6 * s, color=(220, 220, 220))
    if title:
        vt.label(img, title, (int(20 * s), int(20 * s)), 0.8 * s)
    if note:
        vt.label(img, note, (int(20 * s), int(80 * s) if title else int(20 * s)), 0.8 * s,
                 color=(80, 200, 255))
    return img.tobytes()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fps", type=float, default=25, help="video frame rate (default 25)")
    ap.add_argument("--height", type=int, default=1080, help="video height in px (default 1080)")
    ap.add_argument("--start", help="first UTC time to include, e.g. 2026-07-30T02:00")
    ap.add_argument("--end", help="last UTC time to include")
    ap.add_argument("--step", type=int, default=1, help="use every Nth image (default 1)")
    ap.add_argument("--title", default="", help="text shown in the top-left corner")
    ap.add_argument("--no-align", action="store_true", help="do not steady camera drift")
    ap.add_argument("--out", type=Path, default=None,
                    help="output file (default: timelapse_complete.mp4 in the output folder)")
    vt.deployment.add_config_arg(ap)
    ap.add_argument("--bitrate", default="12M")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = ap.parse_args()
    vt.configure(args.config)
    args.out = args.out or vt.OUT_DIR / "timelapse_complete.mp4"

    meta, m = vt.load_manifest()
    raw_dir = Path(meta["raw_dir"])
    f = m[m["usable"] & m["t"].notna()]
    if args.start:
        f = f[f["t"] >= pd.Timestamp(args.start.rstrip("Z"))]
    if args.end:
        f = f[f["t"] <= pd.Timestamp(args.end.rstrip("Z"))]
    f = f.iloc[::args.step].reset_index(drop=True)
    if f.empty:
        raise SystemExit("No usable images in the selected range.")

    full_w, full_h = int(f["width"].iloc[0]), int(f["height"].iloc[0])
    w, h = vt.even_size(args.height * full_w / full_h, args.height)
    shifts = {} if args.no_align else vt.load_shifts()

    # Gaps between consecutive frames of the video
    interval = float(meta["median_interval_s"]) * args.step
    gap_threshold = max(float(meta["gap_threshold_s"]), 3 * interval)
    dt = f["t"].diff().dt.total_seconds()
    note = [""] * len(f)
    hold = max(1, int(round(args.fps * 1.5)))          # show the note for ~1.5 s
    for i in np.flatnonzero(dt.to_numpy() > gap_threshold):
        txt = f"Gap: no images for {vt.fmt_duration(dt.iloc[i])} before this frame"
        for k in range(i, min(len(f), i + hold)):
            note[k] = txt

    jobs = []
    for i, r in enumerate(f.itertuples()):
        ts = r.t.strftime("%Y-%m-%d %H:%M:%S UTC")
        jobs.append((str(raw_dir / r.path), shifts.get(r.frame_id, (0.0, 0.0)), w, h, full_h,
                     ts, r.frame_id, note[i], args.title))

    n_gaps = int((dt > gap_threshold).sum())
    print(f"{len(jobs)} images ({f['t'].iloc[0]} -> {f['t'].iloc[-1]} UTC), {n_gaps} gaps; "
          f"video {w}x{h} at {args.fps:g} fps = {vt.fmt_duration(len(jobs) / args.fps)}")
    print(f"Alignment: {'from detection run' if shifts else 'none'}")

    writer = vt.open_writer(args.out, w, h, args.fps, args.bitrate)
    t0, last = time.time(), time.time()
    with Pool(args.workers) as pool:
        for k, frame in enumerate(pool.imap(_render, jobs, chunksize=4), start=1):
            writer.stdin.write(frame)
            if time.time() - last > 30 or k == len(jobs):
                rate = k / (time.time() - t0)
                print(f"  {k}/{len(jobs)}  {rate:.0f} img/s  ~{(len(jobs) - k) / rate / 60:.0f} min left",
                      flush=True)
                last = time.time()
    vt.close_writer(writer)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
