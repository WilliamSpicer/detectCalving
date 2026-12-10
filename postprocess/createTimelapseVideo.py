#!/usr/bin/env python3
"""
Timelapse video of the complete record, with the UTC time on every frame and, under it,
the credit line from the deployment config (credit, or --credit). Logos listed in the
config (logos) are shown in the bottom-right corner.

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
  python createTimelapseVideo.py --aspect native          # whole image (3:2), no cropping

The video is 16:9 by default, so it fills a normal screen: the 3:2 camera image is
cropped, mostly from the sky (--crop-position). --aspect native keeps the whole image.

Output in work_dir/postprocess or ./output (or --out): timelapse_complete.mp4, or with
--start / --end e.g. timelapse_20260730T1330_20260731T1200.mp4 (times in UTC; only one
given: timelapse_from_... or timelapse_to_...)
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


_LOGO = None                     # BGRA logo strip, set in each worker by _init
_LOGO_BOX = None                 # its visible part (x0, y0, x1, y1)


def _init(logo):
    global _LOGO, _LOGO_BOX
    vt.deployment.one_thread_worker()
    _LOGO = logo
    _LOGO_BOX = vt.visible_box(logo) if logo is not None else None


def _render(job):
    path, shift, w, h, full_h, crop, ts, sub, note, title = job
    sw, sh, x0, y0 = crop                         # whole image scaled to sw x sh, then cut
    img = vt.read_frame(path, sw, sh, shift, full_h)
    if img is not None:
        img = np.ascontiguousarray(img[y0:y0 + h, x0:x0 + w])
    if img is None:
        img = np.zeros((h, w, 3), np.uint8)
        note = (note + "   " if note else "") + "image could not be read"
    s = h / 1080
    box = vt.label(img, ts, (int(20 * s), h - int(118 * s)), 1.15 * s)
    if sub:
        box = vt.label(img, sub, (int(20 * s), h - int(58 * s)), 0.6 * s, color=(220, 220, 220))
    if _LOGO is not None:
        # visible bottom of the logos level with the bottom of the lowest text box, and
        # their visible right edge as far from the right side as the text is from the left
        x0, _, x1, y1 = _LOGO_BOX
        vt.overlay(img, _LOGO, w - box[0] - x1 - 1, box[3] - y1 - 1)
    if title:
        vt.label(img, title, (int(20 * s), int(20 * s)), 0.8 * s)
    if note:
        vt.label(img, note, (int(20 * s), int(80 * s) if title else int(20 * s)), 0.8 * s,
                 color=(80, 200, 255))
    return img.tobytes()


def frame_geometry(full_w, full_h, height, aspect, position):
    """Video size (w, h) and crop (scaled_w, scaled_h, x0, y0): each image is scaled to
    scaled_w x scaled_h and the w x h window at x0, y0 is kept. Too tall for the aspect:
    rows are cut (position 0 = keep the top, 1 = keep the bottom); too wide: columns are
    cut equally from both sides."""
    if not 0 <= position <= 1:
        raise SystemExit("ERROR: --crop-position must be between 0 and 1.")
    if aspect == "native":
        w, h = vt.even_size(height * full_w / full_h, height)
        return w, h, (w, h, 0, 0)
    try:
        a, b = (float(v) for v in aspect.split(":"))
        target = a / b
    except ValueError:
        raise SystemExit(f"ERROR: --aspect must look like 16:9, or be native (not '{aspect}').")
    w, h = vt.even_size(height * target, height)
    if full_w / full_h < target:                      # image too tall: cut rows
        sw = w
        sh = int(round(w * full_h / full_w))
        return w, h, (sw, sh, 0, int(round((sh - h) * position)))
    sh = h                                            # image too wide: cut columns
    sw = int(round(h * full_w / full_h))
    return w, h, (sw, sh, (sw - w) // 2, 0)


def read_logos(cfg, base):
    """[(path, height at 1080 px)] from the config's logos: each entry a path, or
    {file: path, height_px: N} (default height: logo_height_px)."""
    out = []
    for k, e in enumerate(cfg.get("logos") or []):
        if isinstance(e, dict):
            if "file" not in e or set(e) - {"file", "height_px"}:
                raise SystemExit(f"ERROR: logos entry {k + 1}: use a path, or "
                                 "{file: path, height_px: N}.")
            p, hp = e["file"], e.get("height_px") or cfg["logo_height_px"]
        else:
            p, hp = e, cfg["logo_height_px"]
        out.append((p if Path(p).is_absolute() else base / p, float(hp)))
    return out


def _stamp(t):
    """UTC time for a file name: 20260730T1330 (seconds added if not zero)."""
    t = pd.Timestamp(t.rstrip("Z"))
    return t.strftime("%Y%m%dT%H%M%S" if t.second else "%Y%m%dT%H%M")


def default_name(start, end):
    if start and end:
        return f"timelapse_{_stamp(start)}_{_stamp(end)}.mp4"
    if start:
        return f"timelapse_from_{_stamp(start)}.mp4"
    if end:
        return f"timelapse_to_{_stamp(end)}.mp4"
    return "timelapse_complete.mp4"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fps", type=float, default=25, help="video frame rate (default 25)")
    ap.add_argument("--height", type=int, default=1080, help="video height in px (default 1080)")
    ap.add_argument("--aspect", default="16:9",
                    help="video shape, e.g. 16:9 (default, fills a normal screen; the image is "
                         "cropped to fit) or native (the whole image, 3:2 for a Canon DSLR, "
                         "shown with black bars on a 16:9 screen)")
    ap.add_argument("--crop-position", type=float, default=0.7,
                    help="where the crop window sits when height is cut: 0 = keep the top of "
                         "the image, 1 = keep the bottom (default 0.7: most of the cut comes "
                         "off the sky)")
    ap.add_argument("--start", help="first UTC time to include, e.g. 2026-07-30T02:00")
    ap.add_argument("--end", help="last UTC time to include")
    ap.add_argument("--step", type=int, default=1, help="use every Nth image (default 1)")
    ap.add_argument("--title", default="", help="text shown in the top-left corner")
    ap.add_argument("--credit", default=None,
                    help="text under the time (default: credit in the deployment config; "
                         "--credit \"\" for none)")
    ap.add_argument("--no-logos", action="store_true", help="leave out the logos in the config")
    ap.add_argument("--no-align", action="store_true", help="do not steady camera drift")
    ap.add_argument("--out", type=Path, default=None,
                    help="output file (default: timelapse_complete.mp4 in the output folder, or "
                         "with --start/--end their UTC times in the name)")
    vt.deployment.add_config_arg(ap)
    ap.add_argument("--bitrate", default="12M")
    vt.deployment.add_workers_arg(ap)
    args = ap.parse_args()
    cfg = vt.configure(args.config)
    args.workers = vt.deployment.workers(cfg, args.workers)
    credit = args.credit if args.credit is not None else (cfg.get("credit") or "")
    base = Path(cfg["config_path"]).parent if cfg.get("config_path") else Path.cwd()
    logo_list = [] if args.no_logos else read_logos(cfg, base)
    args.out = args.out or vt.OUT_DIR / default_name(args.start, args.end)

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
    w, h, crop = frame_geometry(full_w, full_h, args.height, args.aspect, args.crop_position)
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
                     crop, ts, credit, note[i], args.title))

    n_gaps = int((dt > gap_threshold).sum())
    print(f"{len(jobs)} images ({f['t'].iloc[0]} -> {f['t'].iloc[-1]} UTC), {n_gaps} gaps; "
          f"video {w}x{h} at {args.fps:g} fps = {vt.fmt_duration(len(jobs) / args.fps)}")
    if (crop[0], crop[1]) != (w, h):
        kept = (w / crop[0]) * (h / crop[1])
        print(f"Aspect {args.aspect}: the image is cropped to fit ({kept:.0%} of it shown; "
              "--aspect native for the whole image)")
    print(f"Alignment: {'from detection run' if shifts else 'none'}")
    logo = None
    if logo_list:
        logo = vt.logo_strip([(p, max(8, int(round(hp * h / 1080)))) for p, hp in logo_list],
                             panel=bool(cfg["logo_panel"]))
        print("Logos: " + ", ".join(f"{Path(p).name} ({hp:g} px)" for p, hp in logo_list))

    writer = vt.open_writer(args.out, w, h, args.fps, args.bitrate, threads=args.workers)
    t0, last = time.time(), time.time()
    with Pool(args.workers, initializer=_init, initargs=(logo,)) as pool:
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
