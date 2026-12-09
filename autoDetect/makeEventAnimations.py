#!/usr/bin/env python3
"""
Short looping animations of detected events, to see whether ice really falls.

For each event in events.csv (from detectCalvingEvents.py) this writes an animation of
the frames from a few before the change to a few after it, cropped around the event
from the full-resolution images and steadied with the detection's alignment:

  left    the frames themselves
  right   change since the first frame (bright = changed): falling ice, a new face
          or a plume lights up; a shadow edge or brash ice moves as a thin line.
          Change outside the ice-front mask (mostly drifting brash ice) is dimmed.
  box     the detected event; labels give the UTC time and before / during / after

Outputs (in <detection output>/event_animations/)
  event_NNNN.webp           one per event (animated WebP: plays in web browsers and in
                            VS Code; --format gif or mp4 for other players)
  index.html                all events on one page, with their preview images: open
                            it in a browser and scroll

Usage (after detectCalvingEvents.py)
  python makeEventAnimations.py                       # all events
  python makeEventAnimations.py --events 3,7,12       # chosen events
  python makeEventAnimations.py --min-area-m2 20      # only events at least this big
  python makeEventAnimations.py --format gif          # GIF (bigger files) or mp4
"""

import argparse
import html
import json
import os
import shutil
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import deployment  # noqa: E402
from detectCalvingEvents import PREVIEW_MIN_H, PREVIEW_MIN_W, SCALE  # noqa: E402

N_BEFORE = 4          # frames shown before the last frame before the change
N_AFTER = 6           # frames shown after the event's "after" frame
MAX_FRAMES = 40       # longer events: the middle is thinned to fit
PANEL_W = 480         # width of each half of the animation (px)
FPS = 4               # animation speed (frames per second)
HOLD_LAST_S = 1.0     # pause on the last frame before looping
BOX_COLOR = (0, 220, 255)
OUTSIDE_DIM = 0.35    # change outside the ice-front mask is shown at this brightness
WEBP_QUALITY = 80


# ---------------------------------------------------------------- inputs
def load_shifts(cache_dir, detect_dir):
    """Alignment shift of every aligned frame (full-res px): from the detection cache,
    else from frame_scores.csv (which lacks frames next to gaps)."""
    p = cache_dir / "cache_index.csv"
    if p.exists():
        s = pd.read_csv(p, usecols=["frame_id", "dx", "dy", "align_ok"])
        s = s[s["align_ok"].astype(bool)]
    else:
        p = detect_dir / "frame_scores.csv"
        if not p.exists():
            return {}, "none (no detection cache or frame_scores.csv)"
        s = pd.read_csv(p, usecols=["frame_id", "dx", "dy"]).dropna()
    return ({f: (dx * SCALE, dy * SCALE) for f, dx, dy in zip(s["frame_id"], s["dx"], s["dy"])},
            p.name)


def event_window(e, full_w, full_h):
    """Full-res crop around the event (same rule as the preview images)."""
    bw, bh = e["bbox_x1"] - e["bbox_x0"], e["bbox_y1"] - e["bbox_y0"]
    ww = max(PREVIEW_MIN_W, int(bw * 2.5))
    wh = max(PREVIEW_MIN_H, int(bh * 2.5), int(ww / 1.6))
    ww = max(ww, int(wh * 1.5))
    ww, wh = min(ww, full_w), min(wh, full_h)
    cx, cy = (e["bbox_x0"] + e["bbox_x1"]) // 2, (e["bbox_y0"] + e["bbox_y1"]) // 2
    x0 = int(np.clip(cx - ww // 2, 0, full_w - ww))
    y0 = int(np.clip(cy - wh // 2, 0, full_h - wh))
    return x0, y0, x0 + ww, y0 + wh


def frame_sequence(e, use, pos):
    """(frame_id, path, time, phase) from N_BEFORE frames before the change to N_AFTER
    after it, never across a gap."""
    i0, i1 = pos.get(e["before_frame_id"]), pos.get(e["after_frame_id"])
    if i0 is None or i1 is None:
        return []
    seg = use["segment_id"].to_numpy()
    lo, hi = i0, i1
    while lo > 0 and i0 - lo < N_BEFORE and seg[lo - 1] == seg[i0]:
        lo -= 1
    while hi < len(use) - 1 and hi - i1 < N_AFTER and seg[hi + 1] == seg[i1]:
        hi += 1
    idx = list(range(lo, hi + 1))
    if len(idx) > MAX_FRAMES:                   # keep the start and end, thin the middle
        keep = set(range(lo, i0 + 2)) | set(range(i1 - 1, hi + 1))
        mid = [i for i in idx if i not in keep]
        n = max(0, MAX_FRAMES - len(keep))
        mid = [mid[k] for k in np.unique(np.linspace(0, len(mid) - 1, n).round().astype(int))] if n else []
        idx = sorted(keep | set(mid))
    out = []
    for i in idx:
        r = use.iloc[i]
        phase = "before" if i <= i0 else ("after" if i >= i1 else "during")
        out.append((r["frame_id"], r["path"], r["t"], phase))
    return out


# ---------------------------------------------------------------- rendering
def read_crop(path, win, shift):
    """Full-res colour crop `win`, with the camera shift removed (sub-pixel)."""
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    x0, y0, x1, y1 = win
    if img is None:
        return None
    dx, dy = shift
    ix, iy = int(np.floor(dx)), int(np.floor(dy))
    m = 2
    ax0, ay0 = x0 + ix - m, y0 + iy - m
    ax1, ay1 = x1 + ix + m + 1, y1 + iy + m + 1
    H, W = img.shape[:2]
    out = np.zeros((ay1 - ay0, ax1 - ax0, 3), np.uint8)
    xa, ya, xb, yb = max(0, ax0), max(0, ay0), min(W, ax1), min(H, ay1)
    out[ya - ay0:yb - ay0, xa - ax0:xb - ax0] = img[ya:yb, xa:xb]
    fx, fy = dx - ix, dy - iy
    M = np.float32([[1, 0, -fx], [0, 1, -fy]])
    out = cv2.warpAffine(out, M, (out.shape[1], out.shape[0]), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)
    return out[m:m + (y1 - y0), m:m + (x1 - x0)]


def label(img, text, org, scale=0.5, color=(255, 255, 255)):
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = org
    cv2.rectangle(img, (x - 3, y - th - 4), (x + tw + 3, y + base + 2), (0, 0, 0), -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def render_event(job):
    e, seq, win, shifts, raw_dir, out_path, fmt, poly = job
    x0, y0, x1, y1 = win
    s = PANEL_W / (x1 - x0)
    ph = int(round((y1 - y0) * s))
    bx = [int(round((v - o) * s)) for v, o in zip((e["bbox_x0"], e["bbox_y0"], e["bbox_x1"], e["bbox_y1"]),
                                                  (x0, y0, x0, y0))]
    crops = []
    for fid, path, t, phase in seq:
        c = read_crop(str(raw_dir / path), win, shifts.get(fid, (0.0, 0.0)))
        if c is not None:
            crops.append((fid, t, phase, fid in shifts, c))
    if len(crops) < 2:
        return e["event_id"], False, 0
    g0 = cv2.cvtColor(crops[0][4], cv2.COLOR_BGR2GRAY).astype(np.int16)
    inside = np.zeros(g0.shape, np.uint8)
    cv2.fillPoly(inside, [np.round(np.array(poly) - [x0, y0]).astype(np.int32)], 1)
    inside = cv2.dilate(inside, np.ones((25, 25), np.uint8))       # include the cliff edges
    weight = np.where(inside > 0, 1.0, OUTSIDE_DIM)
    frames = []
    size = f"{int(e['peak_area_px']):,} px" + (f" / {e['peak_area_m2']:,.0f} m2"
                                               if pd.notna(e.get("peak_area_m2")) else "")
    for k, (fid, t, phase, aligned, c) in enumerate(crops):
        left = cv2.resize(c, (PANEL_W, ph), interpolation=cv2.INTER_AREA)
        d = np.abs(cv2.cvtColor(c, cv2.COLOR_BGR2GRAY).astype(np.int16) - g0) * 3 * weight
        d = cv2.applyColorMap(np.clip(d, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        right = cv2.resize(d, (PANEL_W, ph), interpolation=cv2.INTER_AREA)
        for p in (left, right):
            cv2.rectangle(p, (bx[0], bx[1]), (bx[2], bx[3]), BOX_COLOR, 1, cv2.LINE_AA)
        col = {"before": (120, 220, 255), "during": (80, 80, 255), "after": (255, 255, 255)}[phase]
        label(left, f"{t:%Y-%m-%d %H:%M:%S} UTC  {phase.upper()}  ({k + 1}/{len(crops)})",
              (8, ph - 10), color=col)
        label(left, fid + ("" if aligned else "  (not aligned)"), (8, 20))
        label(right, "change since first frame (x3)", (8, ph - 10))
        label(right, f"event {e['event_id']}  {size}", (8, 20))
        frames.append(np.hstack([left, np.full((ph, 4, 3), 255, np.uint8), right]))

    if fmt in ("webp", "gif"):
        from PIL import Image
        imgs = [Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)) for f in frames]
        dur = [int(1000 / FPS)] * len(imgs)
        dur[-1] += int(HOLD_LAST_S * 1000)
        opts = {"quality": WEBP_QUALITY, "method": 4} if fmt == "webp" else {"optimize": True}
        imgs[0].save(out_path, save_all=True, append_images=imgs[1:], duration=dur, loop=0,
                     **opts)
    else:
        h, w = frames[0].shape[:2]
        w2, h2 = w // 2 * 2, h // 2 * 2
        hold = max(1, int(round(HOLD_LAST_S * FPS)))
        cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "rawvideo",
               "-pix_fmt", "bgr24", "-s", f"{w2}x{h2}", "-r", str(FPS), "-i", "-",
               "-c:v", "libx264", "-crf", "22", "-threads", "1", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", str(out_path)]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        for f in frames + [frames[-1]] * hold:
            proc.stdin.write(np.ascontiguousarray(f[:h2, :w2]).tobytes())
        proc.stdin.close()
        if proc.wait() != 0:
            return e["event_id"], False, 0
    return e["event_id"], True, len(frames)


# ---------------------------------------------------------------- index page
def write_index(out_dir, events, done, fmt, site):
    rows = []
    for e in events.to_dict("records"):
        if e["event_id"] not in done:
            continue
        name = f"event_{int(e['event_id']):04d}.{fmt}"
        media = (f'<img src="{name}" loading="lazy">' if fmt in ("webp", "gif") else
                 f'<video src="{name}" autoplay loop muted playsinline></video>')
        prev = out_dir.parent / "event_previews" / f"event_{int(e['event_id']):04d}.jpg"
        prev_html = (f'<img class="prev" src="../event_previews/{prev.name}" loading="lazy">'
                     if prev.exists() else "")
        size = f"{int(e['peak_area_px']):,} px" + (f" &middot; {e['peak_area_m2']:,.0f} m&sup2;"
                                                   if pd.notna(e.get("peak_area_m2")) else "")
        rows.append(f"""<section id="e{int(e['event_id'])}">
<h2>Event {int(e['event_id'])}</h2>
<p>{html.escape(str(e['t_peak_utc']))} &middot; {size} &middot; {e['duration_s']:g} s,
{int(e['n_flagged_frames'])} flagged frames &middot; {html.escape(str(e['before_frame_id']))} &rarr;
{html.escape(str(e['after_frame_id']))}</p>
{media}{prev_html}
</section>""")
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>{html.escape(site)} detected events: animations</title>
<style>
body {{ font-family: system-ui, sans-serif; margin: 1.5rem; color: #191919; background: #fafafa; }}
h1 {{ font-size: 1.3rem; }} h2 {{ font-size: 1.05rem; margin: 0 0 .2rem; }}
p {{ margin: 0 0 .5rem; color: #555; font-size: .9rem; }}
section {{ background: #fff; border: 1px solid #ddd; border-radius: 6px; padding: .8rem;
           margin-bottom: 1rem; }}
img, video {{ max-width: 100%; display: block; margin-bottom: .4rem; }}
img.prev {{ max-width: 980px; opacity: .9; }}
</style></head><body>
<h1>{html.escape(site)}: {len(rows)} detected events</h1>
<p>Left: the frames, steadied. Right: change since the first frame (bright = changed).
Box: the detected event. Below each animation: the before / after / difference preview.</p>
{''.join(rows)}
</body></html>
"""
    (out_dir / "index.html").write_text(page, encoding="utf-8")


# ---------------------------------------------------------------- main
def main():
    global N_BEFORE, N_AFTER, FPS
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    deployment.add_config_arg(ap)
    ap.add_argument("--detect-dir", type=Path, default=None,
                    help="folder with events.csv (default: from the config)")
    ap.add_argument("--cache-dir", type=Path, default=None,
                    help="detection cache, for the alignment shifts (default: from the config)")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="default: <detection output>/event_animations")
    ap.add_argument("--events", default="", help="comma-separated event_ids (default: all)")
    ap.add_argument("--min-area", type=float, default=0, help="only events at least this big (px)")
    ap.add_argument("--min-area-m2", type=float, default=None, help="only events at least this big (m2)")
    ap.add_argument("--before", type=int, default=N_BEFORE, help="frames before the change (default %(default)s)")
    ap.add_argument("--after", type=int, default=N_AFTER, help="frames after the change (default %(default)s)")
    ap.add_argument("--fps", type=float, default=FPS, help="animation speed (default %(default)s)")
    ap.add_argument("--format", choices=["webp", "gif", "mp4"], default="webp",
                    help="animated WebP (default; small, plays in browsers and VS Code), "
                         "GIF (plays almost anywhere, ~4x bigger) or MP4 (needs ffmpeg)")
    deployment.add_workers_arg(ap)
    args = ap.parse_args()
    N_BEFORE, N_AFTER, FPS = args.before, args.after, args.fps

    cfg = deployment.load(args.config)
    args.workers = deployment.workers(cfg, args.workers, cap=8)
    P = deployment.paths(cfg)
    detect_dir = args.detect_dir or P["detect"]
    cache_dir = args.cache_dir or P["cache"]
    out_dir = args.out_dir or detect_dir / "event_animations"
    ev_p = detect_dir / "events.csv"
    if not ev_p.exists():
        sys.exit(f"ERROR: {ev_p} not found. Run detectCalvingEvents.py first.")
    if args.format == "mp4" and shutil.which("ffmpeg") is None:
        sys.exit("ERROR: --format mp4 needs ffmpeg; use the default GIF format instead.")

    ev = pd.read_csv(ev_p)
    if "peak_area_m2" not in ev:
        ev["peak_area_m2"] = np.nan
    if args.events:
        want = {int(x) for x in args.events.split(",") if x.strip()}
        ev = ev[ev["event_id"].isin(want)]
    ev = ev[ev["peak_area_px"] >= args.min_area]
    if args.min_area_m2 is not None:
        ev = ev[ev["peak_area_m2"] >= args.min_area_m2]
    if ev.empty:
        sys.exit("No events to animate (check --events / --min-area).")

    meta = json.loads((P["preprocess"] / "manifest_meta.json").read_text())
    poly = json.loads((P["preprocess"] / "glacierMask.json").read_text())["polygon_xy_fullres"]
    raw_dir = Path(meta["raw_dir"])
    m = pd.read_csv(P["preprocess"] / "manifest.csv",
                    usecols=["frame_id", "path", "t_utc", "segment_id", "usable", "width", "height"])
    use = m[m["usable"]].copy()
    use["t"] = pd.to_datetime(use["t_utc"].str.rstrip("Z"))
    use = use.sort_values("t").reset_index(drop=True)
    pos = {f: i for i, f in enumerate(use["frame_id"])}
    full_w, full_h = int(use["width"].iloc[0]), int(use["height"].iloc[0])
    shifts, src = load_shifts(cache_dir, detect_dir)
    print(f"{len(ev)} events; alignment from {src}; writing {args.format.upper()} to {out_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for e in ev.to_dict("records"):
        seq = frame_sequence(e, use, pos)
        if not seq:
            print(f"  event {e['event_id']}: frames not in the manifest, skipped")
            continue
        out = out_dir / f"event_{int(e['event_id']):04d}.{args.format}"
        jobs.append((e, seq, event_window(e, full_w, full_h),
                     {f: shifts[f] for f, *_ in seq if f in shifts}, raw_dir, out, args.format,
                     poly))
    t0, done = time.time(), set()
    with Pool(args.workers, initializer=deployment.one_thread_worker) as pool:
        for k, (eid, ok, n) in enumerate(pool.imap_unordered(render_event, jobs), start=1):
            if ok:
                done.add(eid)
            else:
                print(f"  event {eid}: could not be made")
            if k % 20 == 0 or k == len(jobs):
                print(f"  {k}/{len(jobs)} events ({time.time() - t0:.0f} s)", flush=True)
    write_index(out_dir, ev.sort_values("event_id"), done, args.format, cfg["site"] or "Camera")
    print(f"Wrote {len(done)} animations and {out_dir / 'index.html'} (open it in a browser)")


if __name__ == "__main__":
    main()
