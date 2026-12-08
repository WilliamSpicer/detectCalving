#!/usr/bin/env python3
"""
Review and classify the calving events found by autoDetect/detectCalvingEvents.py.

For each event the window shows:
  left    the frames from just before to just after the event, looping, cropped from
          the full-resolution images (aligned, so only real change moves)
  right   the difference between the last frame before and the frame after
  bottom  the whole ice front with the event's position marked

Keys (one key per event: labelling saves and moves on)
  1 waterline   2 ice fall   3 sheet collapse   4 stack topple   5 subaqueous
  x false positive
  X false positive, and also every unreviewed event at the same spot (within
    CLUSTER_DIST_PX) up to CLUSTER_WINDOW_MIN later - use for repeating shadow edges
  u unsure (come back later)
  click         set a refined location (saved with the next label)
  c             clear the refined location
  n / space     next event (no label)     b  previous event
  j             jump to the next unreviewed event
  + / -         zoom out / in             p  pause or play the animation
  q / Esc       save and quit

Labels are saved to events_reviewed.csv (in work_dir/manualReview, or ./output)
after every key that changes one,
so you can quit at any time and resume later. Labels are matched to events by
peak frame and position, so re-running detection with new settings keeps them.

Usage
  python manualReviewCalving.py                     # all events, in time order
  python manualReviewCalving.py --order size        # largest first
  python manualReviewCalving.py --min-area 1500     # only events at least this big (px)
  python manualReviewCalving.py --min-area-m2 50    # ... or in m2 (needs the image scale)
  Add --config FILE to choose the deployment (see deployment.py).
"""

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import deployment  # noqa: E402

# =================================================================================
# Config
# =================================================================================
# Input and output files: set in main() from the deployment config
EVENTS_CSV = SCORES_CSV = PREP_DIR = OUT_DIR = OUT_CSV = None


def set_paths(cfg):
    global EVENTS_CSV, SCORES_CSV, PREP_DIR, OUT_DIR, OUT_CSV
    P = deployment.paths(cfg)
    EVENTS_CSV, SCORES_CSV = P["detect"] / "events.csv", P["detect"] / "frame_scores.csv"
    PREP_DIR, OUT_DIR = P["preprocess"], P["review"]
    OUT_CSV = OUT_DIR / "events_reviewed.csv"

STYLES = {"1": "waterline", "2": "ice_fall", "3": "sheet_collapse",
          "4": "stack_topple", "5": "subaqueous",
          "x": "false_positive", "X": "false_positive", "u": "unsure"}
CLUSTER_DIST_PX = 250          # full-res px, for X
CLUSTER_WINDOW_MIN = 30        # minutes after the current event, for X

CONTEXT_FRAMES = 2             # extra frames shown before and after the event
MAX_SEQ_FRAMES = 14            # longer events are subsampled to this many frames
FRAME_MS = 250                 # animation speed
HOLD_LAST_MS = 900             # pause on the last frame before looping
PANEL_W, PANEL_H = 690, 460    # each of the two main panels (window fits a 1440x900 screen)
OVERVIEW_H = 130
ZOOMS = [1.0, 1.6, 2.5, 4.0]   # window size multipliers (+/-)
MIN_WIN_W, MIN_WIN_H = 600, 400  # full-res px around the event at zoom 1
PREFETCH = 3                   # events loaded ahead in the background
WIN = "Calving review"

C_TEXT, C_DIM, C_BG = (30, 30, 30), (110, 110, 110), (245, 245, 245)
C_BOX, C_CLICK, C_MARK = (0, 220, 255), (255, 255, 0), (0, 0, 255)


# =================================================================================
# Data
# =================================================================================
def event_key(df):
    return df["peak_frame_id"] + "@" + df["x"].round().astype(int).astype(str) + "," + \
        df["y"].round().astype(int).astype(str)


def load_data(order, min_area, min_area_m2=None):
    for p, step in [(EVENTS_CSV, "autoDetect/detectCalvingEvents.py"),
                    (PREP_DIR / "manifest_meta.json", "preprocess/buildManifest.py")]:
        if not p.exists():
            sys.exit(f"ERROR: {p.resolve()} not found. Run {step} first.")
    meta = json.loads((PREP_DIR / "manifest_meta.json").read_text())
    ev = pd.read_csv(EVENTS_CSV)
    ev["event_key"] = event_key(ev)
    for col, default in [("calving_style", ""), ("refined_x", np.nan), ("refined_y", np.nan),
                         ("review_method", ""), ("reviewed_at", "")]:
        ev[col] = default

    if OUT_CSV.exists():   # resume: carry labels over by event_key
        old = pd.read_csv(OUT_CSV, dtype={"calving_style": str, "review_method": str,
                                          "reviewed_at": str}).fillna(
            {"calving_style": "", "review_method": "", "reviewed_at": ""})
        lab = old[old["calving_style"] != ""].set_index("event_key")
        hit = ev["event_key"].isin(lab.index)
        for col in ["calving_style", "refined_x", "refined_y", "review_method", "reviewed_at"]:
            ev.loc[hit, col] = ev.loc[hit, "event_key"].map(lab[col]).values
        lost = len(lab) - int(hit.sum())
        print(f"Resumed {int(hit.sum())} labels from {OUT_CSV.name}"
              + (f"; {lost} labelled events no longer detected (kept in "
                 f"events_reviewed_unmatched.csv)" if lost else ""))
        if lost:
            lab[~lab.index.isin(ev["event_key"])].reset_index().to_csv(
                OUT_DIR / "events_reviewed_unmatched.csv", index=False)

    ev["t"] = pd.to_datetime(ev["t_peak_utc"].str.rstrip("Z"))
    if order == "size":
        ev = ev.sort_values("peak_area_px", ascending=False)
    ev = ev.reset_index(drop=True)
    if "peak_area_m2" not in ev:
        ev["peak_area_m2"] = np.nan                  # events.csv from an older run
    if min_area_m2 is not None:
        if ev["peak_area_m2"].isna().all():
            sys.exit("ERROR: events.csv has no areas in m2: set the image scale in the "
                     "deployment config and re-run detection, or use --min-area.")
        view = ev.index[ev["peak_area_m2"] >= min_area_m2].tolist()
    else:
        view = ev.index[ev["peak_area_px"] >= min_area].tolist()

    m = pd.read_csv(PREP_DIR / "manifest.csv", usecols=["frame_id", "path", "t_utc", "usable",
                                                        "segment_id", "width", "height"])
    m = m[m["usable"]].reset_index(drop=True)
    shifts = {}
    if SCORES_CSV.exists():
        s = pd.read_csv(SCORES_CSV, usecols=["frame_id", "dx", "dy"])
        shifts = {f: (dx, dy) for f, dx, dy in zip(s["frame_id"], s["dx"], s["dy"])}
    mask = json.loads((PREP_DIR / "glacierMask.json").read_text())
    return ev, view, m, shifts, Path(meta["raw_dir"]), mask


def save(ev):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cols = [c for c in ev.columns if c != "t"]
    tmp = OUT_CSV.with_suffix(".tmp")
    ev[cols].to_csv(tmp, index=False)
    tmp.replace(OUT_CSV)          # never leave a half-written file


# =================================================================================
# Frames
# =================================================================================
class FrameLoader:
    """Loads the aligned full-resolution crops for an event, in background threads."""

    def __init__(self, m, shifts, raw_dir, scale=4):
        self.m, self.shifts, self.raw_dir, self.scale = m, shifts, raw_dir, scale
        self.pos = {f: i for i, f in enumerate(m["frame_id"])}
        self.full_w, self.full_h = int(m["width"].iloc[0]), int(m["height"].iloc[0])
        self.pool = ThreadPoolExecutor(max_workers=6)
        self.cache = {}

    def sequence(self, e):
        i0, i1 = self.pos.get(e.before_frame_id), self.pos.get(e.after_frame_id)
        if i0 is None or i1 is None:
            return []
        seg = self.m["segment_id"]
        lo, hi = i0, i1
        for _ in range(CONTEXT_FRAMES):
            if lo > 0 and seg.iloc[lo - 1] == seg.iloc[i0]:
                lo -= 1
            if hi < len(self.m) - 1 and seg.iloc[hi + 1] == seg.iloc[i1]:
                hi += 1
        idx = list(range(lo, hi + 1))
        if len(idx) > MAX_SEQ_FRAMES:   # keep before/after, subsample the middle
            keep = np.unique(np.round(np.linspace(0, len(idx) - 1, MAX_SEQ_FRAMES)).astype(int))
            idx = [idx[k] for k in keep] + [i0, i1]
            idx = sorted(set(idx))
        return [self.m["frame_id"].iloc[i] for i in idx]

    def window(self, e, zoom):
        bw, bh = e.bbox_x1 - e.bbox_x0, e.bbox_y1 - e.bbox_y0
        ww = max(MIN_WIN_W, int(bw * 2.5)) * zoom
        wh = max(MIN_WIN_H, int(bh * 2.5)) * zoom
        ww, wh = max(ww, wh * 1.5), max(wh, ww / 1.5)       # 3:2, like the panels
        ww, wh = int(min(ww, self.full_w)), int(min(wh, self.full_h))
        cx, cy = (e.bbox_x0 + e.bbox_x1) / 2, (e.bbox_y0 + e.bbox_y1) / 2
        x0 = int(np.clip(cx - ww / 2, 0, self.full_w - ww))
        y0 = int(np.clip(cy - wh / 2, 0, self.full_h - wh))
        return x0, y0, x0 + ww, y0 + wh

    def _crop(self, frame_id, win):
        path = self.raw_dir / self.m["path"].iloc[self.pos[frame_id]]
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        x0, y0, x1, y1 = win
        out = np.zeros((y1 - y0, x1 - x0, 3), np.uint8)
        if img is None:
            return out
        dx, dy = self.shifts.get(frame_id, (0.0, 0.0))
        sx = int(round((0 if np.isnan(dx) else dx) * self.scale))
        sy = int(round((0 if np.isnan(dy) else dy) * self.scale))
        H, W = img.shape[:2]
        xa, ya, xb, yb = max(0, x0 + sx), max(0, y0 + sy), min(W, x1 + sx), min(H, y1 + sy)
        out[ya - (y0 + sy):yb - (y0 + sy), xa - (x0 + sx):xb - (x0 + sx)] = img[ya:yb, xa:xb]
        return out

    def request(self, e, zoom):
        key = (e.event_key, zoom)
        if key not in self.cache:
            win = self.window(e, zoom)
            ids = self.sequence(e)
            self.cache[key] = (win, ids, [self.pool.submit(self._crop, f, win) for f in ids])
        return self.cache[key]

    def trim(self, keep_keys):
        for k in [k for k in self.cache if k[0] not in keep_keys]:
            del self.cache[k]


# =================================================================================
# Reviewer
# =================================================================================
class Reviewer:
    def __init__(self, ev, view, loader, mask):
        self.ev, self.view, self.loader = ev, view, loader
        self.i = self._first_unreviewed()
        self.zoom = 0
        self.click = None              # refined location (full-res), pending
        self.paused = False
        self.t0 = time.time()
        self.message = ""
        self.layout = None
        self.overview = self._overview(mask)

    # ---- helpers
    def _first_unreviewed(self):
        for k, r in enumerate(self.view):
            if self.ev.at[r, "calving_style"] in ("", "unsure"):
                return k
        return 0

    def _overview(self, mask):
        fid = mask["reference_frame_id"]
        ld = self.loader
        path = ld.raw_dir / ld.m.loc[ld.m["frame_id"] == fid, "path"].iloc[0]
        img = cv2.imread(str(path), cv2.IMREAD_REDUCED_COLOR_4)
        poly = np.array(mask["polygon_xy_fullres"]) / 4
        y0 = max(0, int(poly[:, 1].min()) - 40)
        y1 = min(img.shape[0], int(poly[:, 1].max()) + 25)
        strip = img[y0:y1].copy()
        cv2.polylines(strip, [np.round(poly - [0, y0]).astype(np.int32)], True, (0, 200, 0), 1)
        s = OVERVIEW_H / strip.shape[0]
        return cv2.resize(strip, (int(strip.shape[1] * s), OVERVIEW_H)), y0, s

    def current(self):
        return self.ev.loc[self.view[self.i]]

    def counts(self):
        s = self.ev.loc[self.view, "calving_style"]
        done = int((s != "").sum())
        return done, int((s == "false_positive").sum()), int((s == "unsure").sum())

    # ---- drawing
    def render(self, now=None):
        e = self.current()
        zoom = ZOOMS[self.zoom]
        win, ids, futs = self.loader.request(e, zoom)
        for k in range(1, PREFETCH + 1):         # prefetch the next events
            if self.i + k < len(self.view):
                self.loader.request(self.ev.loc[self.view[self.i + k]], zoom)
        keep = {self.ev.at[self.view[j], "event_key"]
                for j in range(max(0, self.i - 1), min(len(self.view), self.i + PREFETCH + 1))}
        self.loader.trim(keep)

        ready = [f.result() if f.done() else None for f in futs]
        x0, y0, x1, y1 = win
        s = min(PANEL_W / (x1 - x0), PANEL_H / (y1 - y0))
        pw, ph = int((x1 - x0) * s), int((y1 - y0) * s)

        # left: animation
        now = time.time() if now is None else now
        n = len(ready)
        cycle = n * FRAME_MS + HOLD_LAST_MS
        if n == 0:
            k = 0
        elif self.paused:
            k = n - 1
        else:
            k = min(n - 1, int(((now - self.t0) * 1000) % cycle // FRAME_MS))
        left = np.full((ph, pw, 3), 60, np.uint8)
        if n and ready[k] is not None:
            left = cv2.resize(ready[k], (pw, ph), interpolation=cv2.INTER_AREA)
        label = "loading..." if n and ready[k] is None else \
            (f"{ids[k]}  ({k + 1}/{n})" if n else "frames not found")
        if n and ids[k] == e.before_frame_id:
            label += "  BEFORE"
        if n and ids[k] == e.after_frame_id:
            label += "  AFTER"

        # right: difference (before -> after)
        right = np.full((ph, pw, 3), 30, np.uint8)
        if n:
            try:
                b = ready[ids.index(e.before_frame_id)]
                a = ready[ids.index(e.after_frame_id)]
            except ValueError:
                b = a = None
            if b is not None and a is not None:
                d = cv2.absdiff(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), cv2.cvtColor(b, cv2.COLOR_BGR2GRAY))
                d = cv2.applyColorMap(cv2.convertScaleAbs(d, alpha=3.0), cv2.COLORMAP_INFERNO)
                right = cv2.resize(d, (pw, ph), interpolation=cv2.INTER_AREA)

        def to_panel(x, y):
            return int((x - x0) * s), int((y - y0) * s)

        for p in (left, right):
            cv2.rectangle(p, to_panel(e.bbox_x0, e.bbox_y0), to_panel(e.bbox_x1, e.bbox_y1),
                          C_BOX, 1, cv2.LINE_AA)
            pt = self.click or ((e.refined_x, e.refined_y) if not np.isnan(e.refined_x) else None)
            if pt is not None:
                cv2.drawMarker(p, to_panel(*pt), C_CLICK, cv2.MARKER_CROSS, 22, 2)
        cv2.putText(left, label, (8, ph - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(right, "difference x3 (before -> after)", (8, ph - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

        # canvas
        width = 2 * PANEL_W + 10
        ov, ov_y0, ov_s = self.overview
        if ov.shape[1] > width:
            ov = cv2.resize(ov, (width, int(ov.shape[0] * width / ov.shape[1])))
        ov = ov.copy()
        head_h, foot_h = 56, 44
        H = head_h + PANEL_H + 8 + ov.shape[0] + foot_h
        canvas = np.full((H, width, 3), C_BG, np.uint8)
        canvas[head_h:head_h + ph, 0:pw] = left
        canvas[head_h:head_h + ph, PANEL_W + 10:PANEL_W + 10 + pw] = right
        oy = head_h + PANEL_H + 8
        f = ov.shape[1] / self.overview[0].shape[1]       # overview -> canvas scale
        mx = int(e.x / 4 * ov_s * f)                      # full-res -> 1/4 -> overview -> canvas
        my = int((e.y / 4 - ov_y0) * ov_s * f)
        cv2.circle(ov, (mx, my), 7, C_MARK, 2, cv2.LINE_AA)
        ox = (width - ov.shape[1]) // 2
        canvas[oy:oy + ov.shape[0], ox:ox + ov.shape[1]] = ov
        cv2.putText(canvas, "position on front", (10, oy + 18), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, C_DIM, 1, cv2.LINE_AA)

        done, fp, unsure = self.counts()
        style = e.calving_style or "-"
        cv2.putText(canvas, f"Event {e.event_id}  ({self.i + 1}/{len(self.view)})   "
                    f"{e.t_peak_utc}   area {int(e.peak_area_px):,} px"
                    + (f" ({e.peak_area_m2:,.0f} m2)" if pd.notna(e.peak_area_m2) else "")
                    + "   "
                    f"{int(e.n_flagged_frames)} flagged frames", (10, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, C_TEXT, 1, cv2.LINE_AA)
        cv2.putText(canvas, f"Label: {style}" + (f"   [{e.review_method}]" if e.review_method else "")
                    + f"      reviewed {done}/{len(self.view)}  (false positive {fp}, unsure {unsure})"
                    + (f"      {self.message}" if self.message else ""),
                    (10, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (0, 120, 0) if e.calving_style else C_DIM, 1, cv2.LINE_AA)
        help1 = "1 waterline  2 ice fall  3 sheet collapse  4 stack topple  5 subaqueous  " \
                "x false pos.  X false pos. + repeats here  u unsure"
        help2 = "click: set location  c: clear  n/space: next  b: back  j: next unreviewed  " \
                "+/-: zoom  p: pause  q: save & quit"
        cv2.putText(canvas, help1, (10, H - 26), cv2.FONT_HERSHEY_SIMPLEX, 0.5, C_DIM, 1, cv2.LINE_AA)
        cv2.putText(canvas, help2, (10, H - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, C_DIM, 1, cv2.LINE_AA)
        self.layout = (head_h, pw, ph, s, x0, y0)
        return canvas

    # ---- input
    def on_mouse(self, event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN or self.layout is None:
            return
        head_h, pw, ph, s, x0, y0 = self.layout
        for left in (0, PANEL_W + 10):
            if left <= x < left + pw and head_h <= y < head_h + ph:
                self.click = (x0 + (x - left) / s, y0 + (y - head_h) / s)
                self.message = f"location set ({self.click[0]:.0f}, {self.click[1]:.0f})"

    def _label(self, row, style, method):
        self.ev.at[row, "calving_style"] = style
        self.ev.at[row, "review_method"] = method
        self.ev.at[row, "reviewed_at"] = pd.Timestamp.now().isoformat(timespec="seconds")

    def _goto(self, k):
        self.i = int(np.clip(k, 0, len(self.view) - 1))
        self.click, self.t0, self.paused = None, time.time(), False

    def handle_key(self, ch):
        """Returns False to quit."""
        if ch in ("q", "\x1b"):
            return False
        row = self.view[self.i]
        e = self.ev.loc[row]
        self.message = ""
        if ch in STYLES:
            self._label(row, STYLES[ch], "manual")
            if self.click is not None:
                self.ev.at[row, "refined_x"], self.ev.at[row, "refined_y"] = [round(v, 1) for v in self.click]
            n_extra = 0
            if ch == "X":
                near = ((self.ev["calving_style"].isin(["", "unsure"]))
                        & ((self.ev["x"] - e.x).abs() <= CLUSTER_DIST_PX)
                        & ((self.ev["y"] - e.y).abs() <= CLUSTER_DIST_PX)
                        & (self.ev["t"] > e.t)
                        & (self.ev["t"] <= e.t + pd.Timedelta(minutes=CLUSTER_WINDOW_MIN)))
                for r in self.ev.index[near]:
                    self._label(r, "false_positive", f"cluster of event {e.event_id}")
                n_extra = int(near.sum())
            save(self.ev)
            nxt = self._next_unreviewed(self.i + 1)
            self._goto(nxt if nxt is not None else self.i)
            self.message = f"saved: event {e.event_id} = {STYLES[ch]}" + \
                (f" (+{n_extra} repeats)" if n_extra else "") + \
                ("" if nxt is not None else "   ALL EVENTS REVIEWED")
        elif ch == "c":
            self.click = None
            if not np.isnan(e.refined_x):
                self.ev.at[row, "refined_x"] = self.ev.at[row, "refined_y"] = np.nan
                save(self.ev)
        elif ch in ("n", " "):
            self._goto(self.i + 1)
        elif ch == "b":
            self._goto(self.i - 1)
        elif ch == "j":
            nxt = self._next_unreviewed(self.i + 1)
            if nxt is None:
                self.message = "no unreviewed events after this one"
            else:
                self._goto(nxt)
        elif ch in ("+", "="):
            self.zoom = min(self.zoom + 1, len(ZOOMS) - 1)
        elif ch in ("-", "_"):
            self.zoom = max(self.zoom - 1, 0)
        elif ch == "p":
            self.paused = not self.paused
        return True

    def _next_unreviewed(self, start):
        for k in range(start, len(self.view)):
            if self.ev.at[self.view[k], "calving_style"] == "":
                return k
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--order", choices=["time", "size"], default="time",
                    help="review in time order (default) or largest first")
    ap.add_argument("--min-area", type=float, default=0,
                    help="only show events with at least this area (full-res px)")
    ap.add_argument("--min-area-m2", type=float, default=None,
                    help="only show events with at least this area in m2")
    deployment.add_config_arg(ap)
    args = ap.parse_args()
    set_paths(deployment.load(args.config))

    ev, view, m, shifts, raw_dir, mask = load_data(args.order, args.min_area, args.min_area_m2)
    if not view:
        sys.exit("No events to review.")
    if not (OUT_CSV.exists()):
        save(ev)
    loader = FrameLoader(m, shifts, raw_dir)
    rv = Reviewer(ev, view, loader, mask)
    print(f"{len(view)} events to show, starting at {rv.i + 1}. Press q to save and quit.")

    cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WIN, rv.on_mouse)
    while True:
        cv2.imshow(WIN, rv.render())
        k = cv2.waitKey(30)
        if k == -1:
            if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                break                      # window closed with the mouse
            continue
        if not rv.handle_key(chr(k & 0xFF)):
            break
    save(rv.ev)
    cv2.destroyAllWindows()
    loader.pool.shutdown(wait=False, cancel_futures=True)
    done, fp, unsure = rv.counts()
    counts = rv.ev.loc[view, "calving_style"].replace("", "unreviewed").value_counts()
    print(f"Saved {OUT_CSV}: reviewed {done}/{len(view)}")
    print(counts.to_string())


if __name__ == "__main__":
    main()
