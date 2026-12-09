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
  f             set the displayed frame as the frame of the event (saved with the
                next label; pause and step to it first)
  c             clear the refined location and frame
  n / space     next event (no label)     b  previous event
  j             jump to the next unreviewed event
  + / -         zoom out / in             p  pause or play the animation
  [ / ]         (paused) step one frame back / forward
  q / Esc       save and quit

Several calving events in one detected window (e.g. a sheet collapse, then a
subaqueous event 3 s later): label the main one as usual, and add each other one as
an extra event: pause, step to the frame where it happens, click where it is, then
press a followed by its style (1-5). Extras are saved in events_reviewed_extra.csv
(style, frame, UTC time, position), linked to the detected event; they follow it when
detection is re-run. d deletes the last extra added to the displayed event.

Labels are saved to events_reviewed.csv (in work_dir/manualReview, or ./output)
after every key that changes one, so you can quit at any time and resume later.

Labels survive re-running detection (longer period, new settings):
  - each session starts by copying events_reviewed.csv (and the unmatched file) to
    backups/, with the date and time in the name (the 30 most recent are kept);
  - labels are matched to the new events by peak frame and position; labels that do
    not match exactly go to the new event that overlaps them in time (MATCH_TIME_PAD_S)
    and lies near them (MATCH_DIST_PX, or overlapping boxes). These are marked
    "carried over from <old event>" in review_method: check them with --recheck;
  - labels whose event is no longer detected are kept in
    events_reviewed_unmatched.csv (added to, never overwritten) and tried again in
    every later session, so they come back if a later run detects the event again.

Usage
  python manualReviewCalving.py                     # all events, in time order
  python manualReviewCalving.py --order size        # largest first
  python manualReviewCalving.py --min-area 1500     # only events at least this big (px)
  python manualReviewCalving.py --min-area-m2 50    # ... or in m2 (needs the image scale)
  python manualReviewCalving.py --recheck           # only labels carried over approximately
  Add --config FILE to choose the deployment (see deployment.py).
"""

import argparse
import json
import shutil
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

LABEL_COLS = ["calving_style", "refined_x", "refined_y", "review_method", "reviewed_at",
              "labelled_as",       # labelled_as: event_key of the event the label was given to
              "refined_frame_id", "refined_t_utc"]   # frame of the event, if set with f
MATCH_TIME_PAD_S = 6.0         # carrying labels over to re-detected events: event times may
MATCH_DIST_PX = 150            # differ by this much, and positions (full-res px) by this much
                               # unless the boxes overlap
BACKUP_KEEP = 30               # dated backups kept in backups/ (most recent)
UNMATCHED_NAME = "events_reviewed_unmatched.csv"
CARRIED = "carried over from"
EXTRA_NAME = "events_reviewed_extra.csv"
EXTRA_COLS = ["extra_id", "parent_labelled_as", "parent_event_id", "calving_style",
              "frame_id", "t_utc", "x", "y", "reviewed_at"]
EXTRA_STYLES = {k: v for k, v in STYLES.items() if k in "12345"}

CONTEXT_FRAMES = 2             # extra frames shown before and after the event
MAX_SEQ_FRAMES = 30            # longer events are subsampled to this many frames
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
C_EXTRA = (255, 80, 255)


# =================================================================================
# Data
# =================================================================================
def event_key(df):
    return df["peak_frame_id"] + "@" + df["x"].round().astype(int).astype(str) + "," + \
        df["y"].round().astype(int).astype(str)


def _times(df, col):
    return pd.to_datetime(df[col].astype(str).str.rstrip("Z"), errors="coerce")


def carry_over(ev, old):
    """Copy labels from `old` (labelled rows of earlier event tables) to the events in
    `ev`. First exact matches (same event_key as now, or as when labelled), then
    approximate ones: an unmatched label
    goes to an unlabelled event that overlaps it in time (+/- MATCH_TIME_PAD_S) and is
    within MATCH_DIST_PX or overlaps its box, closest pairs first, one to one.
    Returns (ev, unmatched old rows, n_exact, n_approx)."""
    ev, old = ev.copy(), old.copy().reset_index(drop=True)
    for c in LABEL_COLS:
        if c not in old:
            old[c] = np.nan if c.startswith("refined") else ""
    old["labelled_as"] = old["labelled_as"].fillna("").astype(str)
    old.loc[old["labelled_as"] == "", "labelled_as"] = old["event_key"]
    pos = {k: j for j, k in enumerate(ev["event_key"])}
    used_new, used_old = set(), set()

    def assign(i, j, note=None):
        for c in LABEL_COLS:
            v = old.at[i, c]
            if c == "review_method":
                v = str(v or "manual").split(f"; {CARRIED}")[0]    # drop earlier notes
                if note:
                    v = f"{v}; {note}"
            ev.iat[j, ev.columns.get_loc(c)] = v
        used_new.add(j)
        used_old.add(i)

    # exact: the event the label was given to is detected again ...
    for i, k in enumerate(old["labelled_as"]):
        j = pos.get(k)
        if j is not None and j not in used_new:
            assign(i, j)
    # ... or the event the label was last attached to
    for i, k in enumerate(old["event_key"]):
        j = pos.get(k)
        if i not in used_old and j is not None and j not in used_new:
            assign(i, j, None if k == old.at[i, "labelled_as"]
                   else f"{CARRIED} {old.at[i, 'labelled_as']}")
    n_exact = len(used_old)

    rest = [i for i in range(len(old)) if i not in used_old]
    if rest and len(ev):
        es, ee, ep = _times(ev, "t_start_utc"), _times(ev, "t_end_utc"), _times(ev, "t_peak_utc")
        os_, oe, op = _times(old, "t_start_utc"), _times(old, "t_end_utc"), _times(old, "t_peak_utc")
        pad = pd.Timedelta(seconds=MATCH_TIME_PAD_S)
        cands = []
        for i in rest:
            o = old.loc[i]
            if pd.isna(os_[i]) or pd.isna(oe[i]):
                continue
            in_time = ((es - pad <= oe[i]) & (ee + pad >= os_[i])).to_numpy()
            dist = np.hypot(ev["x"] - o["x"], ev["y"] - o["y"]).to_numpy()
            boxes = ((ev["bbox_x0"] <= o["bbox_x1"]) & (ev["bbox_x1"] >= o["bbox_x0"])
                     & (ev["bbox_y0"] <= o["bbox_y1"]) & (ev["bbox_y1"] >= o["bbox_y0"])).to_numpy()
            for j in np.flatnonzero(in_time & ((dist <= MATCH_DIST_PX) | boxes)):
                if j not in used_new:
                    dt = abs((ep.iloc[j] - op[i]).total_seconds())
                    cands.append((dt / 3.0 + dist[j] / 50.0, i, j))
        for _, i, j in sorted(cands):
            if i not in used_old and j not in used_new:
                assign(i, j, f"{CARRIED} {old.at[i, 'labelled_as']}")
    unmatched = old.loc[[i for i in range(len(old)) if i not in used_old]]
    return ev, unmatched, n_exact, len(used_old) - n_exact


def backup_labels():
    """Copy events_reviewed.csv, the unmatched and the extra-events file to backups/, dated."""
    stamp = pd.Timestamp.now().strftime("%Y%m%d-%H%M%S")
    bdir = OUT_DIR / "backups"
    for f in (OUT_CSV, OUT_DIR / UNMATCHED_NAME, OUT_DIR / EXTRA_NAME):
        if f.exists():
            bdir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, bdir / f"{f.stem}_{stamp}.csv")
            for old in sorted(bdir.glob(f"{f.stem}_2*.csv"))[:-BACKUP_KEEP]:
                old.unlink()


def load_extras():
    p = OUT_DIR / EXTRA_NAME
    if not p.exists():
        return pd.DataFrame(columns=EXTRA_COLS)
    df = pd.read_csv(p, dtype={"parent_labelled_as": str, "calving_style": str,
                               "frame_id": str, "t_utc": str, "reviewed_at": str})
    return df.reindex(columns=EXTRA_COLS)


def save_extras(df):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p = OUT_DIR / EXTRA_NAME
    tmp = p.with_suffix(".tmp")
    df[EXTRA_COLS].to_csv(tmp, index=False)
    tmp.replace(p)


def parent_key(ev, row):
    """Key that links extra events to a detected event: the event the label was given to
    (stays the same when labels are carried over to a re-detected event)."""
    k = ev.at[row, "labelled_as"]
    return k if isinstance(k, str) and k else ev.at[row, "event_key"]


def read_labels(path):
    df = pd.read_csv(path, dtype={"calving_style": str, "review_method": str, "reviewed_at": str,
                                  "labelled_as": str, "refined_frame_id": str,
                                  "refined_t_utc": str})
    df = df.fillna({"calving_style": "", "review_method": "", "reviewed_at": ""})
    if "event_key" not in df and len(df):
        df["event_key"] = event_key(df)
    return df[df["calving_style"] != ""] if len(df) else df


def load_data(order, min_area, min_area_m2=None, recheck=False):
    for p, step in [(EVENTS_CSV, "autoDetect/detectCalvingEvents.py"),
                    (PREP_DIR / "manifest_meta.json", "preprocess/buildManifest.py")]:
        if not p.exists():
            sys.exit(f"ERROR: {p.resolve()} not found. Run {step} first.")
    meta = json.loads((PREP_DIR / "manifest_meta.json").read_text())
    ev = pd.read_csv(EVENTS_CSV)
    ev["event_key"] = event_key(ev)
    for col, default in [("calving_style", ""), ("refined_x", np.nan), ("refined_y", np.nan),
                         ("review_method", ""), ("reviewed_at", ""), ("labelled_as", ""),
                         ("refined_frame_id", ""), ("refined_t_utc", "")]:
        ev[col] = default

    unm_p = OUT_DIR / UNMATCHED_NAME
    if OUT_CSV.exists() or unm_p.exists():      # resume: carry the labels over
        backup_labels()
        parts = [read_labels(f) for f in (unm_p, OUT_CSV) if f.exists()]
        old = pd.concat([p for p in parts if len(p)], ignore_index=True) if any(
            len(p) for p in parts) else pd.DataFrame(columns=["event_key"] + LABEL_COLS)
        old = old.drop_duplicates("event_key", keep="last")   # events_reviewed.csv wins
        ev, unmatched, n_exact, n_approx = carry_over(ev, old)
        now = pd.Timestamp.now().isoformat(timespec="seconds")
        unmatched = unmatched.copy()
        if "unmatched_since" not in unmatched:
            unmatched["unmatched_since"] = ""
        unmatched["unmatched_since"] = unmatched["unmatched_since"].fillna("").replace("", now)
        save(ev)                                # events_reviewed.csv now matches events.csv
        if len(unmatched) or unm_p.exists():
            tmp = unm_p.with_suffix(".tmp")
            unmatched.to_csv(tmp, index=False)
            tmp.replace(unm_p)
        print(f"Labels: {n_exact} matched exactly"
              + (f", {n_approx} carried over to a slightly different event (check them with "
                 "--recheck)" if n_approx else "")
              + (f", {len(unmatched)} not matched (kept in {UNMATCHED_NAME}; they come "
                 "back if a later detection run finds their events)" if len(unmatched) else "")
              + f". Backup in {OUT_DIR / 'backups'}")

    extras = load_extras()
    if len(extras):                     # link the extra events to this run's events
        keys = {parent_key(ev, r): r for r in ev.index}
        linked = extras["parent_labelled_as"].isin(keys)
        extras.loc[linked, "parent_event_id"] = [int(ev.at[keys[k], "event_id"])
                                                 for k in extras.loc[linked, "parent_labelled_as"]]
        save_extras(extras)
        print(f"Extra events: {int(linked.sum())} linked to detected events"
              + (f", {int((~linked).sum())} whose event is not in this run (kept in "
                 f"{EXTRA_NAME})" if (~linked).any() else ""))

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
    if recheck:
        carried = ev["review_method"].fillna("").str.contains(CARRIED, regex=False)
        view = [i for i in view if carried[i]]

    m = pd.read_csv(PREP_DIR / "manifest.csv", usecols=["frame_id", "path", "t_utc", "usable",
                                                        "segment_id", "width", "height"])
    m = m[m["usable"]].reset_index(drop=True)
    shifts = {}
    if SCORES_CSV.exists():
        s = pd.read_csv(SCORES_CSV, usecols=["frame_id", "dx", "dy"])
        shifts = {f: (dx, dy) for f, dx, dy in zip(s["frame_id"], s["dx"], s["dy"])}
    mask = json.loads((PREP_DIR / "glacierMask.json").read_text())
    return ev, view, m, shifts, Path(meta["raw_dir"]), mask, extras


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
    def __init__(self, ev, view, loader, mask, extras=None):
        self.ev, self.view, self.loader = ev, view, loader
        self.extras = extras if extras is not None else pd.DataFrame(columns=EXTRA_COLS)
        self.t_of = dict(zip(loader.m["frame_id"], loader.m["t_utc"]))
        self.i = self._first_unreviewed()
        self.zoom = 0
        self.click = None              # refined location (full-res), pending
        self.pick_frame = None         # frame of the event (f), pending
        self.paused = False
        self.k = 0                     # displayed frame when paused
        self.shown = (None, [])        # (index, frame ids) of the last rendered frame
        self.adding = False            # a pressed: waiting for the extra event's style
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

    def current_extras(self):
        if not len(self.extras):
            return self.extras
        return self.extras[self.extras["parent_labelled_as"] == parent_key(self.ev, self.view[self.i])]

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
            k = int(np.clip(self.k, 0, n - 1))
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
        self.shown = (k if n else None, ids)
        exs = self.current_extras()
        main_frame = self.pick_frame or (e.refined_frame_id if isinstance(e.refined_frame_id, str)
                                         and e.refined_frame_id else None)
        if n and ids[k] == main_frame:
            label += "  [MAIN EVENT FRAME]"
        if n and len(exs):
            here = exs[exs["frame_id"] == ids[k]]["calving_style"].tolist()
            if here:
                label += "  [EXTRA: " + ", ".join(here) + "]"
        if self.paused:
            label += "  (paused: [ ] step)"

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
            for x_, y_, st in zip(exs["x"], exs["y"], exs["calving_style"]):
                if pd.notna(x_) and pd.notna(y_):
                    cv2.drawMarker(p, to_panel(x_, y_), C_EXTRA, cv2.MARKER_DIAMOND, 18, 2)
                    cv2.putText(p, str(st), (to_panel(x_, y_)[0] + 12, to_panel(x_, y_)[1] - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, C_EXTRA, 1, cv2.LINE_AA)
        cv2.putText(left, label, (8, ph - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(right, "difference x3 (before -> after)", (8, ph - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

        # canvas
        width = 2 * PANEL_W + 10
        ov, ov_y0, ov_s = self.overview
        if ov.shape[1] > width:
            ov = cv2.resize(ov, (width, int(ov.shape[0] * width / ov.shape[1])))
        ov = ov.copy()
        head_h, foot_h = 76, 62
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
        if len(exs) or main_frame:
            parts = ([f"main event frame {main_frame}"] if main_frame else []) + \
                [f"{st} @ {fid} ({str(t)[11:19]})" for st, fid, t in
                 zip(exs["calving_style"], exs["frame_id"], exs["t_utc"])]
            cv2.putText(canvas, ("Extra events: " if len(exs) else "") + "   ".join(parts), (10, 68),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 0, 150), 1, cv2.LINE_AA)
        help1 = "1 waterline  2 ice fall  3 sheet collapse  4 stack topple  5 subaqueous  " \
                "x false pos.  X false pos. + repeats here  u unsure"
        help2 = "click: set location  f: set event frame  c: clear  n/space: next  b: back  " \
                "j: next unreviewed  +/-: zoom  q: save & quit"
        help3 = "p: pause  [ ]: step frames  a + 1-5: add an extra calving event at this frame " \
                "(and click)  d: delete last extra"
        for k_, h_ in enumerate((help1, help2, help3)):
            cv2.putText(canvas, h_, (10, H - 44 + 18 * k_), cv2.FONT_HERSHEY_SIMPLEX, 0.5, C_DIM, 1,
                        cv2.LINE_AA)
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
        old_parent = parent_key(self.ev, row)
        self.ev.at[row, "calving_style"] = style
        self.ev.at[row, "review_method"] = method
        self.ev.at[row, "reviewed_at"] = pd.Timestamp.now().isoformat(timespec="seconds")
        self.ev.at[row, "labelled_as"] = self.ev.at[row, "event_key"]
        if old_parent != self.ev.at[row, "event_key"] and len(self.extras):   # keep extras linked
            hit = self.extras["parent_labelled_as"] == old_parent
            if hit.any():
                self.extras.loc[hit, "parent_labelled_as"] = self.ev.at[row, "event_key"]
                save_extras(self.extras)

    def _goto(self, k):
        self.i = int(np.clip(k, 0, len(self.view) - 1))
        self.click, self.pick_frame, self.t0, self.paused = None, None, time.time(), False
        self.adding, self.k = False, 0

    def _shown_frame(self):
        k, ids = self.shown
        return ids[k] if k is not None and ids else None

    def _add_extra(self, row, style):
        fid = self._shown_frame()
        if fid is None:
            self.message = "frames not loaded yet: nothing added"
            return
        e = self.ev.loc[row]
        x, y = self.click if self.click is not None else (np.nan, np.nan)
        new = {"extra_id": int(pd.to_numeric(self.extras["extra_id"]).max()) + 1
               if len(self.extras) else 1,
               "parent_labelled_as": parent_key(self.ev, row), "parent_event_id": int(e.event_id),
               "calving_style": style, "frame_id": fid, "t_utc": self.t_of.get(fid, ""),
               "x": round(x, 1) if x == x else np.nan, "y": round(y, 1) if y == y else np.nan,
               "reviewed_at": pd.Timestamp.now().isoformat(timespec="seconds")}
        self.extras = pd.concat([self.extras, pd.DataFrame([new])], ignore_index=True)
        save_extras(self.extras)
        self.click = None
        self.message = f"added extra event: {style} at {fid}" + \
            ("" if x == x else " (no location: click first to give one)")

    def handle_key(self, ch):
        """Returns False to quit."""
        row = self.view[self.i]
        e = self.ev.loc[row]
        if self.adding:                       # a was pressed: this key is the extra's style
            self.adding = False
            if ch in EXTRA_STYLES:
                self._add_extra(row, EXTRA_STYLES[ch])
            else:
                self.message = "adding an extra event cancelled"
            return True
        if ch in ("q", "\x1b"):
            return False
        self.message = ""
        if ch in STYLES:
            self._label(row, STYLES[ch], "manual")
            if self.click is not None:
                self.ev.at[row, "refined_x"], self.ev.at[row, "refined_y"] = [round(v, 1) for v in self.click]
            if self.pick_frame is not None:
                self.ev.at[row, "refined_frame_id"] = self.pick_frame
                self.ev.at[row, "refined_t_utc"] = self.t_of.get(self.pick_frame, "")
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
            self.click = self.pick_frame = None
            if not np.isnan(e.refined_x) or (isinstance(e.refined_frame_id, str) and e.refined_frame_id):
                self.ev.at[row, "refined_x"] = self.ev.at[row, "refined_y"] = np.nan
                self.ev.at[row, "refined_frame_id"] = self.ev.at[row, "refined_t_utc"] = ""
                save(self.ev)
        elif ch == "f":
            fid = self._shown_frame()
            if fid is not None:
                self.pick_frame = fid
                self.message = f"event frame set: {fid} (saved with the next label)"
        elif ch == "a":
            self.adding = True
            if not self.paused:
                self.paused, self.k = True, self.shown[0] or 0
            self.message = (f"ADD EXTRA EVENT at {self._shown_frame()}: press 1-5 for its style "
                            "(any other key cancels)")
        elif ch == "d":
            exs = self.current_extras()
            if len(exs):
                last = exs.index[-1]
                gone = self.extras.loc[last]
                self.extras = self.extras.drop(index=last).reset_index(drop=True)
                save_extras(self.extras)
                self.message = f"deleted extra event: {gone['calving_style']} at {gone['frame_id']}"
            else:
                self.message = "no extra events on this event"
        elif ch in ("[", ",", "]", "."):
            if not self.paused:
                self.paused, self.k = True, self.shown[0] or 0
            n = len(self.shown[1])
            self.k = int(np.clip(self.k + (-1 if ch in "[," else 1), 0, max(0, n - 1)))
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
            if self.paused:
                self.k = self.shown[0] or 0          # freeze on the frame being shown
            else:
                self.t0 = time.time()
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
    ap.add_argument("--recheck", action="store_true",
                    help="only show labels carried over approximately from an earlier "
                         "detection run, to confirm them")
    deployment.add_config_arg(ap)
    args = ap.parse_args()
    set_paths(deployment.load(args.config))

    ev, view, m, shifts, raw_dir, mask, extras = load_data(args.order, args.min_area,
                                                           args.min_area_m2, args.recheck)
    if not view:
        sys.exit("No events to review.")
    if not (OUT_CSV.exists()):
        save(ev)
    loader = FrameLoader(m, shifts, raw_dir)
    rv = Reviewer(ev, view, loader, mask, extras)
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
    if len(rv.extras):
        print(f"Extra events ({OUT_DIR / EXTRA_NAME}): {len(rv.extras)}")
        print(rv.extras["calving_style"].value_counts().to_string())


if __name__ == "__main__":
    main()
