#!/usr/bin/env python3
"""
Calving catalogue and summary from the manual review.

Combines every documented calving event into one table:
  - detected events labelled as calving (not false positive, unsure or unreviewed),
    at the frame set with f during review if there is one, else at the event's peak;
  - extra calving events added during review (a + style), at their own frame.

Calving rates use only the hours that are fully reviewed (every detected event in the
hour has a label) and divide by the hours actually observed (coverage_hourly.csv), so
a partly reviewed record or gaps in the images do not lower the rate.

Outputs (in work_dir/analysis, or ./output)
  calving_catalogue.csv   one row per calving event (see the column notes at the bottom)
  calving_hourly.csv      per clock hour: hours observed, whether fully reviewed, calving
                          events by style, rate per observed hour
  calving_summary.txt     counts by style, review progress, rates
  calving_rate.png        calving events per observed hour, by style, over time
  calving_sizes.png       number of events at least a given size (detected events, m2)
  calving_positions.png   where along the front the events are, by style
  calving_map.png         every calving event as a dot coloured by style, on a median
                          image of the front (median_background.jpg, made once and reused)

Usage
  python summariseCalving.py
  python summariseCalving.py --min-area-m2 20     # only detected events at least this big
                                                  # (their extras included)
  python summariseCalving.py --map-frames 61      # median of more frames for the background
  python summariseCalving.py --rebuild-background # remake the median image
  python summariseCalving.py --full-frame         # map on the whole image, not the front only
"""

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import deployment  # noqa: E402

# Calving styles in a fixed order; each keeps its colour in every figure
STYLES = ["waterline", "ice_fall", "sheet_collapse", "stack_topple", "subaqueous"]
STYLE_LABEL = {"waterline": "Waterline", "ice_fall": "Ice fall", "sheet_collapse": "Sheet collapse",
               "stack_topple": "Stack topple", "subaqueous": "Subaqueous"}
COLOR = {"waterline": "#257de0", "ice_fall": "#f47230", "sheet_collapse": "#00b894",
         "stack_topple": "#f2a600", "subaqueous": "#ee7fac"}
C_TEXT, C_TEXT_2, C_GRID, C_NOT_REVIEWED = "#191919", "#666666", "#e6e6e6", "#d9d9d9"
NOT_CALVING = {"", "false_positive", "unsure"}
POSITION_BIN_PX = 200
BG_SCALE = 2              # the median background is made at 1/2 resolution
BG_NAME = "median_background.jpg"
MAP_MARGIN_PX = 250       # full-res px around the ice front (and the events) on the map


def utc(s):
    return pd.to_datetime(s.astype(str).str.rstrip("Z"), errors="coerce")


def parent_key(df):
    k = df["labelled_as"].fillna("").astype(str) if "labelled_as" in df else pd.Series("", index=df.index)
    return k.where(k != "", df["event_key"])


# ---------------------------------------------------------------- catalogue
def build_catalogue(ev, extras, min_area_m2):
    ev = ev.copy()
    ev["calving_style"] = ev["calving_style"].fillna("")
    for c in ("refined_frame_id", "refined_t_utc", "labelled_as"):
        if c not in ev:
            ev[c] = ""
    if "peak_area_m2" not in ev:
        ev["peak_area_m2"] = np.nan
    ev["parent_key"] = parent_key(ev)
    if min_area_m2 is not None:
        if ev["peak_area_m2"].isna().all():
            sys.exit("ERROR: no areas in m2 (set the image scale and re-run detection).")
        ev = ev[ev["peak_area_m2"] >= min_area_m2]

    rows = []
    for e in ev[~ev["calving_style"].isin(NOT_CALVING)].to_dict("records"):
        has_frame = isinstance(e["refined_t_utc"], str) and e["refined_t_utc"]
        has_xy = pd.notna(e.get("refined_x")) and pd.notna(e.get("refined_y"))
        rows.append({
            "source": "detected", "event_id": e["event_id"], "calving_style": e["calving_style"],
            "t_utc": e["refined_t_utc"] if has_frame else e["t_peak_utc"],
            "time_from": "frame set in review" if has_frame else "detected peak",
            "frame_id": e["refined_frame_id"] if has_frame else e["peak_frame_id"],
            "x": e["refined_x"] if has_xy else e["x"], "y": e["refined_y"] if has_xy else e["y"],
            "position_from": "clicked in review" if has_xy else "detected centre",
            "area_px": e["peak_area_px"], "area_m2": e["peak_area_m2"],
            "t_start_utc": e["t_start_utc"], "t_end_utc": e["t_end_utc"],
            "window_key": e["parent_key"], "review_method": e.get("review_method", ""),
            "reviewed_at": e.get("reviewed_at", "")})

    n_orphans = 0
    if len(extras):
        by_key = ev.set_index("parent_key")
        for x in extras.to_dict("records"):
            k = x["parent_labelled_as"]
            parent = by_key.loc[k] if k in by_key.index else None
            if parent is None:
                if min_area_m2 is not None:
                    continue             # parent below the size threshold (or not detected)
                n_orphans += 1
            rows.append({
                "source": "extra (added in review)",
                "event_id": parent["event_id"] if parent is not None else np.nan,
                "calving_style": x["calving_style"], "t_utc": x["t_utc"],
                "time_from": "frame set in review", "frame_id": x["frame_id"],
                "x": x["x"] if pd.notna(x["x"]) else (parent["x"] if parent is not None else np.nan),
                "y": x["y"] if pd.notna(x["y"]) else (parent["y"] if parent is not None else np.nan),
                "position_from": "clicked in review" if pd.notna(x["x"]) else "detected centre",
                "area_px": np.nan, "area_m2": np.nan,
                "t_start_utc": parent["t_start_utc"] if parent is not None else "",
                "t_end_utc": parent["t_end_utc"] if parent is not None else "",
                "window_key": k, "review_method": "extra event", "reviewed_at": x["reviewed_at"]})

    cat = pd.DataFrame(rows)
    if cat.empty:
        return cat, ev, n_orphans
    cat["t"] = utc(cat["t_utc"])
    cat = cat.sort_values("t").reset_index(drop=True)
    cat.insert(0, "calving_id", np.arange(1, len(cat) + 1))
    cat["events_in_window"] = cat.groupby("window_key")["calving_id"].transform("size")
    return cat, ev, n_orphans


# ---------------------------------------------------------------- hourly rates
def hourly(cat, ev, cov, period):
    cov = cov.copy()
    cov["hour"] = utc(cov["hour_start_utc"])
    lo, hi = period
    cov = cov[(cov["hour"] >= lo.floor("h")) & (cov["hour"] <= hi)].copy()
    ev_t = utc(ev["t_peak_utc"]).dt.floor("h")
    open_ = ev["calving_style"].isin(["", "unsure"])
    unrev = ev_t[open_].value_counts()
    cov["n_detected"] = cov["hour"].map(ev_t.value_counts()).fillna(0).astype(int)
    cov["n_not_reviewed"] = cov["hour"].map(unrev).fillna(0).astype(int)
    cov["fully_reviewed"] = cov["n_not_reviewed"] == 0
    hrs = cat["t"].dt.floor("h") if len(cat) else pd.Series(dtype="datetime64[ns]")
    for s in STYLES:
        cov[f"n_{s}"] = cov["hour"].map(hrs[cat["calving_style"] == s].value_counts()
                                        if len(cat) else pd.Series(dtype=int)).fillna(0).astype(int)
    cov["n_calving"] = cov[[f"n_{s}" for s in STYLES]].sum(axis=1)
    ok = cov["fully_reviewed"] & (cov["observed_h"] >= 0.05)
    cov["calving_per_observed_h"] = (cov["n_calving"] / cov["observed_h"]).where(ok).round(2)
    return cov


# ---------------------------------------------------------------- figures
def style_axes(ax):
    ax.grid(axis="y", color=C_GRID, lw=0.8, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(C_TEXT_2)
    ax.spines["bottom"].set_color(C_TEXT_2)
    ax.tick_params(colors=C_TEXT_2)


def legend_handles(styles):
    return [Patch(facecolor=COLOR[s], label=STYLE_LABEL[s]) for s in styles]


def fig_rate(hr, site, out):
    present = [s for s in STYLES if hr[f"n_{s}"].sum()]
    fig, ax = plt.subplots(figsize=(11, 4.2))
    width = pd.Timedelta(minutes=52)
    x = hr["hour"] + pd.Timedelta(minutes=30)
    good = hr["fully_reviewed"] & (hr["observed_h"] >= 0.05)
    bottom = np.zeros(len(hr))
    for s in present:
        v = np.where(good, hr[f"n_{s}"] / hr["observed_h"].where(good, 1), 0)
        ax.bar(x, v, width=width, bottom=bottom, color=COLOR[s], edgecolor="white",
               linewidth=0.8, zorder=3)
        bottom += v
    ymax = max(1.0, bottom.max() * 1.1)
    bad = ~good
    if bad.any():                        # hours not counted: shaded, so gaps are visible
        ax.bar(x[bad], ymax, width=width, color=C_NOT_REVIEWED, edgecolor="none", zorder=1)
    ax.set_ylim(0, ymax)
    ax.set_ylabel("Calving events per observed hour")
    style_axes(ax)
    loc = mdates.AutoDateLocator(minticks=6, maxticks=14)
    ax.xaxis.set_major_locator(loc)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc, show_offset=False))
    ax.set_xlabel("Time (UTC)")
    handles = legend_handles(present)
    if bad.any():
        handles.append(Patch(facecolor=C_NOT_REVIEWED, label="Not fully reviewed or not observed "
                                                             "(not counted)"))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3,
              frameon=False, fontsize=8.5)
    n_h = hr.loc[good, "observed_h"].sum()
    rate = hr.loc[good, "n_calving"].sum() / n_h if n_h else float("nan")
    # fig.suptitle(f"{site}: calving rate", x=0.07, ha="left", fontsize=12, fontweight="bold")
    # fig.text(0.07, 0.9, f"{int(hr.loc[good, 'n_calving'].sum())} calving events in "
    #          f"{n_h:.1f} fully reviewed observed hours = {rate:.2f} per hour",
    #          ha="left", fontsize=9, color=C_TEXT_2)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.83, bottom=0.3)
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)


def fig_sizes(cat, site, out):
    d = cat[(cat["source"] == "detected") & cat["area_m2"].notna()]
    if d.empty:
        return False
    fig, ax = plt.subplots(figsize=(7, 5))
    present = [s for s in STYLES if (d["calving_style"] == s).any()]
    for s in present:
        a = np.sort(d.loc[d["calving_style"] == s, "area_m2"].to_numpy())[::-1]
        ax.step(a, np.arange(1, len(a) + 1), where="post", color=COLOR[s], lw=2,
                label=f"{STYLE_LABEL[s]} ({len(a)})", zorder=3)
    a = np.sort(d["area_m2"].to_numpy())[::-1]
    ax.step(a, np.arange(1, len(a) + 1), where="post", color=C_TEXT, lw=2,
            label=f"All detected calving ({len(a)})", zorder=4)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Area of the changed ice face (m²)")
    ax.set_ylabel("Number of events at least this big")
    style_axes(ax)
    ax.grid(axis="x", color=C_GRID, lw=0.8, zorder=0)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    shared = int((d["events_in_window"] > 1).sum())
    # fig.suptitle(f"{site}: calving event sizes", x=0.1, ha="left", fontsize=12, fontweight="bold")
    # note = "Detected events only (extras added in review have no area of their own)."
    # if shared:
    #     note += (f"\n{shared} of them {'shares its' if shared == 1 else 'share their'} window with "
    #              "other calving events: the area covers all of them.")
    # fig.text(0.1, 0.885, note, ha="left", fontsize=8.5, color=C_TEXT_2, va="top")
    fig.subplots_adjust(left=0.12, right=0.97, top=0.8, bottom=0.11)
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)
    return True


def fig_positions(cat, full_w, site, out):
    d = cat[cat["x"].notna()]
    if d.empty:
        return
    present = [s for s in STYLES if (d["calving_style"] == s).any()]
    edges = np.arange(0, full_w + POSITION_BIN_PX, POSITION_BIN_PX)
    centres = (edges[:-1] + edges[1:]) / 2
    fig, ax = plt.subplots(figsize=(11, 4))
    bottom = np.zeros(len(centres))
    for s in present:
        n, _ = np.histogram(d.loc[d["calving_style"] == s, "x"], bins=edges)
        ax.bar(centres, n, width=POSITION_BIN_PX * 0.92, bottom=bottom, color=COLOR[s],
               edgecolor="white", linewidth=0.8, zorder=3)
        bottom += n
    ax.set_xlim(0, full_w)
    ax.set_xlabel("Position (image pixels)")
    ax.set_ylabel("Calving events")
    style_axes(ax)
    ax.legend(handles=legend_handles(present), loc="upper center", bbox_to_anchor=(0.5, -0.22),
              ncol=5, frameon=False, fontsize=8.5)
    # fig.suptitle(f"{site}: where calving happens along the front", x=0.07, ha="left",
    #              fontsize=12, fontweight="bold")
    # fig.text(0.07, 0.9, f"{len(d)} calving events (detected and extra), in {POSITION_BIN_PX} px bins",
    #          ha="left", fontsize=9, color=C_TEXT_2)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.83, bottom=0.3)
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- map
def _read_aligned(path, dx, dy):
    """Raw frame at 1/BG_SCALE resolution, moved onto the reference frame (shifts in full-res px)."""
    img = cv2.imread(str(path), cv2.IMREAD_REDUCED_COLOR_2)
    if img is None:
        return None
    M = np.float32([[1, 0, -dx / BG_SCALE], [0, 1, -dy / BG_SCALE]])
    return cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)


def median_background(P, n_frames, out_dir, rebuild, workers):
    """Median of n_frames frames spread evenly over the detection period, each aligned
    with the detection shifts so the median is sharp. Saved and reused."""
    img_p, meta_p = out_dir / BG_NAME, out_dir / "median_background.json"
    fs_p = P["detect"] / "frame_scores.csv"
    if not fs_p.exists():
        print(f"  (no {fs_p.name}: no map)")
        return None
    fs = pd.read_csv(fs_p, usecols=["frame_id", "t_utc", "flagged", "exposure_change", "dx", "dy"])
    ok = fs["dx"].notna() & fs["dy"].notna() & ~fs["flagged"].astype(bool) \
        & ~fs["exposure_change"].astype(bool)
    fs = fs[ok].reset_index(drop=True)
    if fs.empty:
        return None
    pick = fs.iloc[np.unique(np.linspace(0, len(fs) - 1, n_frames).round().astype(int))]
    want = {"frames": pick["frame_id"].tolist(), "scale": BG_SCALE}
    if img_p.exists() and meta_p.exists() and not rebuild:
        if json.loads(meta_p.read_text()).get("frames") == want["frames"]:
            img = cv2.imread(str(img_p), cv2.IMREAD_COLOR)
            if img is not None:
                print(f"Map background: {img_p.name} (reused; --rebuild-background to remake)")
                return img
    meta = json.loads((P["preprocess"] / "manifest_meta.json").read_text())
    m = pd.read_csv(P["preprocess"] / "manifest.csv", usecols=["frame_id", "path"])
    path_of = dict(zip(m["frame_id"], m["path"]))
    raw_dir = Path(meta["raw_dir"])
    print(f"Map background: median of {len(pick)} aligned frames "
          f"({pick['t_utc'].iloc[0]} -> {pick['t_utc'].iloc[-1]}) ...")
    with ThreadPoolExecutor(workers) as pool:
        imgs = list(pool.map(lambda r: _read_aligned(raw_dir / path_of[r[0]], r[1] * 4, r[2] * 4),
                             zip(pick["frame_id"], pick["dx"], pick["dy"])))
    imgs = [i for i in imgs if i is not None]
    if not imgs:
        print("  (no frames could be read: no map)")
        return None
    h, w = imgs[0].shape[:2]
    imgs = [i for i in imgs if i.shape[:2] == (h, w)]
    stack = np.stack(imgs)
    med = np.empty((h, w, 3), np.uint8)
    for r0 in range(0, h, 128):          # in strips: a float median of the whole stack is GBs
        med[r0:r0 + 128] = np.median(stack[:, r0:r0 + 128], axis=0).round().astype(np.uint8)
    cv2.imwrite(str(img_p), med, [cv2.IMWRITE_JPEG_QUALITY, 92])
    want.update(n_read=len(imgs), first_utc=pick["t_utc"].iloc[0], last_utc=pick["t_utc"].iloc[-1],
                note="frames shifted onto the glacier mask's reference frame with the detection "
                     "alignment shifts (frame_scores.csv dx, dy x 4 = full-res px)")
    meta_p.write_text(json.dumps(want, indent=1))
    return med


def fig_map(cat, bg, mask, site, out, full_frame, n_bg):
    d = cat[cat["x"].notna() & cat["y"].notna()]
    H, W = bg.shape[0] * BG_SCALE, bg.shape[1] * BG_SCALE
    if full_frame or mask is None:
        x0, y0, x1, y1 = 0, 0, W, H
    else:
        poly = np.asarray(mask["polygon_xy_fullres"], float)
        xs = np.r_[poly[:, 0], d["x"]]
        ys = np.r_[poly[:, 1], d["y"]]
        x0, x1 = max(0, xs.min() - MAP_MARGIN_PX), min(W, xs.max() + MAP_MARGIN_PX)
        y0, y1 = max(0, ys.min() - MAP_MARGIN_PX), min(H, ys.max() + MAP_MARGIN_PX)
    crop = bg[int(y0 / BG_SCALE):int(np.ceil(y1 / BG_SCALE)), int(x0 / BG_SCALE):int(np.ceil(x1 / BG_SCALE))]
    # Grey, slightly faded background, so the coloured dots carry the colour
    grey = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
    grey = (0.8 * grey + 0.2 * 255).astype(np.uint8)

    fig_w = 12
    img_h = fig_w * 0.96 * (y1 - y0) / (x1 - x0)
    fig = plt.figure(figsize=(fig_w, img_h + 1.6))
    top = 1 - 0.75 / (img_h + 1.6)
    bottom = 0.85 / (img_h + 1.6)
    ax = fig.add_axes([0.02, bottom, 0.96, top - bottom])
    ax.imshow(grey, cmap="gray", vmin=0, vmax=255, extent=(x0, x1, y1, y0), interpolation="lanczos")
    present = [s for s in STYLES if (d["calving_style"] == s).any()]
    # Commonest style first, so rarer styles are drawn on top
    for s in sorted(present, key=lambda s: -(d["calving_style"] == s).sum()):
        p = d[d["calving_style"] == s]
        ax.scatter(p["x"], p["y"], s=30, color=COLOR[s], edgecolors=C_TEXT, linewidths=0.6,
                   alpha=0.9, zorder=3)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y1, y0)
    ax.set_yticks([])
    ax.set_xlabel("Position (image pixels)",
                  color=C_TEXT_2, fontsize=8.5)
    ax.tick_params(axis="x", colors=C_TEXT_2, labelsize=8, length=3)
    for sp in ax.spines.values():
        sp.set_visible(False)
    handles = [plt.Line2D([], [], marker="o", ls="", markersize=6.5, markerfacecolor=COLOR[s],
                          markeredgecolor=C_TEXT, markeredgewidth=0.6,
                          label=f"{STYLE_LABEL[s]} ({int((d['calving_style'] == s).sum())})")
               for s in present]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False,
               fontsize=9, bbox_to_anchor=(0.5, 0.0))
    # fig.text(0.02, 1 - 0.3 / (img_h + 1.6), f"{site}", ha="left",
    #          fontsize=12, fontweight="bold", va="center")
    # fig.text(0.02, 1 - 0.55 / (img_h + 1.6),
    #          f"{len(d)} calving events (detected and extra), at the position clicked in review or "
    #          f"else the detected centre. Background: median of {n_bg} aligned frames.",
    #          ha="left", fontsize=8.5, color=C_TEXT_2, va="center")
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    deployment.add_config_arg(ap)
    ap.add_argument("--min-area-m2", type=float, default=None,
                    help="only detected events at least this big (and their extra events)")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--map-frames", type=int, default=31,
                    help="frames in the median background of the map (default 31)")
    ap.add_argument("--rebuild-background", action="store_true",
                    help="remake the median background even if one exists")
    ap.add_argument("--full-frame", action="store_true",
                    help="map on the whole image (default: the ice front and the events)")
    ap.add_argument("--no-map", action="store_true", help="skip the map (reads raw images)")
    deployment.add_workers_arg(ap)
    args = ap.parse_args()

    cfg = deployment.load(args.config)
    P = deployment.paths(cfg)
    out_dir = args.out_dir or P["analysis"]
    out_dir.mkdir(parents=True, exist_ok=True)
    rev_p = P["review"] / "events_reviewed.csv"
    if not rev_p.exists():
        sys.exit(f"ERROR: {rev_p} not found. Review events with manualReviewCalving.py first.")
    ev = pd.read_csv(rev_p, dtype={"calving_style": str, "labelled_as": str,
                                   "refined_frame_id": str, "refined_t_utc": str,
                                   "review_method": str, "reviewed_at": str})
    ex_p = P["review"] / "events_reviewed_extra.csv"
    extras = pd.read_csv(ex_p, dtype={"parent_labelled_as": str, "calving_style": str,
                                      "frame_id": str, "t_utc": str}) if ex_p.exists() else pd.DataFrame()
    site = cfg["site"] or "Camera"

    cat, ev_used, n_orphans = build_catalogue(ev, extras, args.min_area_m2)
    cols = ["calving_id", "calving_style", "t_utc", "source", "event_id", "frame_id", "time_from",
            "x", "y", "position_from", "area_px", "area_m2", "events_in_window",
            "t_start_utc", "t_end_utc", "review_method", "reviewed_at"]
    (cat[cols] if len(cat) else pd.DataFrame(columns=cols)).to_csv(
        out_dir / "calving_catalogue.csv", index=False)

    # Period analysed by detection, from frame_scores.csv (every analysed frame)
    fs_p = P["detect"] / "frame_scores.csv"
    t_fs = utc(pd.read_csv(fs_p, usecols=["t_utc"])["t_utc"]) if fs_p.exists() else utc(ev["t_peak_utc"])
    period = (t_fs.min(), t_fs.max())
    cov_p = P["preprocess"] / "coverage_hourly.csv"
    hr = hourly(cat, ev_used, pd.read_csv(cov_p), period) if cov_p.exists() else None

    # Summary
    lab = ev_used["calving_style"].fillna("")
    n_det = len(ev_used)
    lines = [f"{site}: calving summary", "=" * (len(site) + 18),
             f"Detection period (UTC)   : {period[0]} -> {period[1]}",
             f"Detected events          : {n_det}"
             + (f" (at least {args.min_area_m2:g} m2)" if args.min_area_m2 is not None else ""),
             f"  reviewed               : {int((lab != '').sum())}  (unsure {int((lab == 'unsure').sum())}, "
             f"not yet reviewed {int((lab == '').sum())})",
             f"  false positive         : {int((lab == 'false_positive').sum())}",
             f"Calving events           : {len(cat)}"
             + (f"  ({int((cat['source'] == 'detected').sum())} detected, "
                f"{int((cat['source'] != 'detected').sum())} extra added in review)" if len(cat) else ""),
             ]
    if n_orphans:
        lines.append(f"  extras whose detected event is not in this run: {n_orphans} (included)")
    if len(cat):
        lines += ["", "By style                    events   of which extra   median area (m2)"]
        for s in STYLES:
            c = cat[cat["calving_style"] == s]
            if len(c):
                med = c["area_m2"].median()
                lines.append(f"  {STYLE_LABEL[s]:<24}{len(c):>8}{int((c['source'] != 'detected').sum()):>17}"
                             f"{'' if np.isnan(med) else f'{med:>19.0f}'}")
        multi = cat.groupby("window_key")["calving_id"].size()
        lines.append(f"  Detected windows with more than one calving event: {int((multi > 1).sum())}")
    if hr is not None:
        good = hr["fully_reviewed"] & (hr["observed_h"] >= 0.05)
        n_h = hr.loc[good, "observed_h"].sum()
        lines += ["", f"Hours in the detection period : {len(hr)} "
                      f"({hr['observed_h'].sum():.1f} h observed)",
                  f"Fully reviewed hours          : {int(good.sum())} ({n_h:.1f} h observed)"]
        if n_h:
            lines.append(f"Calving rate                  : {hr.loc[good, 'n_calving'].sum() / n_h:.2f} "
                         "events per observed hour (fully reviewed hours only)")
            for s in STYLES:
                n = hr.loc[good, f"n_{s}"].sum()
                if n:
                    lines.append(f"  {STYLE_LABEL[s]:<24}: {n / n_h:.2f} per hour")
        cols_h = ["hour_start_utc", "observed_h", "coverage_pct", "n_detected", "n_not_reviewed",
                  "fully_reviewed"] + [f"n_{s}" for s in STYLES] + ["n_calving", "calving_per_observed_h"]
        hr[cols_h].to_csv(out_dir / "calving_hourly.csv", index=False)
    else:
        lines.append(f"\n(No {cov_p.name}: run preprocess/buildManifest.py for hourly rates.)")
    report = "\n".join(lines)
    (out_dir / "calving_summary.txt").write_text(report + "\n", encoding="utf-8")
    print(report)

    # Figures
    plt.rcParams.update({"font.size": 9, "text.color": C_TEXT, "axes.labelcolor": C_TEXT})
    made = []
    if len(cat):
        if hr is not None:
            fig_rate(hr, site, out_dir / "calving_rate.png")
            made.append("calving_rate.png")
        if fig_sizes(cat, site, out_dir / "calving_sizes.png"):
            made.append("calving_sizes.png")
        mask_p = P["preprocess"] / "glacierMask.json"
        full_w = json.loads(mask_p.read_text())["image_width"] if mask_p.exists() else int(cat["x"].max()) + 1
        fig_positions(cat, full_w, site, out_dir / "calving_positions.png")
        made.append("calving_positions.png")
        if not args.no_map:
            bg = median_background(P, args.map_frames, out_dir, args.rebuild_background,
                                   deployment.workers(cfg, args.workers, cap=8))
            if bg is not None:
                mask = json.loads(mask_p.read_text()) if mask_p.exists() else None
                fig_map(cat, bg, mask, site, out_dir / "calving_map.png", args.full_frame,
                        json.loads((out_dir / "median_background.json").read_text())["n_read"])
                made += ["calving_map.png", BG_NAME]
    print(f"\nWrote to {out_dir}: calving_catalogue.csv, "
          + ("calving_hourly.csv, " if hr is not None else "") + "calving_summary.txt"
          + (", " + ", ".join(made) if made else ""))


if __name__ == "__main__":
    main()

# Column notes (calving_catalogue.csv)
#   calving_id        1..N in time order
#   calving_style     waterline, ice_fall, sheet_collapse, stack_topple, subaqueous
#   t_utc             time of the event: the frame set in review (f, or the extra's frame),
#                     else the detected peak (see time_from)
#   source            detected (a labelled detected event) or extra (added in review)
#   event_id          the detected event (window) it belongs to, in the current events.csv
#   x, y              position (full-res px): clicked in review, else the detected centre
#   area_px, area_m2  changed area of the detected event (extras: none). In windows with
#                     several calving events (events_in_window > 1) it covers all of them
#   t_start/end_utc   the detected window
