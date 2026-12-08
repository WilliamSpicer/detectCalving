#!/usr/bin/env python3
"""
Plot the time period covered by the timelapse record and its data gaps.

Reads the outputs of buildManifest.py (manifest.csv, manifest_gaps.csv,
manifest_segments.csv) and writes, in the same folder:

  coverage.png / coverage.pdf  two-panel figure:
      (a) hourly coverage: usable frames as a % of the frames expected at the
          nominal interval;
      (b) timeline of recorded segments and gaps, gaps coloured by cause.
  coverage_hourly.csv          the hourly numbers behind panel (a). Use it to
                               normalise calving counts by hours actually
                               observed.

buildManifest.py calls this automatically; it can also be run on its own:
  python plotCoverage.py [--config FILE] [--out-dir DIR]
"""

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch


# The continuous timelapse starts at the first segment with at least this many
# frames. Earlier segments are setup test shots and are drawn but not counted.
MIN_FRAMES_RECORD_START = 100

# Colours: palette slots 1-3 (blue, orange, aqua), colour-blind safe as a set.
# Every row is also labelled, so colour never carries meaning alone.
C_RECORDED = "#257de0"
C_NOT_WRITTEN = "#f47230"
C_PAUSED = "#00b894"
C_TEXT = "#191919"
C_TEXT_2 = "#666666"
C_GRID = "#e6e6e6"

CAUSE_LABELS = {
    "files missing from drive": ("Images not written (camera fault)", C_NOT_WRITTEN),
    "camera paused": ("Camera paused", C_PAUSED),
}


def _utc(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s.astype(str).str.rstrip("Z"), errors="coerce")


def load(out_dir: Path):
    m = pd.read_csv(out_dir / "manifest.csv",
                    usecols=["frame_id", "t_utc", "dt_s", "gap_before", "usable"])
    m["t"] = _utc(m["t_utc"])
    m = m[m["t"].notna()].reset_index(drop=True)
    gaps = pd.read_csv(out_dir / "manifest_gaps.csv")
    gaps["start"], gaps["end"] = _utc(gaps["gap_start_utc"]), _utc(gaps["gap_end_utc"])
    seg = pd.read_csv(out_dir / "manifest_segments.csv")
    seg["start"], seg["end"] = _utc(seg["start_utc"]), _utc(seg["end_utc"])
    return m, gaps, seg


def hourly_coverage(m, record_start, record_end, interval_s):
    t_all = m["t"]
    t_ok = m.loc[m["usable"], "t"]
    hours = pd.date_range(record_start.floor("h"), record_end.floor("h"), freq="h")
    rec = t_all[t_all >= record_start].dt.floor("h").value_counts().reindex(hours, fill_value=0)
    ok = t_ok[t_ok >= record_start].dt.floor("h").value_counts().reindex(hours, fill_value=0)
    h = pd.Series(hours)
    lo = h.clip(lower=record_start)
    hi = (h + pd.Timedelta(hours=1)).clip(upper=record_end)
    observed_window_s = (hi - lo).dt.total_seconds().values
    expected = observed_window_s / interval_s
    df = pd.DataFrame({
        "hour_start_utc": hours.strftime("%Y-%m-%dT%H:%MZ"),
        "window_s": observed_window_s,
        "frames_expected": np.round(expected, 1),
        "frames_recorded": rec.values,
        "frames_usable": ok.values,
    })
    df["coverage_pct"] = np.clip(100 * df["frames_usable"] / df["frames_expected"].where(
        df["frames_expected"] > 0), 0, 100).round(1)
    # Hours effectively observed = usable frames x nominal interval
    df["observed_h"] = (df["frames_usable"] * interval_s / 3600).clip(upper=df["window_s"] / 3600).round(3)
    return df, hours


def plot(out_dir: Path, title_site: str = "Timelapse camera"):
    out_dir = Path(out_dir)
    m, gaps, seg = load(out_dir)
    interval_s = float(m.loc[~m["gap_before"] & m["dt_s"].notna(), "dt_s"].median())

    long_segs = seg[seg["n_frames"] >= MIN_FRAMES_RECORD_START]
    record_start = long_segs["start"].min() if len(long_segs) else m["t"].min()
    record_end = m["t"].max()
    span_h = (record_end - record_start).total_seconds() / 3600

    hourly, hours = hourly_coverage(m, record_start, record_end, interval_s)
    hourly.to_csv(out_dir / "coverage_hourly.csv", index=False)

    # Drop the setup test shots (and the gaps between them) before the timelapse
    seg = seg[seg["end"] >= record_start]
    gaps = gaps[gaps["start"] >= record_start]
    rec_gaps = gaps
    n_usable = int(m.loc[m["t"] >= record_start, "usable"].sum())
    observed_h = hourly["observed_h"].sum()
    longest = rec_gaps.loc[rec_gaps["gap_s"].idxmax()] if len(rec_gaps) else None

    # ---------------------------------------------------------------- figure
    plt.rcParams.update({
        "font.size": 9, "axes.edgecolor": C_TEXT_2, "axes.labelcolor": C_TEXT,
        "xtick.color": C_TEXT_2, "ytick.color": C_TEXT_2, "text.color": C_TEXT,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(11, 5.2), sharex=True, facecolor="white",
        gridspec_kw={"height_ratios": [2.2, 1], "hspace": 0.3})

    # (a) hourly coverage bars: centred on each hour, small gap between bars
    centres = hours + pd.Timedelta(minutes=30)
    ax1.bar(centres, hourly["coverage_pct"], width=pd.Timedelta(minutes=52),
            color=C_RECORDED, edgecolor="none", zorder=2)
    ax1.set_ylim(0, 105)
    ax1.set_yticks([0, 25, 50, 75, 100])
    ax1.set_ylabel("Hourly coverage (%)\nusable frames / expected")
    ax1.grid(axis="y", color=C_GRID, linewidth=0.8, zorder=0)
    ax1.tick_params(axis="x", length=0)
    ax1.set_title("(a) Usable frames per hour, as % of frames expected at the "
                  f"{interval_s:.1f} s interval", loc="left", fontsize=9, color=C_TEXT_2)

    # (b) timeline: recorded segments row and gaps row
    min_w = pd.Timedelta(seconds=interval_s)
    rec_bars = [(mdates.date2num(r.start), max((r.end - r.start), min_w) / pd.Timedelta(days=1))
                for r in seg.itertuples()]
    ax2.broken_barh(rec_bars, (1.15, 0.7), facecolors=C_RECORDED, edgecolor="none")
    handles = [Patch(facecolor=C_RECORDED, label="Recorded")]
    for cause, (label, colour) in CAUSE_LABELS.items():
        g = gaps[gaps["cause"] == cause]
        if g.empty:
            continue
        bars = [(mdates.date2num(r.start), (r.end - r.start) / pd.Timedelta(days=1))
                for r in g.itertuples()]
        # Draw each gap at least ~1 px wide so short gaps stay visible
        ax2.broken_barh(bars, (0.15, 0.7), facecolors=colour, edgecolor=colour, linewidth=0.4)
        total_s = g["gap_s"].sum()
        total = f"{total_s / 3600:.1f} h" if total_s >= 3600 else f"{total_s / 60:.0f} min"
        handles.append(Patch(facecolor=colour, label=f"{label}: {len(g)} gaps, {total}"))
    ax2.set_ylim(0, 2)
    ax2.set_yticks([0.5, 1.5])
    ax2.set_yticklabels(["Gaps", "Recorded"])
    ax2.tick_params(axis="y", length=0)
    ax2.spines["left"].set_visible(False)
    ax2.set_title("(b) Continuous recording and gaps (> "
                  f"{max(10, 3 * interval_s):.0f} s)", loc="left", fontsize=9, color=C_TEXT_2)
    ax2.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.42),
               ncol=3, frameon=False, fontsize=8.5, handlelength=1.2)

    loc = mdates.AutoDateLocator(minticks=6, maxticks=14)
    ax2.xaxis.set_major_locator(loc)
    ax2.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc, show_offset=False))
    ax2.set_xlabel("Time (UTC)")
    pad = pd.Timedelta(minutes=30)
    ax2.set_xlim(record_start.floor("h") - pad, record_end.ceil("h") + pad)
    ax1.tick_params(axis="x", labelbottom=False)

    # Headline numbers
    summary = (f"{record_start:%d %b %H:%M} → {record_end:%d %b %H:%M} UTC ({span_h:.1f} h)  ·  "
               f"{n_usable:,} usable frames  ·  ~{observed_h:.1f} h observed "
               f"({100 * observed_h / span_h:.0f}%)")
    if longest is not None:
        summary += f"  ·  longest gap {longest['gap_s'] / 3600:.1f} h"
    fig.suptitle(f"{title_site}: image coverage", x=0.065, y=0.995, ha="left",
                 fontsize=12, fontweight="bold")
    fig.text(0.065, 0.935, summary, ha="left", fontsize=9, color=C_TEXT_2)
    fig.subplots_adjust(left=0.065, right=0.985, top=0.86, bottom=0.2)

    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"coverage.{ext}", dpi=200, facecolor="white")
    plt.close(fig)
    print(f"Coverage figure: {out_dir / 'coverage.png'} (+ .pdf); "
          f"hourly table: {out_dir / 'coverage_hourly.csv'}")
    return out_dir / "coverage.png"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import deployment
    deployment.add_config_arg(ap)
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="folder with manifest.csv (default: from the deployment config)")
    args = ap.parse_args()
    cfg = deployment.load(args.config)
    plot(args.out_dir or deployment.paths(cfg)["preprocess"],
         title_site=f"{cfg['site'] or 'Timelapse'} camera")
