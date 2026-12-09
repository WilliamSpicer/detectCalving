#!/usr/bin/env python3
"""
Calving and the tide: is calving more frequent at some stages of the tide?

Uses the same calving events and the same counting rules as summariseCalving.py: every
documented calving event (detected events labelled as calving, and extras added during
review), counted only in fully reviewed hours and divided by the time actually observed.

Tide (water level relative to mean sea level, every 10 min), set in the deployment
config's tide section or with --tide-source:
  how         observed water level at Ny-Alesund (Kartverket tide API) x how_factor,
              how_lag_min later. How et al. (2019) for Tempelfjorden: x 1.13, 17 min.
  prediction  Kartverket tide prediction at tide.lat, tide.lon (in front of the glacier)
  csv         your own file with columns t_utc and tide_m (tide.csv or --tide-csv)
Downloaded tide is saved (tide_<source>.csv) and reused while it covers the period.

Outputs (in work_dir/analysis, or ./output)
  calving_tide_timeseries.png  tide (top) and calving events per observed hour by style
                               (bottom), on the same time axis
  calving_vs_tide.png          calving rate of each style at high tide and at low tide
                               (high tide: nearer in time to high water than to low water)
  calving_vs_tide.csv          observed hours, calving events and rate, by style, at high
                               and low tide
  calving_tide_events.csv      the calving catalogue with the tide at each event
  tide_<source>.csv            the tide series used

Usage
  python calvingTide.py
  python calvingTide.py --tide-source prediction
  python calvingTide.py --tide-csv my_tide.csv
  python calvingTide.py --min-area-m2 20     # only detected events at least this big
"""

import argparse
import re
import sys
import urllib.request
from datetime import timedelta
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import deployment  # noqa: E402
from summariseCalving import (STYLES, STYLE_LABEL, COLOR, C_TEXT, C_TEXT_2, C_GRID,  # noqa: E402
                              C_NOT_REVIEWED, build_catalogue, hourly, legend_handles,
                              style_axes, utc)

API = "https://vannstand.kartverket.no/tideapi.php"
NYA = (78.9288, 11.9381)          # Ny-Alesund tide gauge
C_TIDE = "#4d4d4d"
C_HIGH, C_LOW = "#1b5fa8", "#9cc4ef"   # high / low tide: dark / light blue
MAX_FRAME_GAP_S = 30              # a frame stands for the time to the next frame, at most this


# ---------------------------------------------------------------- tide
def fetch(lat, lon, datatype, t0, t1):
    """Kartverket water level (m, relative to MSL), 10 min, as a UTC-indexed Series."""
    out = []
    t = t0
    while t < t1:                     # in weekly pieces, to keep each request small
        t_end = min(t + timedelta(days=7), t1)
        q = (f"{API}?tide_request=locationdata&lat={lat}&lon={lon}&fromtime={t:%Y-%m-%dT%H:%M}"
             f"&totime={t_end:%Y-%m-%dT%H:%M}&datatype={datatype}&refcode=msl&lang=en"
             "&interval=10&dst=0")
        with urllib.request.urlopen(q, timeout=60) as r:
            xml = r.read().decode()
        out += re.findall(r'value="([-\d.]+)" time="([^"]+)"', xml)
        t = t_end
    if not out:
        sys.exit(f"ERROR: no tide data ({datatype}) from Kartverket for {lat}, {lon} "
                 f"between {t0} and {t1}.")
    s = pd.Series([float(v) / 100 for v, _ in out],
                  index=pd.to_datetime([ts for _, ts in out], utc=True).tz_convert(None))
    return s[~s.index.duplicated()].sort_index()


def load_tide(cfg, source, csv_path, t0, t1, out_dir):
    tc = cfg["tide"]
    if source == "csv":
        p = Path(csv_path or tc["csv"] or "")
        if not str(p) or str(p) == ".":
            sys.exit("ERROR: tide source csv needs --tide-csv or tide.csv in the config.")
        if not p.is_absolute() and cfg.get("config_path") and not csv_path:
            p = Path(cfg["config_path"]).parent / p
        d = pd.read_csv(p)
        if not {"t_utc", "tide_m"} <= set(d.columns):
            sys.exit(f"ERROR: {p} needs columns t_utc and tide_m.")
        s = pd.Series(d["tide_m"].to_numpy(float), index=utc(d["t_utc"])).dropna().sort_index()
        desc = f"from {p.name}"
    else:
        cache = out_dir / f"tide_{source}.csv"
        pad = pd.Timedelta(hours=3)
        s = None
        if cache.exists():
            d = pd.read_csv(cache)
            s = pd.Series(d["tide_m"].to_numpy(float), index=utc(d["t_utc"]))
            if s.index.min() > t0 - pd.Timedelta(minutes=20) or s.index.max() < t1 + pd.Timedelta(minutes=20):
                s = None
            else:
                print(f"Tide: {cache.name} (reused)")
        if s is None:
            a, b = (t0 - pad).to_pydatetime(), (t1 + pad).to_pydatetime()
            if source == "how":
                print("Tide: downloading Ny-Alesund observed water level (Kartverket) ...")
                nya = fetch(*NYA, "obs", a, b + timedelta(minutes=tc["how_lag_min"] + 10))
                # Tempelfjorden is how_lag_min ahead: its level at t is Ny-Alesund's at t + lag
                s = tc["how_factor"] * nya
                s.index = s.index - pd.Timedelta(minutes=tc["how_lag_min"])
            else:
                if tc["lat"] is None or tc["lon"] is None:
                    sys.exit("ERROR: tide source prediction needs tide.lat and tide.lon in the "
                             "deployment config (a point in the fjord in front of the glacier).")
                print(f"Tide: downloading Kartverket prediction at {tc['lat']}, {tc['lon']} ...")
                s = fetch(tc["lat"], tc["lon"], "pre", a, b)
            pd.DataFrame({"t_utc": s.index.strftime("%Y-%m-%dT%H:%M:%SZ"), "tide_m": s.round(3)}) \
                .to_csv(cache, index=False)
        desc = (f"Ny-Ålesund observed x {tc['how_factor']:g}, {tc['how_lag_min']:g} min later "
                "(How et al. 2019)" if source == "how" else
                f"Kartverket prediction at {tc['lat']}, {tc['lon']}")
    if s.index.min() > t0 or s.index.max() < t1:
        print(f"WARNING: the tide ({s.index.min()} -> {s.index.max()}) does not cover the whole "
              f"period ({t0} -> {t1}); times outside it are left out.")
    return s, desc


def tide_at(s, t):
    """Tide (m) at times t, interpolated; NaN outside the series or across gaps > 30 min."""
    x = s.index.astype("datetime64[ns]").astype("int64") / 1e9
    tt = pd.DatetimeIndex(t).astype("datetime64[ns]").astype("int64") / 1e9
    v = np.interp(tt, x, s.to_numpy(), left=np.nan, right=np.nan)
    i = np.clip(np.searchsorted(x, tt), 1, len(x) - 1)
    v[(x[i] - x[i - 1]) > 1800] = np.nan
    return v


def turning_points(s):
    """High and low waters: the highest (lowest) point of each stretch above (below) the
    mean level. Returns a Series of 'high' / 'low' indexed by time."""
    s = s.dropna()
    sm = s.rolling(5, center=True, min_periods=1).mean()      # 10-min data: ~50 min smoothing
    above = sm > sm.mean()
    run = (above != above.shift()).cumsum()
    tp = {}
    for _, g in sm.groupby(run):
        hi = bool(above[g.index[0]])
        tp[g.idxmax() if hi else g.idxmin()] = "high" if hi else "low"
    return pd.Series(tp).sort_index()


def high_waters(s):
    """Times of high water, without one at either end of the series (its true peak may lie
    outside it)."""
    tp = turning_points(s)
    hw = tp.index[tp == "high"]
    return hw[(hw > s.index[0] + pd.Timedelta(hours=1)) & (hw < s.index[-1] - pd.Timedelta(hours=1))]


def tide_stage(t, tp):
    """'high' or 'low' tide: the kind of the turning point (high or low water) nearest in time."""
    if len(tp) == 0:
        return np.full(len(t), None)
    tt = pd.DatetimeIndex(t).astype("datetime64[ns]").astype("int64")
    h = tp.index.astype("datetime64[ns]").astype("int64").to_numpy()
    i = np.clip(np.searchsorted(h, tt), 1, len(h) - 1)
    nearest = np.where(np.abs(tt - h[i - 1]) <= np.abs(tt - h[i]), i - 1, i)
    return tp.to_numpy()[nearest]


def hours_from_high_water(t, hw):
    """Hours from the nearest high water (negative = before it, while the tide rises)."""
    if len(hw) == 0:
        return np.full(len(t), np.nan)
    tt = pd.DatetimeIndex(t).astype("datetime64[ns]").astype("int64")
    h = hw.astype("datetime64[ns]").astype("int64").to_numpy()
    i = np.clip(np.searchsorted(h, tt), 1, len(h) - 1)
    d0, d1 = tt - h[i - 1], tt - h[i]
    d = np.where(np.abs(d0) <= np.abs(d1), d0, d1) / 3.6e12
    d[np.abs(d) > 7] = np.nan                                  # beyond the first/last high water
    return d


# ---------------------------------------------------------------- observed time
def observed_frames(P, hr):
    """Analysed frames in fully reviewed hours, each standing for the time to the next frame."""
    fs = pd.read_csv(P["detect"] / "frame_scores.csv", usecols=["t_utc"])
    t = utc(fs["t_utc"]).sort_values().reset_index(drop=True)
    dt = t.diff().shift(-1).dt.total_seconds()
    dt = dt.fillna(dt.median()).clip(upper=MAX_FRAME_GAP_S)
    good_hours = set(hr.loc[hr["fully_reviewed"] & (hr["observed_h"] >= 0.05), "hour"])
    keep = t.dt.floor("h").isin(good_hours)
    return pd.DataFrame({"t": t[keep], "dt_h": dt[keep] / 3600}).reset_index(drop=True)


def high_low(frames, events):
    """Observed hours, calving events and rate by style, at high and at low tide."""
    rows = []
    for stage in ("high", "low"):
        h = frames.loc[frames["tide_stage"] == stage, "dt_h"].sum()
        e_in = events["tide_stage"] == stage
        for s in STYLES + ["all"]:
            n = int((e_in & ((events["calving_style"] == s) if s != "all" else True)).sum())
            rows.append({"tide": stage, "calving_style": s, "observed_h": round(h, 2),
                         "n_calving": n, "calving_per_h": round(n / h, 3) if h else np.nan})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figures
def fig_timeseries(hr, tide, tide_desc, hw, site, out):
    present = [s for s in STYLES if hr[f"n_{s}"].sum()]
    fig, (ax_t, ax_c) = plt.subplots(2, 1, figsize=(11, 6.2), sharex=True,
                                     gridspec_kw={"height_ratios": [1, 1.7], "hspace": 0.12})
    lo, hi = hr["hour"].min(), hr["hour"].max() + pd.Timedelta(hours=1)
    tw = tide[(tide.index >= lo) & (tide.index <= hi)]
    ax_t.plot(tw.index, tw.to_numpy(), color=C_TIDE, lw=2, zorder=3)
    ax_t.axhline(0, color=C_TEXT_2, lw=0.8, ls=(0, (3, 3)), zorder=2)
    hw_in = hw[(hw >= lo) & (hw <= hi)]
    ax_t.plot(hw_in, tide_at(tide, hw_in), ls="", marker="v", ms=5, color=C_TIDE, zorder=4)
    ax_t.set_ylabel("Tide (m, MSL)")
    style_axes(ax_t)

    width = pd.Timedelta(minutes=52)
    x = hr["hour"] + pd.Timedelta(minutes=30)
    good = hr["fully_reviewed"] & (hr["observed_h"] >= 0.05)
    bottom = np.zeros(len(hr))
    for s in present:
        v = np.where(good, hr[f"n_{s}"] / hr["observed_h"].where(good, 1), 0)
        ax_c.bar(x, v, width=width, bottom=bottom, color=COLOR[s], edgecolor="white",
                 linewidth=0.8, zorder=3)
        bottom += v
    ymax = max(1.0, bottom.max() * 1.1)
    if (~good).any():
        ax_c.bar(x[~good], ymax, width=width, color=C_NOT_REVIEWED, edgecolor="none", zorder=1)
        for t in x[~good]:                # shade the same hours in the tide panel
            ax_t.axvspan(t - width / 2, t + width / 2, color=C_NOT_REVIEWED, alpha=0.5, lw=0,
                         zorder=1)
    ax_c.set_ylim(0, ymax)
    ax_c.set_ylabel("Calving events per observed hour")
    style_axes(ax_c)
    ax_c.set_xlim(lo, hi)
    loc = mdates.AutoDateLocator(minticks=6, maxticks=14)
    ax_c.xaxis.set_major_locator(loc)
    ax_c.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc, show_offset=False))
    ax_c.set_xlabel("Time (UTC)")
    handles = legend_handles(present)
    if (~good).any():
        handles.append(Patch(facecolor=C_NOT_REVIEWED, label="Not fully reviewed or not observed "
                                                             "(not counted)"))
    ax_c.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=3,
                frameon=False, fontsize=8.5)
    rng = tw.max() - tw.min() if len(tw) else np.nan
    fig.suptitle(f"{site}", x=0.07, ha="left", fontsize=12,
                 fontweight="bold")
    # fig.text(0.07, 0.915, f"Tide: {tide_desc}; range {rng:.2f} m over the period; "
    #          "▼ high water. Calving: fully reviewed hours only.",
    #          ha="left", fontsize=9, color=C_TEXT_2)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.88, bottom=0.2)
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)


def fig_relationship(tab, site, out, tide_desc, n_events):
    present = [s for s in STYLES if tab.loc[tab["calving_style"] == s, "n_calving"].sum()]
    groups = present + ["all"]
    names = [STYLE_LABEL[s] for s in present] + ["All calving"]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    x = np.arange(len(groups))
    w = 0.38
    hours = {}
    for k, (side, color) in enumerate((("low", C_LOW), ("high", C_HIGH))):
        t = tab[tab["tide"] == side].set_index("calving_style").loc[groups]
        hours[side] = t["observed_h"].iloc[0]
        xs = x + (k - 0.5) * (w + 0.02)
        ax.bar(xs, t["calving_per_h"], width=w, color=color, zorder=3,
               label=f"{side.capitalize()} tide ({hours[side]:.1f} h observed)")
        for xi, (v, n) in zip(xs, zip(t["calving_per_h"], t["n_calving"])):
            ax.text(xi, v, f"{n}", ha="center", va="bottom", fontsize=7.5, color=C_TEXT_2)
    ax.axvline(len(groups) - 1.5, color=C_GRID, lw=1, zorder=1)
    ax.set_xticks(x, names)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("Calving events per observed hour")
    style_axes(ax)
    ax.set_ylim(0, tab["calving_per_h"].max() * 1.15)
    ax.legend(loc="upper left", frameon=False, fontsize=8.5)
    fig.suptitle(f"{site}: calving rate at high and low tide", x=0.08, y=0.975, ha="left",
                 fontsize=12, fontweight="bold")
    fig.text(0.08, 0.905, f"{n_events} calving events in fully reviewed observed hours. High tide: "
             "nearer in time to high water than to low water. Number above each bar: events."
             f"\nTide: {tide_desc}.", ha="left", va="top", fontsize=8.5, color=C_TEXT_2)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.8, bottom=0.08)
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    deployment.add_config_arg(ap)
    ap.add_argument("--tide-source", choices=["how", "prediction", "csv"], default=None,
                    help="default: tide.source in the config, else how")
    ap.add_argument("--tide-csv", type=Path, default=None,
                    help="your own tide file (columns t_utc, tide_m); implies --tide-source csv")
    ap.add_argument("--min-area-m2", type=float, default=None,
                    help="only detected events at least this big (and their extra events)")
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args()

    cfg = deployment.load(args.config)
    P = deployment.paths(cfg)
    out_dir = args.out_dir or P["analysis"]
    out_dir.mkdir(parents=True, exist_ok=True)
    source = "csv" if args.tide_csv else (args.tide_source or cfg["tide"]["source"] or "how")
    site = cfg["site"] or "Camera"

    for need in (P["review"] / "events_reviewed.csv", P["detect"] / "frame_scores.csv",
                 P["preprocess"] / "coverage_hourly.csv"):
        if not need.exists():
            sys.exit(f"ERROR: {need} not found (run detection, buildManifest.py and the review first).")
    ev = pd.read_csv(P["review"] / "events_reviewed.csv",
                     dtype={"calving_style": str, "labelled_as": str, "refined_frame_id": str,
                            "refined_t_utc": str, "review_method": str, "reviewed_at": str})
    ex_p = P["review"] / "events_reviewed_extra.csv"
    extras = pd.read_csv(ex_p, dtype={"parent_labelled_as": str, "calving_style": str,
                                      "frame_id": str, "t_utc": str}) if ex_p.exists() else pd.DataFrame()
    cat, ev_used, _ = build_catalogue(ev, extras, args.min_area_m2)
    if cat.empty:
        sys.exit("No calving events labelled yet.")
    t_fs = utc(pd.read_csv(P["detect"] / "frame_scores.csv", usecols=["t_utc"])["t_utc"])
    period = (t_fs.min(), t_fs.max())
    hr = hourly(cat, ev_used, pd.read_csv(P["preprocess"] / "coverage_hourly.csv"), period)

    tide, tide_desc = load_tide(cfg, source, args.tide_csv, period[0], period[1], out_dir)
    hw = high_waters(tide)
    tp = turning_points(tide)

    # Events and observed time in fully reviewed hours, with the tide at each
    good_hours = set(hr.loc[hr["fully_reviewed"] & (hr["observed_h"] >= 0.05), "hour"])
    cat["tide_m"] = tide_at(tide, cat["t"]).round(3)
    cat["h_from_high_water"] = hours_from_high_water(cat["t"], hw).round(2)
    cat["tide_stage"] = tide_stage(cat["t"], tp)
    cat["in_fully_reviewed_hour"] = cat["t"].dt.floor("h").isin(good_hours)
    cat.drop(columns=["t"]).to_csv(out_dir / "calving_tide_events.csv", index=False)
    events = cat[cat["in_fully_reviewed_hour"]]
    frames = observed_frames(P, hr)
    frames["tide_m"] = tide_at(tide, frames["t"])
    frames["h_from_high_water"] = hours_from_high_water(frames["t"], hw)
    frames["tide_stage"] = tide_stage(frames["t"], tp)
    n_hours = frames["dt_h"].sum()
    overall = len(events) / n_hours if n_hours else np.nan

    tmin, tmax = np.nanmin(frames["tide_m"]), np.nanmax(frames["tide_m"])
    tab = high_low(frames, events)
    tab.to_csv(out_dir / "calving_vs_tide.csv", index=False)

    plt.rcParams.update({"font.size": 9, "text.color": C_TEXT, "axes.labelcolor": C_TEXT})
    fig_timeseries(hr, tide, tide_desc, hw, site, out_dir / "calving_tide_timeseries.png")
    fig_relationship(tab, site, out_dir / "calving_vs_tide.png", tide_desc, len(events))

    print(f"\n{site}: calving and the tide ({tide_desc})")
    print(f"  {len(events)} calving events in {n_hours:.1f} fully reviewed observed hours "
          f"= {overall:.2f} per hour; tide {tmin:.2f} to {tmax:.2f} m while observed")
    w = tab.pivot(index="calving_style", columns="tide")
    print(f"  {'':<16}{'low tide':>22}{'high tide':>22}")
    for s in [s for s in STYLES if w.loc[s, ("n_calving", "low")] + w.loc[s, ("n_calving", "high")]] + ["all"]:
        cells = [f"{w.loc[s, ('n_calving', k)]:4d} = {w.loc[s, ('calving_per_h', k)]:.2f} per h"
                 for k in ("low", "high")]
        print(f"  {STYLE_LABEL.get(s, 'All calving'):<16}{cells[0]:>22}{cells[1]:>22}")
    print(f"\nWrote to {out_dir}: calving_tide_timeseries.png, calving_vs_tide.png, "
          f"calving_vs_tide.csv, calving_tide_events.csv"
          + (f", tide_{source}.csv" if source != "csv" else ""))


if __name__ == "__main__":
    main()
