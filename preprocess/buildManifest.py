#!/usr/bin/env python3
"""
Build a single image manifest from the raw timelapse JPEGs.

Replaces filelist.txt / timestamps.txt / batch.lst as the source of truth for
every later step (detection, review, movies). One row per raw image, keyed by
`frame_id` (e.g. "101CANON/IMG_3815") so missing or corrupt files can never
shift the frame -> file mapping.

What it does
  1. Lists every JPG in <raw_dir>/1*CANON (ignores macOS "._" files).
  2. Reads capture time (+ sub-seconds) and exposure settings with ONE exiftool
     call per folder (cached in output/exif_raw.csv; use --refresh-exif to redo).
  3. Converts camera time -> UTC, using the clock settings of the deployment
     config (deployment.yaml: clock.utc_offset_h, drift; see readME.md).
  4. Checks each file is a complete JPEG (quick check: size + start/end markers;
     --full-decode also decodes every image with OpenCV). Failed checks are
     retried once to rule out a drive read hiccup.
  5. Flags time gaps, dropped frames, non-increasing times and exposure changes.

Outputs (in the preprocess output folder: work_dir/preprocess, or ./output)
  manifest.csv          one row per raw image (see column notes at the bottom)
  manifest_gaps.csv     one row per time gap
  manifest_segments.csv continuous capture segments between gaps
  manifest_report.txt   human-readable summary
  manifest_meta.json    settings used (raw image folder, UTC offset, interval, camera),
                        read by later steps
  coverage.png/.pdf     coverage and gap figure, plus coverage_hourly.csv
                        (made by plotCoverage.py; skip with --no-plot)

Run (inside the project virtual environment, see readME.md):
  python buildManifest.py [--config FILE] [--raw-dir DIR] [--utc-offset H]
                          [--full-decode] [--refresh-exif] [--no-plot]
Command-line options override the deployment config.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from io import StringIO
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import deployment  # noqa: E402

# =================================================================================
# Config
# =================================================================================
FOLDER_GLOB = "1*CANON"

# CAMERA CLOCK -> UTC
# UTC = camera time - clock.utc_offset_h - drift correction, with the settings
# (and the evidence for them) in the deployment config. Drift is linear in time,
# positive = camera clock fast, and zero at clock.drift_ref_camera_time (default:
# the first image). Ignore the Canon EXIF zone tags: usually only the clock is set.

# Gap / dropped-frame detection
GAP_MIN_S = 10.0          # an interval longer than this is a gap...
GAP_FACTOR = 3.0          # ...or longer than GAP_FACTOR x median interval (whichever is larger)

# Exposure change: any change in shutter/ISO/aperture of at least this many EV.
# Canon steps are 1/3 EV (0.33), so 0.1 catches every real step.
EXPOSURE_CHANGE_EV = 0.1
# Exposure outliers: frames whose EV is this far below the rolling median of
# their neighbours. On this camera these are blown-out white frames (shutter
# 0.08-1 s instead of ~1/400 s), almost always the first frame after a stall.
# They are marked unusable.
EXPOSURE_OUTLIER_EV = 2.0
EXPOSURE_MEDIAN_WINDOW = 41   # frames, centred

# Canon file counter: IMG_0001..IMG_9999, then a new folder (xxxCANON).
CANON_COUNTER_MAX = 9999

# Quick JPEG integrity check
MIN_FILE_BYTES = 100_000  # full-size 600D/700D JPEGs are ~5-9 MB
EXIF_TAGS = ["DateTimeOriginal", "SubSecTimeOriginal", "ExposureTime",
             "ISO", "FNumber", "ImageWidth", "ImageHeight", "Model", "FocalLength"]


# =================================================================================
# Helpers
# =================================================================================
def list_raw_files(raw_dir: Path) -> pd.DataFrame:
    rows = []
    for folder in sorted(raw_dir.glob(FOLDER_GLOB)):
        if not folder.is_dir():
            continue
        with os.scandir(folder) as it:
            for e in it:
                if (e.is_file() and not e.name.startswith("._")
                        and e.name.lower().endswith((".jpg", ".jpeg"))):
                    rows.append({"path": f"{folder.name}/{e.name}",
                                 "folder": folder.name,
                                 "filename": e.name,
                                 "filesize": e.stat().st_size})
    df = pd.DataFrame(rows)
    df["frame_id"] = df["path"].str.rsplit(".", n=1).str[0]
    return df


def read_exif(raw_dir: Path, folders, cache: Path, refresh: bool) -> pd.DataFrame:
    if cache.exists() and not refresh:
        print(f"Using cached EXIF table {cache} (pass --refresh-exif to re-read)")
        return pd.read_csv(cache, dtype=str)

    parts = []
    for folder in folders:
        t0 = time.time()
        print(f"exiftool: reading {folder} ...", end="", flush=True)
        cmd = ["exiftool", "-csv", "-n", "-fast2", "-q", "-q", "-ext", "jpg"]
        cmd += [f"-{t}" for t in EXIF_TAGS] + [folder]
        proc = subprocess.run(cmd, cwd=raw_dir, capture_output=True, text=True)
        if proc.stdout.strip():
            part = pd.read_csv(StringIO(proc.stdout), dtype=str)
            parts.append(part)
            n = len(part)
        else:
            n = 0
        print(f" {n} files in {time.time() - t0:.0f} s")
        if proc.returncode not in (0, 1) and proc.stderr:
            print(proc.stderr.strip()[:500], file=sys.stderr)

    exif = pd.concat(parts, ignore_index=True)
    exif = exif[~exif["SourceFile"].str.split("/").str[-1].str.startswith("._")]
    exif = exif.reindex(columns=["SourceFile"] + EXIF_TAGS)
    cache.parent.mkdir(parents=True, exist_ok=True)
    exif.to_csv(cache, index=False)
    return exif


def quick_jpeg_check(full_path: str):
    """Return '' if the file looks like a complete JPEG, else a reason."""
    try:
        size = os.path.getsize(full_path)
        if size == 0:
            return "empty file"
        if size < MIN_FILE_BYTES:
            return f"too small ({size} B)"
        with open(full_path, "rb") as f:
            head = f.read(2)
            f.seek(-1024, os.SEEK_END)
            tail = f.read()
        if head != b"\xff\xd8":
            return "no JPEG start marker"
        if b"\xff\xd9" not in tail:
            return "no JPEG end marker (truncated?)"
        return ""
    except OSError as e:
        return f"read error: {e}"


def full_decode_check(full_path: str):
    import cv2
    img = cv2.imread(full_path, cv2.IMREAD_REDUCED_GRAYSCALE_8)
    return "" if img is not None and img.size > 0 else "OpenCV could not decode"


def check_file(args):
    full_path, full = args
    reason = quick_jpeg_check(full_path)
    if not reason and full:
        reason = full_decode_check(full_path)
    if reason:                       # retry once (external drive hiccups)
        time.sleep(0.5)
        reason2 = quick_jpeg_check(full_path)
        if not reason2 and full:
            reason2 = full_decode_check(full_path)
        reason = reason2
    return reason


def parse_camera_time(dto: pd.Series, subsec: pd.Series) -> pd.Series:
    sub = subsec.fillna("").str.strip()
    s = dto.str.strip() + np.where(sub != "", "." + sub, "")
    t = pd.to_datetime(s, format="%Y:%m:%d %H:%M:%S.%f", errors="coerce")
    no_sub = t.isna() & dto.notna()
    t[no_sub] = pd.to_datetime(dto[no_sub], format="%Y:%m:%d %H:%M:%S", errors="coerce")
    return t


def check_camera(df: pd.DataFrame, cam: dict):
    """Compare the camera model and focal length in EXIF with the deployment config.
    Returns (model, focal length) as found in EXIF (None if not available)."""
    model = focal = None
    if "Model" in df and df["Model"].notna().any():
        model = df["Model"].dropna().mode().iloc[0]
        if cam["model"] and str(cam["model"]).strip().lower() != str(model).strip().lower():
            print(f"WARNING: EXIF camera model is '{model}', deployment config says "
                  f"'{cam['model']}'.", file=sys.stderr)
    if "FocalLength" in df:
        fl = pd.to_numeric(df["FocalLength"], errors="coerce").dropna()
        if len(fl):
            focal = float(fl.mode().iloc[0])
            if cam["focal_length_mm"] and abs(focal - float(cam["focal_length_mm"])) > 0.5:
                print(f"WARNING: EXIF focal length is {focal:g} mm, deployment config says "
                      f"{cam['focal_length_mm']} mm.", file=sys.stderr)
    if model is None and focal is None:
        print("(Camera model and focal length not in the cached EXIF table; "
              "run with --refresh-exif to check them against the config.)")
    return model, focal


def fmt_utc(t: pd.Series) -> pd.Series:
    out = t.dt.strftime("%Y-%m-%dT%H:%M:%S.%f").str[:-4] + "Z"   # centiseconds
    return out.where(t.notna(), "")


# =================================================================================
# Main
# =================================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    deployment.add_config_arg(ap)
    ap.add_argument("--raw-dir", type=Path, default=None,
                    help="folder containing the 1*CANON folders (default: raw_dir in the config)")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--refresh-exif", action="store_true", help="re-run exiftool")
    ap.add_argument("--full-decode", action="store_true",
                    help="also decode every image with OpenCV (slower, reads all data)")
    deployment.add_workers_arg(ap)
    ap.add_argument("--no-plot", action="store_true", help="skip the coverage figure")
    ap.add_argument("--utc-offset", type=float, default=None,
                    help="hours the camera clock was ahead of UTC "
                         "(default: clock.utc_offset_h in the config)")
    ap.add_argument("--drift", type=float, default=None,
                    help="camera clock drift in s/day, positive = fast "
                         "(default: clock.drift_s_per_day in the config)")
    args = ap.parse_args()
    cfg = deployment.load(args.config)
    args.workers = deployment.workers(cfg, args.workers)
    clock = cfg["clock"]
    utc_offset_h = args.utc_offset if args.utc_offset is not None else clock["utc_offset_h"]
    if utc_offset_h is None:
        sys.exit("ERROR: the camera clock's UTC offset is not set. Establish it (see "
                 "'Camera clock and UTC' in readME.md), then set clock.utc_offset_h in "
                 "deployment.yaml, or pass --utc-offset.")
    utc_offset_h = float(utc_offset_h)
    drift_s_per_day = float(args.drift if args.drift is not None
                            else clock["drift_s_per_day"] or 0.0)
    raw_dir = (args.raw_dir or cfg["raw_dir"]).resolve()
    out_dir = args.out_dir or deployment.paths(cfg)["preprocess"]
    out_dir.mkdir(parents=True, exist_ok=True)
    if not raw_dir.is_dir():
        sys.exit(f"ERROR: raw image folder {raw_dir} not found.")

    # 1. Files ----------------------------------------------------------------
    files = list_raw_files(raw_dir)
    if files.empty:
        sys.exit(f"ERROR: no JPGs in {raw_dir}/{FOLDER_GLOB}.")
    folders = sorted(files["folder"].unique())
    print(f"Found {len(files)} JPGs in {len(folders)} folders under {raw_dir}")

    # 2. EXIF -----------------------------------------------------------------
    exif = read_exif(raw_dir, folders, out_dir / "exif_raw.csv", args.refresh_exif)
    exif = exif.rename(columns={"SourceFile": "path"})
    df = files.merge(exif, on="path", how="left")
    df["exif_ok"] = df["DateTimeOriginal"].notna()
    exif_model, exif_focal = check_camera(df, cfg["camera"])

    # 3. Integrity --------------------------------------------------------------
    mode = "full decode" if args.full_decode else "quick"
    print(f"Checking JPEG integrity ({mode}, {args.workers} workers) ...")
    t0 = time.time()
    jobs = [(str(raw_dir / p), args.full_decode) for p in df["path"]]
    with Pool(args.workers) as pool:
        reasons = pool.map(check_file, jobs, chunksize=64)
    df["decode_problem"] = reasons
    df["decode_ok"] = df["decode_problem"] == ""
    print(f"  done in {time.time() - t0:.0f} s, {(~df['decode_ok']).sum()} problem files")

    # 4. Times ------------------------------------------------------------------
    df["t_camera"] = parse_camera_time(df["DateTimeOriginal"], df["SubSecTimeOriginal"])
    ref = (pd.Timestamp(clock["drift_ref_camera_time"]) if clock["drift_ref_camera_time"]
           else df["t_camera"].min())
    drift_s = drift_s_per_day * (df["t_camera"] - ref).dt.total_seconds() / 86400.0
    df["t_utc"] = (df["t_camera"] - pd.Timedelta(hours=utc_offset_h)
                   - pd.to_timedelta(drift_s, unit="s"))
    df["time_ok"] = df["t_camera"].notna()

    # Order: camera counter (folder/filename) order, which is capture order on a
    # Canon. Files without a readable time stay next to their neighbours.
    df = df.sort_values(["folder", "filename"], kind="stable").reset_index(drop=True)
    prev_valid = df["t_camera"].ffill().shift()
    df["time_nonmonotonic"] = df["time_ok"] & prev_valid.notna() & (df["t_camera"] <= prev_valid)
    n_nonmono = int(df["time_nonmonotonic"].sum())
    if n_nonmono:
        # Sort by time instead; rows without time keep their predecessor's time.
        df["_t_sort"] = df["t_camera"].ffill().bfill()
        df = df.sort_values("_t_sort", kind="stable").drop(columns="_t_sort").reset_index(drop=True)

    # Intervals are measured between consecutive frames that have a valid time.
    valid = df["time_ok"]
    dt = pd.Series(np.nan, index=df.index)
    dt[valid] = df.loc[valid, "t_camera"].diff().dt.total_seconds()
    df["dt_s"] = dt
    median_dt = float(df.loc[valid, "dt_s"].median())
    gap_threshold = max(GAP_MIN_S, GAP_FACTOR * median_dt)
    df["gap_before"] = df["dt_s"] > gap_threshold
    # Dropped frames inside continuous capture (e.g. 6 s where 3 s is normal)
    est = np.round(df["dt_s"] / median_dt) - 1
    df["est_missing_before"] = np.where(df["gap_before"] | df["dt_s"].isna(), 0,
                                        est.clip(lower=0).fillna(0)).astype(int)
    df["segment_id"] = df["gap_before"].cumsum().astype(int)

    # Files missing according to the camera's file counter. The counter only
    # advances when an image is taken, so skipped numbers are images the camera
    # took (or tried to write) that are not in the raw folder.
    num = pd.to_numeric(df["filename"].str.extract(r"(\d+)", expand=False), errors="coerce")
    prev_num, same_folder = num.shift(), df["folder"] == df["folder"].shift()
    skipped = np.where(same_folder, num - prev_num - 1,
                       (CANON_COUNTER_MAX - prev_num) + (num - 1))
    df["files_missing_before"] = pd.Series(skipped).fillna(0).clip(lower=0).astype(int).values

    # 5. Exposure ---------------------------------------------------------------
    for c in ["ExposureTime", "ISO", "FNumber", "ImageWidth", "ImageHeight"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["ev100"] = (np.log2(df["FNumber"] ** 2 / df["ExposureTime"])
                   - np.log2(df["ISO"] / 100.0))
    has_ev = df["ev100"].notna()
    d_ev = pd.Series(np.nan, index=df.index)
    d_ev[has_ev] = df.loc[has_ev, "ev100"].diff()
    df["d_ev"] = d_ev.round(3)
    df["exposure_change"] = df["d_ev"].abs() >= EXPOSURE_CHANGE_EV
    ev_median = df["ev100"].rolling(EXPOSURE_MEDIAN_WINDOW, center=True, min_periods=1).median()
    df["exposure_outlier"] = (ev_median - df["ev100"]) >= EXPOSURE_OUTLIER_EV

    # Combined "usable for frame-to-frame comparison" flag
    df["usable"] = df["decode_ok"] & df["time_ok"] & ~df["exposure_outlier"]

    # 6. Write ------------------------------------------------------------------
    df["frame_idx"] = np.arange(len(df))
    out = pd.DataFrame({
        "frame_idx": df["frame_idx"],
        "frame_id": df["frame_id"],
        "path": df["path"],
        "t_camera": df["t_camera"].dt.strftime("%Y-%m-%d %H:%M:%S.%f").str[:-4].fillna(""),
        "t_utc": fmt_utc(df["t_utc"]),
        "dt_s": df["dt_s"].round(2),
        "segment_id": df["segment_id"],
        "gap_before": df["gap_before"],
        "est_missing_before": df["est_missing_before"],
        "files_missing_before": df["files_missing_before"],
        "time_nonmonotonic": df["time_nonmonotonic"],
        "exposure_time_s": df["ExposureTime"],
        "iso": df["ISO"].round().astype("Int64"),
        "fnumber": df["FNumber"],
        "ev100": df["ev100"].round(3),
        "d_ev": df["d_ev"],
        "exposure_change": df["exposure_change"],
        "exposure_outlier": df["exposure_outlier"],
        "width": df["ImageWidth"].round().astype("Int64"),
        "height": df["ImageHeight"].round().astype("Int64"),
        "filesize": df["filesize"],
        "decode_ok": df["decode_ok"],
        "decode_problem": df["decode_problem"],
        "exif_ok": df["exif_ok"],
        "usable": df["usable"],
    })
    out.to_csv(out_dir / "manifest.csv", index=False)

    gaps = df[df["gap_before"]].copy()
    prev_idx = [df.loc[:i - 1, "time_ok"][::-1].idxmax() for i in gaps.index]
    gaps_out = pd.DataFrame({
        "after_frame_id": df.loc[prev_idx, "frame_id"].values,
        "before_frame_id": gaps["frame_id"].values,
        "gap_start_utc": fmt_utc(df.loc[prev_idx, "t_utc"]).values,
        "gap_end_utc": fmt_utc(gaps["t_utc"]).values,
        "gap_s": gaps["dt_s"].round(1).values,
        "est_frames_missing": (np.round(gaps["dt_s"] / median_dt) - 1).astype(int).values,
        "files_missing_by_counter": gaps["files_missing_before"].values,
    })
    gaps_out["cause"] = np.where(gaps_out["files_missing_by_counter"] > 0,
                                 "files missing from drive", "camera paused")
    gaps_out.to_csv(out_dir / "manifest_gaps.csv", index=False)

    seg = df[valid].groupby("segment_id").agg(
        first_frame_id=("frame_id", "first"), last_frame_id=("frame_id", "last"),
        start_utc=("t_utc", "min"), end_utc=("t_utc", "max"),
        n_frames=("frame_id", "size"), median_dt_s=("dt_s", "median"),
        exposure_changes=("exposure_change", "sum"),
        exposure_outliers=("exposure_outlier", "sum"))
    seg["start_utc"], seg["end_utc"] = fmt_utc(seg["start_utc"]), fmt_utc(seg["end_utc"])
    seg["duration_h"] = ((pd.to_datetime(seg["end_utc"]) - pd.to_datetime(seg["start_utc"]))
                         .dt.total_seconds() / 3600).round(2)
    seg.to_csv(out_dir / "manifest_segments.csv")

    # Report
    bad = out[~out["decode_ok"] | ~out["exif_ok"]]
    absdev = df.loc[df["exposure_change"], "d_ev"].abs().round(2)
    lines = [
        "Manifest report",
        "===============",
        f"Site                    : {cfg['site'] or '-'}   (config: {cfg['config_path'] or 'none'})",
        f"Raw dir                 : {raw_dir}",
        f"Camera (EXIF)           : {exif_model or '?'}, "
        f"{f'{exif_focal:g} mm' if exif_focal else '? mm'}",
        f"Images                  : {len(out)}  (usable {int(out['usable'].sum())})",
        f"Camera clock            : UTC{utc_offset_h:+g} h, drift {drift_s_per_day:g} s/day"
        f" (zero at {ref})",
        f"Time range (UTC)        : {fmt_utc(df['t_utc'].dropna().iloc[[0]]).iloc[0]}  ->  "
        f"{fmt_utc(df['t_utc'].dropna().iloc[[-1]]).iloc[0]}",
        f"Median interval         : {median_dt:.2f} s   (gap threshold {gap_threshold:.1f} s)",
        f"Gaps                    : {len(gaps_out)}  (total {gaps_out['gap_s'].sum() / 3600:.2f} h)",
        *[f"  {c:<24}: {int(n)} gaps, {h:.2f} h" for c, (n, h) in
          gaps_out.groupby("cause")["gap_s"].agg(["size", "sum"])
          .assign(sum=lambda x: x["sum"] / 3600).iterrows()],
        f"Files missing (counter) : {int(out['files_missing_before'].sum())} "
        "(camera file numbers with no file in the raw folder; check the original SD cards)",
        f"Segments                : {len(seg)}",
        f"Dropped frames (est.)   : {int(out['est_missing_before'].sum())} "
        f"in {int((out['est_missing_before'] > 0).sum())} places inside segments",
        f"Non-increasing times    : {n_nonmono}",
        f"Exposure changes        : {int(out['exposure_change'].sum())} "
        f"({100 * out['exposure_change'].mean():.1f}% of frames)",
        f"  |dEV| distribution    : {absdev.value_counts().sort_index().to_dict()}",
        f"Exposure outliers       : {int(out['exposure_outlier'].sum())} "
        f"(>= {EXPOSURE_OUTLIER_EV:g} EV below neighbours; blown-out frames, marked unusable)",
        f"Problem files           : {len(bad)}",
    ]
    for _, r in bad.iterrows():
        why = r["decode_problem"] or "no EXIF capture time"
        lines.append(f"  {r['path']:<28} {r['filesize']:>10} B  {why}")
    lines += ["", "Segments:", seg.to_string(), "",
              "Largest gaps:", gaps_out.sort_values("gap_s", ascending=False).head(20).to_string(index=False)]
    report = "\n".join(lines)
    (out_dir / "manifest_report.txt").write_text(report + "\n", encoding="utf-8")
    print("\n" + report)
    meta = {
        "site": cfg["site"],
        "config": cfg["config_path"],
        "raw_dir": str(raw_dir),
        "camera_model": exif_model,
        "focal_length_mm": exif_focal,
        "camera_clock_utc_offset_h": utc_offset_h,
        "clock_drift_s_per_day": drift_s_per_day,
        "drift_ref_camera_time": str(ref),
        "median_interval_s": round(median_dt, 3),
        "gap_threshold_s": round(gap_threshold, 3),
        "n_images": int(len(out)),
        "n_usable": int(out["usable"].sum()),
        "created": pd.Timestamp.now().isoformat(timespec="seconds"),
    }
    (out_dir / "manifest_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"\nWrote {out_dir / 'manifest.csv'} (+ manifest_meta.json) and gaps/segments/report next to it.")

    # 7. Coverage figure (plotCoverage.py) ------------------------------------
    if not args.no_plot:
        try:
            from plotCoverage import plot as plot_coverage
            plot_coverage(out_dir, title_site=f"{cfg['site'] or 'Timelapse'} camera")
        except Exception as e:      # never lose the manifest over a plotting problem
            print(f"Coverage figure failed ({e}); run plotCoverage.py separately.",
                  file=sys.stderr)


if __name__ == "__main__":
    main()

# Column notes (manifest.csv)
#   frame_idx          0..N-1 in capture order (for convenience only; join on frame_id)
#   frame_id           "<folder>/<file stem>", the stable key for all later steps
#   t_camera / t_utc   camera clock time / corrected UTC (ISO 8601, centiseconds)
#   dt_s               seconds since the previous frame with a valid time
#   segment_id         increments after every gap; never compare frames across segments
#   gap_before         dt_s above the gap threshold
#   est_missing_before frames probably missing just before this one (inside a segment)
#   files_missing_before camera file-counter numbers skipped before this file
#                      (images the camera took that are not in the raw folder)
#   exposure_outlier   far longer exposure than neighbours (blown-out frame); not usable
#   ev100, d_ev        exposure value at ISO 100 and change from the previous frame
#   exposure_change    |d_ev| >= EXPOSURE_CHANGE_EV: expect a brightness step
#   usable             decodes OK, has a capture time and is not an exposure outlier
