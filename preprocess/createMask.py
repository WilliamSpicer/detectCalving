#!/usr/bin/env python3
"""
Draw the masks used by autoDetect/detectCalvingEvents.py.

  glacier-front mask (required)   the ice face to search for calving
  stable-ground mask (optional)   areas that never move (mountains, rock, land),
                                  used to steady the camera instead of the ice
                                  front. Leave it out where no stable ground is in
                                  view; the detector then aligns on the ice front
                                  and the strip above it, as before.

Masks are polygons in FULL-RESOLUTION pixel coordinates of the raw images, so they
work at any processing scale. Run buildManifest.py first.

Outputs (in the preprocess output folder: work_dir/preprocess, or ./output):
  glacierMask.json          polygon, reference frame and image size
  glacierMask_preview.jpg   the polygon drawn on the reference frame (check it!)
  stableMask.json           stable-ground polygons (--stable)
  stableMask_preview.jpg    both masks drawn on the reference frame

Usage:
  python createMask.py                              # draw on the default frame
  python createMask.py --frame 101CANON/IMG_0500    # draw on a chosen frame
  python createMask.py --stable                     # draw stable ground (after the
                                                    # glacier mask, on its frame)
  python createMask.py --from-legacy output/glacierMask.png --frame 100CANON/IMG_8909
      convert an old 1920x1080 mask PNG (from the downscaled-image workflow)
  Add --config FILE to choose the deployment (see deployment.py).
  To stop using the stable-ground mask, delete stableMask.json, or set
  detection.align_region: front in the deployment config.

Controls while drawing:
  left click  add point            U / Backspace  undo last point
  N           start another area (--stable only: several areas are allowed)
  + / -       zoom in / out        W / A / S / D  pan
  R           reset                Enter or Q     save and quit
  Esc         quit without saving
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import deployment  # noqa: E402

OUT_DIR = None                 # preprocess output folder, set in main() from the config
DEFAULT_FRAME_DELAY_MIN = 30   # default frame: 30 min into the continuous record


# =================================================================================
# Manifest helpers
# =================================================================================
def load_manifest(out_dir: Path):
    meta_path = out_dir / "manifest_meta.json"
    if not meta_path.exists():
        sys.exit(f"ERROR: {meta_path} not found. Run buildManifest.py first.")
    meta = json.loads(meta_path.read_text())
    m = pd.read_csv(out_dir / "manifest.csv",
                    usecols=["frame_id", "path", "t_utc", "segment_id", "usable"])
    return meta, m


def default_frame(m: pd.DataFrame) -> str:
    seg_sizes = m.groupby("segment_id").size()
    first_long = seg_sizes[seg_sizes >= 100].index.min()
    seg = m[(m["segment_id"] == first_long) & m["usable"]]
    t = pd.to_datetime(seg["t_utc"].str.rstrip("Z"))
    target = t.iloc[0] + pd.Timedelta(minutes=DEFAULT_FRAME_DELAY_MIN)
    return seg.loc[(t - target).abs().idxmin(), "frame_id"]


def frame_path(meta, m, frame_id: str) -> Path:
    row = m[m["frame_id"] == frame_id]
    if row.empty:
        sys.exit(f"ERROR: frame {frame_id} is not in the manifest.")
    return Path(meta["raw_dir"]) / row["path"].iloc[0]


# =================================================================================
# Save / preview
# =================================================================================
def save_mask(points_full, frame_id, full_size, source, display_img, disp_scale):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    mask_json, preview = OUT_DIR / "glacierMask.json", OUT_DIR / "glacierMask_preview.jpg"
    poly = [[round(float(x), 1), round(float(y), 1)] for x, y in points_full]
    data = {
        "polygon_xy_fullres": poly,
        "image_width": int(full_size[0]),
        "image_height": int(full_size[1]),
        "reference_frame_id": frame_id,
        "source": source,
        "created": pd.Timestamp.now().isoformat(timespec="seconds"),
    }
    mask_json.write_text(json.dumps(data, indent=2) + "\n")
    prev = display_img.copy()
    pts = (np.array(points_full) / disp_scale).round().astype(np.int32)
    overlay = prev.copy()
    cv2.fillPoly(overlay, [pts], (0, 0, 255))
    prev = cv2.addWeighted(overlay, 0.25, prev, 0.75, 0)
    cv2.polylines(prev, [pts], True, (0, 0, 255), 2, cv2.LINE_AA)
    cv2.putText(prev, f"{frame_id}  ({len(poly)} points)", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)
    cv2.imwrite(str(preview), prev)
    print(f"Saved {mask_json} ({len(poly)} points) and preview {preview}")


def convert_legacy(png: Path, full_w: int, full_h: int):
    """Old masks were drawn on images letterboxed into a fixed canvas (1920x1080)."""
    m = cv2.imread(str(png), cv2.IMREAD_GRAYSCALE)
    if m is None:
        sys.exit(f"ERROR: cannot read {png}")
    H, W = m.shape
    s = min(W / full_w, H / full_h)
    pad_x, pad_y = (W - full_w * s) / 2, (H - full_h * s) / 2
    cs, _ = cv2.findContours((m > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        sys.exit("ERROR: legacy mask is empty.")
    c = max(cs, key=cv2.contourArea)
    c = cv2.approxPolyDP(c, 1.0, True).reshape(-1, 2).astype(float)
    x = np.clip((c[:, 0] - pad_x) / s, 0, full_w - 1)
    y = np.clip((c[:, 1] - pad_y) / s, 0, full_h - 1)
    return list(zip(x, y))


def save_stable(polys_full, frame_id, full_size, display_img, disp_scale, glacier_poly):
    """Save the stable-ground polygons, and a preview with both masks."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = {
        "polygons_xy_fullres": [[[round(float(x), 1), round(float(y), 1)] for x, y in pg]
                                for pg in polys_full],
        "image_width": int(full_size[0]),
        "image_height": int(full_size[1]),
        "reference_frame_id": frame_id,
        "created": pd.Timestamp.now().isoformat(timespec="seconds"),
    }
    (OUT_DIR / "stableMask.json").write_text(json.dumps(data, indent=2) + "\n")
    prev, overlay = display_img.copy(), display_img.copy()
    g = (np.array(glacier_poly) / disp_scale).round().astype(np.int32)
    cv2.fillPoly(overlay, [g], (0, 0, 255))
    for pg in polys_full:
        cv2.fillPoly(overlay, [(np.array(pg) / disp_scale).round().astype(np.int32)], (0, 200, 0))
    prev = cv2.addWeighted(overlay, 0.3, prev, 0.7, 0)
    cv2.polylines(prev, [g], True, (0, 0, 255), 2, cv2.LINE_AA)
    for pg in polys_full:
        cv2.polylines(prev, [(np.array(pg) / disp_scale).round().astype(np.int32)], True,
                      (0, 200, 0), 2, cv2.LINE_AA)
    cv2.putText(prev, f"{frame_id}  green: stable ground ({len(polys_full)} areas), red: ice front",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.imwrite(str(OUT_DIR / "stableMask_preview.jpg"), prev)
    print(f"Saved {OUT_DIR / 'stableMask.json'} ({len(polys_full)} areas) and preview "
          f"{OUT_DIR / 'stableMask_preview.jpg'}")

    # Stable ground must not include the ice front: warn about any overlap
    W, H = full_size
    s = 4
    a = np.zeros((H // s, W // s), np.uint8)
    b = np.zeros_like(a)
    cv2.fillPoly(a, [(np.array(glacier_poly) / s).round().astype(np.int32)], 1)
    for pg in polys_full:
        cv2.fillPoly(b, [(np.array(pg) / s).round().astype(np.int32)], 1)
    if (a & b).any():
        print(f"WARNING: the stable-ground areas overlap the ice-front mask "
              f"({100 * (a & b).sum() / b.sum():.0f}% of them). Redraw them on ground that "
              "does not move.", file=sys.stderr)


# =================================================================================
# Interactive drawing (on a 1/4-resolution view; points saved at full resolution)
# =================================================================================
def draw_interactive(image, multi=False, fixed_polys=()):
    """Click polygon points on `image`. Returns a list of polygons (display px), or
    None if cancelled. multi=True allows several polygons (N starts the next one).
    fixed_polys are drawn for reference (e.g. the ice-front mask) and not edited."""
    h, w = image.shape[:2]
    state = {"points": [], "done": [], "zoom": 1.0, "pan_x": 0, "pan_y": 0}
    pan_step = 20
    what = "stable ground (N: next area)" if multi else "glacier mask"
    win = (f"Draw {what} - click: add, U: undo, +/-: zoom, WASD: pan, R: reset, "
           "Enter/Q: save, Esc: cancel")

    def view_size():
        return int(w / state["zoom"]), int(h / state["zoom"])

    def render():
        vw, vh = view_size()
        state["pan_x"] = max(0, min(state["pan_x"], w - vw))
        state["pan_y"] = max(0, min(state["pan_y"], h - vh))
        px, py = state["pan_x"], state["pan_y"]
        view = cv2.resize(image[py:py + vh, px:px + vw], (w, h), interpolation=cv2.INTER_LINEAR)

        def to_view(poly):
            return np.array([(int((x - px) * w / vw), int((y - py) * h / vh)) for x, y in poly])
        for poly in fixed_polys:
            cv2.polylines(view, [to_view(poly)], True, (0, 0, 255), 1, cv2.LINE_AA)
        for poly in state["done"]:
            cv2.polylines(view, [to_view(poly)], True, (0, 200, 0), 2, cv2.LINE_AA)
        pts = [tuple(p) for p in to_view(state["points"])] if state["points"] else []
        for p in pts:
            cv2.circle(view, p, 4, (0, 0, 255), -1)
        if len(pts) >= 2:
            cv2.polylines(view, [np.array(pts)], len(pts) >= 3, (0, 255, 0), 2)
        return view

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            vw, vh = view_size()
            state["points"].append((x * vw / w + state["pan_x"], y * vh / h + state["pan_y"]))

    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)
    save = False
    while True:
        cv2.imshow(win, render())
        key = cv2.waitKey(20) & 0xFF
        if key in (13, ord("q")):
            save = True
            break
        if key == 27:
            break
        if key in (ord("u"), 8, 127) and state["points"]:
            state["points"].pop()
        elif key == ord("n") and multi:
            if len(state["points"]) >= 3:
                state["done"].append(state["points"])
                state["points"] = []
        elif key == ord("r"):
            state.update(points=[], done=[], zoom=1.0, pan_x=0, pan_y=0)
        elif key in (ord("+"), ord("=")):
            state["zoom"] = min(state["zoom"] * 1.2, 10)
        elif key == ord("-"):
            state["zoom"] = max(state["zoom"] / 1.2, 1.0)
        elif key == ord("a"):
            state["pan_x"] -= pan_step
        elif key == ord("d"):
            state["pan_x"] += pan_step
        elif key == ord("w"):
            state["pan_y"] -= pan_step
        elif key == ord("s"):
            state["pan_y"] += pan_step
    cv2.destroyAllWindows()
    if not save:
        return None
    polys = state["done"] + ([state["points"]] if len(state["points"]) >= 3 else [])
    return polys if multi else (polys[0] if polys else state["points"])


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frame", help="frame_id to draw on, e.g. 101CANON/IMG_0500 "
                                    "(default: 30 min into the continuous record)")
    ap.add_argument("--from-legacy", type=Path,
                    help="convert an old 1920x1080 glacierMask.png instead of drawing")
    ap.add_argument("--stable", action="store_true",
                    help="draw the optional stable-ground mask (used to steady the camera), "
                         "on the glacier mask's reference frame")
    deployment.add_config_arg(ap)
    args = ap.parse_args()
    global OUT_DIR
    OUT_DIR = deployment.paths(deployment.load(args.config))["preprocess"]

    meta, m = load_manifest(OUT_DIR)
    glacier = None
    if args.stable:
        gp = OUT_DIR / "glacierMask.json"
        if not gp.exists():
            sys.exit("ERROR: draw the glacier mask first (python createMask.py); the "
                     "stable-ground mask is drawn on the same reference frame.")
        glacier = json.loads(gp.read_text())
        if args.frame and args.frame != glacier["reference_frame_id"]:
            sys.exit(f"ERROR: the stable-ground mask must be drawn on the glacier mask's "
                     f"reference frame, {glacier['reference_frame_id']}.")
        args.frame = glacier["reference_frame_id"]
    frame_id = args.frame or default_frame(m)
    path = frame_path(meta, m, frame_id)
    full = cv2.imread(str(path), cv2.IMREAD_REDUCED_COLOR_4)
    if full is None:
        sys.exit(f"ERROR: cannot read {path}")
    # Full-resolution size from the file header (reduced read is 1/4 size)
    hdr = m.merge(pd.read_csv(OUT_DIR / "manifest.csv", usecols=["frame_id", "width", "height"]),
                  on="frame_id")
    row = hdr[hdr["frame_id"] == frame_id].iloc[0]
    full_w, full_h = int(row["width"]), int(row["height"])
    disp_scale = full_w / full.shape[1]
    print(f"Reference frame {frame_id} ({full_w}x{full_h}), shown at 1/{disp_scale:g} scale")

    if args.from_legacy:
        pts_full = convert_legacy(args.from_legacy, full_w, full_h)
        save_mask(pts_full, frame_id, (full_w, full_h), f"converted from {args.from_legacy.name}",
                  full, disp_scale)
        return

    if args.stable:
        g_disp = [(x / disp_scale, y / disp_scale) for x, y in glacier["polygon_xy_fullres"]]
        polys = draw_interactive(full, multi=True, fixed_polys=[g_disp])
        if polys is None:
            print("Cancelled, nothing saved.")
        elif not polys:
            print("Stable-ground mask not saved: need at least one area of 3 or more points.")
        else:
            save_stable([[(x * disp_scale, y * disp_scale) for x, y in pg] for pg in polys],
                        frame_id, (full_w, full_h), full, disp_scale,
                        glacier["polygon_xy_fullres"])
        return

    pts = draw_interactive(full)
    if pts is None:
        print("Cancelled, nothing saved.")
    elif len(pts) < 3:
        print("Mask not saved: need at least 3 points.")
    else:
        save_mask([(x * disp_scale, y * disp_scale) for x, y in pts], frame_id,
                  (full_w, full_h), "drawn", full, disp_scale)


if __name__ == "__main__":
    main()
