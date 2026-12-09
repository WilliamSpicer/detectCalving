"""
Shared helpers for the video scripts in this folder: loading the manifest and
alignment shifts, reading and aligning frames, drawing labels, and writing video
by piping frames straight into ffmpeg (no temporary image files).
"""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import deployment  # noqa: E402

ALIGN_SCALE = 4          # detection shifts are stored at 1/4 resolution

# Folders of the other steps: set by configure() from the deployment config
PREP_DIR = DETECT_DIR = REVIEW_DIR = OUT_DIR = None


def configure(config_path=None):
    """Read the deployment config and set the input/output folders. Call first."""
    global PREP_DIR, DETECT_DIR, REVIEW_DIR, OUT_DIR
    cfg = deployment.load(config_path)
    P = deployment.paths(cfg)
    PREP_DIR, DETECT_DIR, REVIEW_DIR, OUT_DIR = (P["preprocess"], P["detect"], P["review"],
                                                 P["postprocess"])
    return cfg


# ------------------------------------------------------------------ inputs
def load_manifest():
    meta_p = PREP_DIR / "manifest_meta.json"
    if not meta_p.exists():
        sys.exit(f"ERROR: {meta_p} not found. Run preprocess/buildManifest.py first.")
    meta = json.loads(meta_p.read_text())
    m = pd.read_csv(PREP_DIR / "manifest.csv",
                    usecols=["frame_id", "path", "t_utc", "dt_s", "segment_id", "usable",
                             "width", "height"])
    m["t"] = pd.to_datetime(m["t_utc"].str.rstrip("Z"), errors="coerce")
    return meta, m


def load_shifts():
    """Per-frame alignment shifts (full-res px) from the detection run, if available."""
    p = DETECT_DIR / "frame_scores.csv"
    if not p.exists():
        return {}
    s = pd.read_csv(p, usecols=["frame_id", "dx", "dy"]).dropna()
    return {f: (dx * ALIGN_SCALE, dy * ALIGN_SCALE)
            for f, dx, dy in zip(s["frame_id"], s["dx"], s["dy"])}


# ------------------------------------------------------------------ frames
_REDUCED = {4: cv2.IMREAD_REDUCED_COLOR_4, 2: cv2.IMREAD_REDUCED_COLOR_2, 1: cv2.IMREAD_COLOR}


def read_frame(path, out_w, out_h, shift=(0.0, 0.0), full_h=3456):
    """Read a raw JPEG, remove the camera shift (full-res px), resize to out_w x out_h.
    The JPEG decoder downscales by 2 or 4 when the output is small enough (much faster)."""
    factor = next(f for f in (4, 2, 1) if full_h / f >= out_h or f == 1)
    img = cv2.imread(str(path), _REDUCED[factor])
    if img is None:
        return None
    dx, dy = shift
    if dx or dy:
        M = np.float32([[1, 0, -dx / factor], [0, 1, -dy / factor]])
        img = cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REPLICATE)
    if (img.shape[1], img.shape[0]) != (out_w, out_h):
        img = cv2.resize(img, (out_w, out_h), interpolation=cv2.INTER_AREA)
    return img


def even_size(w, h):
    return int(w) // 2 * 2, int(h) // 2 * 2


# ------------------------------------------------------------------ drawing
def logo_strip(logos, panel=True):
    """Logos side by side, each at its own height in px (logos: list of (path, height)),
    centred on one line, as a BGRA image (with a white panel behind them if panel).
    Transparent PNGs keep their transparency. The logos are lined up on the bottom of
    what is visible in each (not on the edges of their files, which may hold empty margin)."""
    imgs = []
    for p, height in logos:
        im = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if im is None:
            sys.exit(f"ERROR: logo {p} not found or not an image.")
        if im.ndim == 2:
            im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGRA)
        elif im.shape[2] == 3:
            im = cv2.cvtColor(im, cv2.COLOR_BGR2BGRA)
        if im.dtype != np.uint8:                      # 16-bit PNG
            im = (im / 257).astype(np.uint8)
        w = max(1, int(round(im.shape[1] * height / im.shape[0])))
        imgs.append(cv2.resize(im, (w, height), interpolation=cv2.INTER_AREA))
    bottoms = [visible_box(i)[3] for i in imgs]           # last visible row of each logo
    base = max(bottoms)
    tops = [base - b for b in bottoms]                    # row of each logo in the strip
    height = max(t + i.shape[0] for t, i in zip(tops, imgs))
    gap = int(round(max(i.shape[0] for i in imgs) * 0.35))
    pad = int(round(height * 0.2)) if panel else 0
    W = sum(i.shape[1] for i in imgs) + gap * (len(imgs) - 1) + 2 * pad
    strip = np.zeros((height + 2 * pad, W, 4), np.uint8)
    if panel:
        strip[:] = (255, 255, 255, 215)
    x = pad
    for im, t in zip(imgs, tops):
        y = pad + t
        dst = strip[y:y + im.shape[0], x:x + im.shape[1]]
        a = im[:, :, 3:4].astype(np.float32) / 255
        dst[:, :, :3] = (im[:, :, :3] * a + dst[:, :, :3] * (1 - a)).astype(np.uint8)
        dst[:, :, 3] = np.maximum(dst[:, :, 3], im[:, :, 3])
        x += im.shape[1] + gap
    return strip


def visible_box(rgba, min_alpha=10):
    """(x0, y0, x1, y1) of the visible part of a BGRA image (inclusive)."""
    ys, xs = np.nonzero(rgba[:, :, 3] > min_alpha)
    if len(xs) == 0:
        return 0, 0, rgba.shape[1] - 1, rgba.shape[0] - 1
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def overlay(img, rgba, x, y):
    """Blend a BGRA image onto img with its top-left corner at (x, y)."""
    H, W = img.shape[:2]
    h, w = rgba.shape[:2]
    x0, y0 = max(0, x), max(0, y)                 # parts outside the frame are cut off
    x1, y1 = min(W, x + w), min(H, y + h)
    if x1 <= x0 or y1 <= y0:
        return
    src = rgba[y0 - y:y1 - y, x0 - x:x1 - x]
    roi = img[y0:y1, x0:x1]
    a = src[:, :, 3:4].astype(np.float32) / 255
    roi[:] = (src[:, :, :3] * a + roi * (1 - a)).astype(np.uint8)


def label(img, text, org, scale, color=(255, 255, 255), bg=(0, 0, 0), alpha=0.55,
          thickness=None, pad=None):
    """Text on a translucent box; org is the box's top-left corner. Returns the box."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = thickness or max(1, int(round(scale * 2)))
    pad = pad if pad is not None else int(10 * scale)
    (tw, th), base = cv2.getTextSize(text, font, scale, thickness)
    x, y = org
    x1, y1 = x + tw + 2 * pad, y + th + base + 2 * pad
    H, W = img.shape[:2]
    x, y, x1, y1 = max(0, x), max(0, y), min(W, x1), min(H, y1)
    roi = img[y:y1, x:x1]
    roi[:] = cv2.addWeighted(roi, 1 - alpha, np.full_like(roi, bg), alpha, 0)
    cv2.putText(img, text, (x + pad, y + pad + th), font, scale, color, thickness, cv2.LINE_AA)
    return x, y, x1, y1


def fmt_duration(s):
    s = int(round(s))
    if s < 60:
        return f"{s} s"
    if s < 3600:
        return f"{s // 60} min {s % 60:02d} s"
    return f"{s // 3600} h {s % 3600 // 60:02d} min"


# ------------------------------------------------------------------ video
def default_encoder():
    out = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True)
    return "h264_videotoolbox" if "h264_videotoolbox" in out.stdout else "libx264"


def open_writer(path, w, h, fps, bitrate="12M", encoder=None, threads=None):
    """ffmpeg reading raw BGR frames on stdin. threads: encoder threads (libx264; default
    ffmpeg's own choice, about 1.5 per core)."""
    if shutil.which("ffmpeg") is None:
        sys.exit("ERROR: ffmpeg not found (macOS: brew install ffmpeg; Linux: sudo apt install ffmpeg).")
    encoder = encoder or default_encoder()
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
           "-c:v", encoder]
    if encoder == "libx264":
        cmd += ["-preset", "medium", "-crf", "20"]
        if threads:
            cmd += ["-threads", str(threads)]
    else:
        cmd += ["-b:v", bitrate, "-allow_sw", "1"]
    cmd += ["-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def close_writer(proc):
    proc.stdin.close()
    if proc.wait() != 0:
        sys.exit("ERROR: ffmpeg failed while writing the video.")
