"""
Settings for one camera deployment, shared by every script.

Each deployment (one camera at one site for one field season) has a
deployment.yaml (template: deployment.example.yaml). The scripts look for it, in order:
  1. the --config option of the script;
  2. the DETECTCALVING_CONFIG environment variable;
  3. deployment.yaml in the folder that contains detectCalving/ (next to raw-images/).
Relative paths in the file are relative to the file itself. Without a file the
scripts use the old layout (raw-images/ next to detectCalving/, outputs in each
step's output/ folder), but buildManifest.py then needs --utc-offset.

Output folders
  work_dir set     <work_dir>/preprocess, autoDetect, autoDetect/cache, manualReview,
                   postprocess, analysis
  work_dir unset   detectCalving/<step>/output (and autoDetect/cache), as before
"""

import copy
import os
import sys
from pathlib import Path

import numpy as np

CODE_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = CODE_DIR.parent / "deployment.yaml"
ENV_VAR = "DETECTCALVING_CONFIG"

DEFAULTS = {
    "site": "",
    "raw_dir": None,            # default: raw-images next to detectCalving/
    "work_dir": None,           # default: each step's output/ folder inside detectCalving/
    "workers": None,            # parallel processes; default: CPU cores - 2 (see workers())
    "credit": "",               # text under the time in the timelapse video (e.g. who made it)
    "logos": [],                # image files shown bottom-right in the timelapse video
    "logo_height_px": 70,       # their height in a 1080-px-high video (scaled with --height)
    "logo_panel": True,         # white panel behind the logos, so they show on any background
    "camera": {"model": None, "focal_length_mm": None, "pixel_pitch_um": None},
    "clock": {"utc_offset_h": None, "drift_s_per_day": 0.0,
              "drift_ref_camera_time": None, "evidence": ""},
    "scale": {"m_per_px": None, "distance_to_front_m": None, "notes": ""},
    "detection": {"min_area_px": 800, "min_area_m2": None, "k_sigma": 5.0,
                  "align_region": "auto"},
    "tide": {"source": None, "lat": None, "lon": None, "how_factor": 1.13,
             "how_lag_min": 17.0, "csv": None, "notes": ""},
}


def _merge(base, over, where=""):
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if k not in base:
            print(f"WARNING: unknown setting '{where}{k}' in deployment config (ignored)",
                  file=sys.stderr)
            continue
        if isinstance(base[k], dict):
            if not isinstance(v, dict):
                sys.exit(f"ERROR: deployment config: '{where}{k}' must be a section")
            out[k] = _merge(base[k], v, f"{where}{k}.")
        else:
            out[k] = v
    return out


def find_config(path=None):
    """The config file to use, or None."""
    if path:
        p = Path(path).expanduser()
        if not p.exists():
            sys.exit(f"ERROR: config file {p} not found.")
        return p.resolve()
    if os.environ.get(ENV_VAR):
        p = Path(os.environ[ENV_VAR]).expanduser()
        if not p.exists():
            sys.exit(f"ERROR: {ENV_VAR}={p}: file not found.")
        return p.resolve()
    return DEFAULT_CONFIG.resolve() if DEFAULT_CONFIG.exists() else None


def load(path=None, quiet=False):
    """Read the deployment config (see the module notes). Returns a dict."""
    p = find_config(path)
    raw = {}
    if p is not None:
        import yaml                       # only needed when there is a config file
        raw = yaml.safe_load(p.read_text()) or {}
        if not isinstance(raw, dict):
            sys.exit(f"ERROR: {p} is not a YAML mapping.")
    cfg = _merge(DEFAULTS, raw)
    base = p.parent if p else CODE_DIR.parent
    cfg["raw_dir"] = (base / cfg["raw_dir"]).resolve() if cfg["raw_dir"] else \
        (CODE_DIR.parent / "raw-images").resolve()
    cfg["work_dir"] = (base / cfg["work_dir"]).resolve() if cfg["work_dir"] else None
    cfg["config_path"] = str(p) if p else None
    d = cfg["detection"]
    if d["min_area_m2"] is not None and scale_function(cfg) is None:
        sys.exit("ERROR: deployment config sets detection.min_area_m2 but no scale "
                 "(set scale.m_per_px, or scale.distance_to_front_m with the camera's "
                 "focal_length_mm and pixel_pitch_um).")
    if not quiet:
        print(f"Deployment config: {p if p else 'none (default layout)'}"
              + (f"  [{cfg['site']}]" if cfg["site"] else ""))
    return cfg


def paths(cfg):
    """Output folder of every step."""
    w = cfg["work_dir"]
    if w is None:
        return {"preprocess": CODE_DIR / "preprocess" / "output",
                "detect": CODE_DIR / "autoDetect" / "output",
                "cache": CODE_DIR / "autoDetect" / "cache",
                "review": CODE_DIR / "manualReview" / "output",
                "postprocess": CODE_DIR / "postprocess" / "output",
                "analysis": CODE_DIR / "analysis" / "output"}
    return {"preprocess": w / "preprocess", "detect": w / "autoDetect",
            "cache": w / "autoDetect" / "cache", "review": w / "manualReview",
            "postprocess": w / "postprocess", "analysis": w / "analysis"}


# ---------------------------------------------------------------------------------
# Image scale
# ---------------------------------------------------------------------------------
def scale_function(cfg):
    """Function x (full-res image px) -> metres per pixel on the ice front, or None
    if the config gives no scale.

    One pixel covers distance x pixel_pitch / focal_length on a surface facing the
    camera. scale.distance_to_front_m is one number, or a list of [x_px, metres]
    points along the front (interpolated in x) when the front is viewed obliquely.
    """
    s, cam = cfg["scale"], cfg["camera"]
    if s["m_per_px"] is not None:
        v = float(s["m_per_px"])
        return lambda x: np.full(np.shape(x), v, dtype=float)
    d = s["distance_to_front_m"]
    if d is None:
        return None
    f, pitch = cam["focal_length_mm"], cam["pixel_pitch_um"]
    if not f or not pitch:
        sys.exit("ERROR: scale.distance_to_front_m needs camera.focal_length_mm and "
                 "camera.pixel_pitch_um in the deployment config.")
    k = (float(pitch) * 1e-6) / (float(f) * 1e-3)        # m per px per m of distance
    if isinstance(d, (int, float)):
        v = float(d) * k
        return lambda x: np.full(np.shape(x), v, dtype=float)
    pts = sorted((float(x), float(m)) for x, m in d)
    xs, ds = np.array([p[0] for p in pts]), np.array([p[1] for p in pts])
    return lambda x: np.interp(np.asarray(x, dtype=float), xs, ds) * k


def scale_summary(cfg, full_w=None):
    """One line describing the scale, for logs and metadata."""
    fn = scale_function(cfg)
    if fn is None:
        return "no scale set (areas in pixels only)"
    if full_w:
        hi = fn(np.linspace(0, full_w, 50))
        return (f"{hi.min():.3f}-{hi.max():.3f} m/px across the image "
                f"(1 px = {hi.min() ** 2:.4f}-{hi.max() ** 2:.4f} m2)")
    v = float(fn(np.array(0.0)))
    return f"{v:.3f} m/px (1 px = {v * v:.4f} m2)"


def workers(cfg, cli=None, cap=None):
    """Number of parallel processes: --workers if given, else `workers` in the config,
    else all CPU cores but two (at most `cap`, for scripts that gain little from more)."""
    for v, where in ((cli, "--workers"), (cfg.get("workers"), "workers in the deployment config")):
        if v is not None:
            try:
                n = int(v)
            except (TypeError, ValueError):
                sys.exit(f"ERROR: {where} must be a whole number, not '{v}'.")
            if n < 1:
                sys.exit(f"ERROR: {where} must be at least 1.")
            return n
    n = max(1, (os.cpu_count() or 2) - 2)
    return min(n, cap) if cap else n


def one_thread_worker():
    """Pool initializer: OpenCV in this process uses one thread. Without it every worker
    spreads its resizing and warping over all cores, so --workers would not limit the load."""
    import cv2
    cv2.setNumThreads(1)


def add_workers_arg(ap):
    ap.add_argument("--workers", type=int, default=None,
                    help="parallel processes (default: workers in the deployment config, "
                         "else CPU cores - 2)")


def add_config_arg(ap):
    ap.add_argument("--config", type=Path, default=None,
                    help=f"deployment config (default: ${ENV_VAR}, or {DEFAULT_CONFIG.name} "
                         "next to raw-images/)")
