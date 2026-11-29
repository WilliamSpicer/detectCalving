# detectCalving
A Python toolkit for detecting iceberg calving events in high-resolution, high-frequency
timelapse imagery (e.g. one image every 2–3 s).

It was first built for Borebreen, Svalbard (8–14 Aug 2025, during a surge), with a Canon 700D
on the northern side of the fjord taking an image every 3 s. It has since been developed for
high-frequency imagery (an image every 2–3 s) from Wahlenbergbreen (29 Jul – 1 Aug 2026;
Canon 700D, 85 mm prime lens) and Tunabreen (30 Jul – 2 Aug 2026; Canon 650D, 50 mm prime
lens).

### Where the raw images go
Keep the camera's original images in a folder named `raw-images` next to `detectCalving/`,
in the folder structure the camera created (e.g. `raw-images/100CANON/`, `101CANON/`, …).
Another location works too: pass it to `buildManifest.py` with `--raw-dir`.

## Setup
Requires Python 3.10+, plus `exiftool` and `ffmpeg` (e.g. `brew install exiftool ffmpeg`).

```bash
cd detectCalving
python3 -m venv .venv
source .venv/bin/activate        # run this in each new terminal before the scripts
pip install -r requirements.txt
```

On an external drive formatted for Windows/macOS (exFAT), macOS creates hidden `._` files.
They are ignored by git and by the scripts. If git starts reporting `non-monotonic index`
errors, run `dot_clean .` from `detectCalving/`.

## Workflow for a new deployment
Four steps: build the manifest, draw the mask, detect events, review them; then, optionally,
make videos (see *Videos* below). Each script finds
its inputs relative to its own location, so it can be run from any folder; the commands below
`cd` into each folder for clarity. Every script lists its options with `--help`.

### 1. Build the image manifest (`preprocess/buildManifest.py`)
```bash
cd preprocess
python buildManifest.py --raw-dir /path/to/raw-images --utc-offset 2
```
- `--raw-dir`: folder containing the camera's `1*CANON` folders (default `../../raw-images`).
- `--utc-offset`: hours the camera clock was ahead of UTC (see *Camera clock and UTC* below).
- Optional: `--drift` (clock drift, s/day), `--full-decode` (fully decode every image as
  well; slower, more thorough), `--refresh-exif` (re-read capture times instead of using
  the cached `exif_raw.csv`), `--no-plot` (skip the figure), `--workers` (parallel processes).

This reads every image's capture time and exposure settings, converts times to UTC, checks
every file is a complete JPEG, and flags gaps, dropped frames, exposure changes and
blown-out frames. **Read `output/manifest_report.txt` and look at `output/coverage.png`
before going further**: they show how much of the deployment was actually recorded.

| Output (`preprocess/output/`) | What it is |
|---|---|
| `manifest.csv` | One row per raw image, keyed by `frame_id` (e.g. `101CANON/IMG_3815`): UTC time, interval, segment, flags, and `usable` |
| `manifest_report.txt` | Summary: time range, gaps, damaged files, exposure changes |
| `manifest_gaps.csv`, `manifest_segments.csv` | Each gap (with cause) and each continuous recording segment |
| `coverage.png` / `.pdf`, `coverage_hourly.csv` | Coverage figure, and hours actually observed per clock hour (made by `plotCoverage.py`; redraw on its own with `python plotCoverage.py`) |
| `manifest_meta.json` | Settings used (raw folder, UTC offset); read by the later steps |
| `exif_raw.csv` | Cached capture times and exposure settings, so re-runs skip exiftool |

#### Camera clock and UTC
Camera EXIF times are whatever the camera clock was set to; the camera's own time-zone
setting is not reliable. Establish the offset from an outside reference:
- a phone or GPS clock photographed with the camera, or phone photos of the setup (phones
  store their UTC offset);
- field notes of when the camera started;
- if needed, the sun: under midnight sun, shadow directions show local solar time.

For Wahlenbergbreen 2026 the camera clock was on Svalbard summer time (UTC+2), established from
phone setup photos and field notes. The evidence is recorded in `buildManifest.py`. Use
`--drift` (s/day) if a second reference shows the clock drifted.

**Check the offset separately for every camera and deployment.** The Tunabreen camera
(Canon 650D) has not been checked yet; do not assume it matches Wahlenbergbreen.

### 2. Draw the glacier-front mask (`preprocess/createMask.py`)
```bash
python createMask.py                              # draw on a default frame
python createMask.py --frame 101CANON/IMG_0500    # or choose the frame
```
Click around the calving face; `U` undoes a point, `+`/`-` zoom, `W/A/S/D` pan, `R` resets,
`Enter` or `Q` saves, `Esc` quits without saving.
Keep the lower edge on the waterline: water in the mask lets drifting ice trigger false
detections. Check `output/glacierMask_preview.jpg`.

The mask is saved as a polygon in full-resolution pixels (`output/glacierMask.json`).
An old 1920×1080 mask PNG can be converted instead of redrawn:
`python createMask.py --from-legacy output/glacierMask.png --frame <frame it was drawn on>`.

### 3. Detect calving events (`autoDetect/detectCalvingEvents.py`)
```bash
cd ../autoDetect
python detectCalvingEvents.py
```
- **Pass 1** reads each usable raw image once at 1/4 resolution, aligns it to the mask's
  reference frame (removing camera shake and slow drift), and caches the ice-front crop
  in `cache/`. Alignment compares edge images rather than brightness, so it stays reliable
  when the sun is low. This takes about 12 min for 54,000 images; an interrupted run
  resumes where it stopped.
- **Pass 2** compares, for every frame, the median of the 3 frames before with the median of
  the 3 frames from that point on. It never compares across a gap. Brightness is normalised
  so exposure steps and cloud shadows cancel. Changes that persist (ice lost, a new face)
  are kept; one-frame noise (birds, waves) is not.
- Flagged frames close in time and position are grouped into **events**, and a preview
  image is written for each. With the cache in place, a whole run takes about 2 minutes.

| Output (`autoDetect/output/`) | What it is |
|---|---|
| `events.csv` | One row per event: UTC start/peak/end, before/after frames, changed area and position (full-resolution pixels) |
| `event_previews/event_NNNN.jpg` | Before / after / difference image of each event, cropped from the full-resolution files |
| `events_hourly.csv` | Events per clock hour, hours observed, and **events per observed hour** |
| `frame_scores.csv` | Score of every frame, for tuning |
| `detection_meta.json` | Settings used for the run |

Try it on a short period first:
`python detectCalvingEvents.py --start 2026-07-29T12:00 --end 2026-07-29T14:00`.

Other options: `--no-previews` (skip the preview images), `--rebuild-cache` (re-read all
images), `--workers` (parallel processes), `--out-dir` and `--cache-dir` (e.g. to keep the
cache on a faster disk).

**Tuning.** Look through the previews, then re-run; only pass 2 is repeated, so this takes
about 2 minutes.
- `--min-area` (default 800 full-resolution px) is the main control. Lower it to catch
  smaller ice falls (more false positives); raise it to keep only larger events. On
  Wahlenberg (178 events at the default), events above ~1,500 px were consistently real
  calving. Smaller ones mix real ice falls with two kinds of false positive:
  - brash ice drifting at the waterline;
  - shadow edges moving across the face when the sun is low (around 01:00–04:00 UTC in
    late July). These repeat at the same spot every minute or two, so a run of small
    events at one position is a warning sign.
- `--k-sigma` (default 5) sets how far above a frame's noise level a pixel must change.
- Other settings (mask edge shrink, merge distances, window sizes) are constants at the top
  of the script.

Delete `autoDetect/cache/` (about 20 GB for 54,000 images) when you have finished with a
deployment. The cache is rebuilt automatically if the manifest or mask changes.

### 4. Review and classify events (`manualReview/manualReviewCalving.py`)
```bash
cd ../manualReview
python manualReviewCalving.py                     # all events, in time order
python manualReviewCalving.py --order size        # largest first
python manualReviewCalving.py --min-area 1500     # only events at least this big
```
Each event shows the frames from just before to just after it, looping, from the
full-resolution images. Next to them are the before → after difference and a strip of the
whole front marking where the event is. Frames for the next events load in the background.

| Key | Action |
|---|---|
| `1` `2` `3` `4` `5` | waterline, ice fall, sheet collapse, stack topple, subaqueous |
| `x` | false positive |
| `X` | false positive, plus every unreviewed event at the same spot over the next 30 min (for repeating shadow edges) |
| `u` | unsure: comes back later |
| click / `c` | set / clear a refined location |
| `n` or space, `b`, `j` | next, back, jump to next unreviewed |
| `+` / `-`, `p` | zoom out / in, pause animation |
| `q` | save and quit |

A label saves immediately and moves to the next unreviewed event, so you can quit at any
time and resume later. Results go to `manualReview/output/events_reviewed.csv`: every
`events.csv` column plus `calving_style`, `refined_x`/`refined_y` (full-resolution
pixels), `review_method` (`manual`, or which event a cluster rejection came from) and
`reviewed_at`. Labels are matched to events by peak frame and position, so re-running
detection keeps them; labels for events that are no longer detected are written to
`events_reviewed_unmatched.csv`.

**Back up `events_reviewed.csv`:** it holds your manual work, and output folders are
excluded from git.

## Videos (`postprocess/`)
Both scripts read the raw images directly, label every frame with its UTC time from
`manifest.csv`, and use the detection alignment (if it has been run) to steady the camera.
Frames are piped straight into ffmpeg, so no temporary image files are written. Outputs
go to `postprocess/output/`. Code shared by both scripts is in `postprocess/videoTools.py`
(not run directly).

Options common to both: `--no-align` (don't steady the camera), `--out` (output file),
`--bitrate` (video quality; higher = bigger file), `--workers` (parallel processes).

### Complete record (`createTimelapseVideo.py`)
```bash
cd ../postprocess
python createTimelapseVideo.py                    # all usable images, 1080p, 25 fps
python createTimelapseVideo.py --fps 10 --title "Wahlenberg 2026"
python createTimelapseVideo.py --start 2026-07-30T02:00 --end 2026-07-30T03:00
```
Every usable image appears in capture order; damaged and blown-out frames are left out.
After each gap a note shows how long it was ("Gap: no images for 3 min 20 s"), so gaps
are visible rather than silently skipped. Writes `timelapse_complete.mp4`. The whole
Wahlenberg record (54,000 images) takes about 20 minutes to make; the video lasts
images ÷ fps (36 minutes at the default 25 fps, 90 minutes at `--fps 10`).
`--step N` uses every Nth image for a quick look; `--height` sets the size (default 1080).

### Calving events in high resolution (`createHighResCalvingMovie.py`)
```bash
python createHighResCalvingMovie.py                               # reviewed calving events
python createHighResCalvingMovie.py --styles sheet_collapse,stack_topple
python createHighResCalvingMovie.py --source detected --min-area 1500   # before reviewing
```
By default this uses events labelled as calving in `events_reviewed.csv`; false positives,
unsure and unreviewed events are left out. Each event gets a 1-second title card (event,
style, UTC time, size), then the images from 5 before to 10 after the change (never across
a gap) at 3456×2304, at 3 fps (`--fps` to change). A box marks the event, or the location
you clicked during review. Small events also get an enlarged full-resolution inset in the
top right.
Writes `calving_events_highres.mp4` and `calving_events_highres_index.csv` (where each
event starts in the video, in seconds). Use `--height 1080` or `--bitrate` for a smaller
file; at the default 40 Mbit/s the movie is about 5 MB per second of video.

## Legacy scripts
Superseded by the workflow above; kept for reference only.
- `preprocess/downscaleImages.sh` and `downscaleImagesOptimised.sh` downscale all images to
  1920×1080. Not needed.
- `preprocess/createTimestamps.py` and `createTimestamps2.py` make a timestamped 1080p
  timelapse video. Replaced by `postprocess/createTimelapseVideo.py`. **Their timestamps
  use a fixed −1 h correction, which is wrong for Wahlenbergbreen 2026 (the camera clock
  was UTC+2, so the correction is −2 h)**, and their videos stop at the first missing image.
- `autoDetect/autoDetectCalving.py` is the old frame-to-frame SSIM detector. It runs on that
  video, so it covered only the frames before the first missing image.

Outputs of these legacy scripts, safe to ignore: `preprocess/output/filelist.txt`,
`timestamps.txt`, `timestamps.ass`, `timelapse_with_timestamps.mp4`, `glacierMask.png`
(the old mask, converted to `glacierMask.json`), `preprocess/batch.lst`,
`autoDetect/calvingFrames/`, `autoDetect/output_autoDetect/` and
`manualReview/output_manualReview/`.
