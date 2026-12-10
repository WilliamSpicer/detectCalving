# detectCalving
A Python toolkit for detecting iceberg calving events in high-resolution, high-frequency
timelapse imagery (e.g. one image every 2–3 s).

It was first built for Borebreen, Svalbard (8–14 Aug 2025, during a surge), with a Canon 700D
on the northern side of the fjord taking an image every 3 s. It has since been developed for
high-frequency imagery (an image every 2–3 s) from Wahlenbergbreen (29 Jul – 1 Aug 2026;
Canon 700D, 85 mm prime lens) and Tunabreen (30 Jul – 2 Aug 2026; Canon 600D according
to EXIF, EF 50 mm f/1.8 STM).

### Where the raw images go
Keep the camera's original images in a folder named `raw-images` next to `detectCalving/`,
in the folder structure the camera created (e.g. `raw-images/100CANON/`, `101CANON/`, …).
Another location works too: set `raw_dir` in the deployment config.

### The deployment config (`deployment.yaml`)
Everything specific to one deployment lives in one file, `deployment.yaml`, rather than in
the scripts: site name, camera and lens, the camera clock's UTC offset (and the evidence for
it), the image scale, detection thresholds, where outputs go, the tide source for the
calving–tide analysis, and the credit line and logos of the timelapse video. Start from
`deployment.example.yaml`, which explains every setting.
```
Tunabreen-Camera/
  deployment.yaml        <- found automatically when it sits next to raw-images/
  raw-images/100CANON, 101CANON, ...
  processing/            <- outputs, if work_dir: processing
  detectCalving/         <- this code
```
Every script takes `--config FILE` to use another file, so one copy of the code can process
several deployments; `export DETECTCALVING_CONFIG=/path/to/deployment.yaml` does the same
for a whole terminal session. Command-line options override the file.

**Outputs.** With `work_dir` set, every step writes to `<work_dir>/<step>/`
(`preprocess/`, `autoDetect/`, `autoDetect/cache/`, `manualReview/`, `analysis/`,
`postprocess/`), so
the results stay with the images and not in the code folder. Without it, steps write to
`detectCalving/<step>/output/` as before. Below, `preprocess/` etc. mean these folders.
Without any config file the scripts use the old layout, but `buildManifest.py` then needs
`--utc-offset`.

**Computer load.** Reading and decoding thousands of images keeps every worker busy, and by
default the scripts use all CPU cores but two. Set `workers` in the config (e.g. `workers:
12`) to leave room for other work; `--workers N` overrides it for one run. To keep all
cores but give way to anything else, run a script as `nice -n 19 ionice -c 3 python ...`
(Linux). In the video scripts (`createHighResCalvingMovie.py`, `createTimelapseVideo.py`)
and `makeEventAnimations.py` each worker runs OpenCV on one thread, and the video encoder
(ffmpeg) uses `workers` threads (one per animation in `makeEventAnimations.py --format
mp4`), so these use about `workers` to twice `workers` cores in all.

`deployments/` keeps the settings of past deployments (Wahlenbergbreen 2026, with its
clock evidence): copy one next to its `raw-images/` as `deployment.yaml`.

## Setup
Requires Python 3.10+, plus two command-line tools: `exiftool` (capture times and exposure
settings) and `ffmpeg` (videos). The Python packages go in a virtual environment called
`detectCalving`.

Create the virtual environment in your home folder (`~/venvs/detectCalving`), not on the
external drive. The drive is formatted exFAT, which cannot hold the symbolic links a
virtual environment needs on Linux, and on macOS it would fill the environment with hidden
`._` files. One environment serves every deployment.

In the commands below, replace `/path/to/detectCalving` with where the code is, e.g.
`/Volumes/CrucialX10/Tunabreen/Tunabreen-Camera/detectCalving` (macOS) or
`/run/media/<user>/CrucialX10/Tunabreen/Tunabreen-Camera/detectCalving` (Linux).

### macOS
Install [Homebrew](https://brew.sh) if you do not have it, then:
```bash
brew install python exiftool ffmpeg
python3 -m venv ~/venvs/detectCalving
source ~/venvs/detectCalving/bin/activate
pip install -r /path/to/detectCalving/requirements.txt
```

macOS creates hidden `._` files on exFAT drives. They are ignored by git and by the
scripts. If git starts reporting `non-monotonic index` errors, run `dot_clean .` from
`detectCalving/`.

### Linux
**With administrator rights (sudo)**, on Debian/Ubuntu:
```bash
sudo apt install python3-venv libimage-exiftool-perl ffmpeg
python3 -m venv ~/venvs/detectCalving
source ~/venvs/detectCalving/bin/activate
pip install -r /path/to/detectCalving/requirements.txt
```
If `python3 -m venv` complains that `ensurepip` is not available, install the venv package
for your Python version, e.g. `sudo apt install python3.14-venv`.

**Without sudo**, use [uv](https://docs.astral.sh/uv/) for the environment (install it with
`curl -LsSf https://astral.sh/uv/install.sh | sh` if `uv --version` fails), and install
ExifTool into your home folder. ExifTool is a Perl program, and Perl is part of every
Linux system.
```bash
# Python environment
uv venv ~/venvs/detectCalving
source ~/venvs/detectCalving/bin/activate
uv pip install -r /path/to/detectCalving/requirements.txt

# ExifTool, in ~/.local (version number from exiftool.org, download from its official mirror)
mkdir -p ~/.local/opt ~/.local/bin && cd ~/.local/opt
V=$(curl -fsSL https://exiftool.org/ver.txt)
curl -fL -o exiftool.tar.gz "https://sourceforge.net/projects/exiftool/files/Image-ExifTool-$V.tar.gz/download"
tar xzf exiftool.tar.gz && rm exiftool.tar.gz
ln -sf ~/.local/opt/Image-ExifTool-$V/exiftool ~/.local/bin/exiftool
```
If `exiftool` is then not found, add `export PATH="$HOME/.local/bin:$PATH"` to `~/.bashrc`
and open a new terminal. If `ffmpeg` is missing and you cannot install it, ask your system
administrator: it is only needed for the videos.

### Every new terminal
Activate the environment before running the scripts:
```bash
source ~/venvs/detectCalving/bin/activate      # the prompt then shows (detectCalving)
```
To shorten this, add `alias detectCalving='source ~/venvs/detectCalving/bin/activate'` to
`~/.zshrc` (macOS) or `~/.bashrc` (Linux); then typing `detectCalving` activates it.
In VS Code, choose *Python: Select Interpreter* and pick `~/venvs/detectCalving/bin/python`.

Check that everything is in place:
```bash
python -c "import cv2, numpy, pandas, yaml, matplotlib; print('Python packages OK')"
exiftool -ver
ffmpeg -version | head -1
```

## Workflow for a new deployment
Four steps: build the manifest, draw the mask, detect events, review them. Then summarise
the calving (step 5, with the optional tide analysis) and, if wanted, make videos (see
*Videos* below). Each script finds its inputs through the deployment config, so it can be run from any folder; the commands below `cd` into each folder for
clarity. Every script lists its options with `--help`.

### 1. Build the image manifest (`preprocess/buildManifest.py`)
```bash
cd preprocess
python buildManifest.py
```
- The raw image folder and the clock settings come from the deployment config
  (`raw_dir`, `clock.utc_offset_h`, `clock.drift_s_per_day`). **The script stops if
  `clock.utc_offset_h` is not set**: establish it first (see *Camera clock and UTC* below).
  `--raw-dir`, `--utc-offset` and `--drift` override the config.
- The camera model and focal length in EXIF are checked against `camera` in the config,
  with a warning if they differ.
- Optional: `--full-decode` (fully decode every image as
  well; slower, more thorough), `--refresh-exif` (re-read capture times instead of using
  the cached `exif_raw.csv`), `--no-plot` (skip the figure), `--workers` (parallel processes).

This reads every image's capture time and exposure settings, converts times to UTC, checks
every file is a complete JPEG, and flags gaps, dropped frames, exposure changes and
blown-out frames. **Read `preprocess/manifest_report.txt` and look at `preprocess/coverage.png`
before going further**: they show how much of the deployment was actually recorded.

| Output (`preprocess/`) | What it is |
|---|---|
| `manifest.csv` | One row per raw image, keyed by `frame_id` (e.g. `101CANON/IMG_3815`): UTC time, interval, segment, flags, and `usable` |
| `manifest_report.txt` | Summary: time range, gaps, damaged files, exposure changes |
| `manifest_gaps.csv`, `manifest_segments.csv` | Each gap (with cause) and each continuous recording segment |
| `coverage.png` / `.pdf`, `coverage_hourly.csv` | Coverage figure, and hours actually observed per clock hour (made by `plotCoverage.py`; redraw on its own with `python plotCoverage.py`) |
| `manifest_meta.json` | Settings used (raw folder, UTC offset, camera, config file); read by the later steps |
| `exif_raw.csv` | Cached capture times and exposure settings, so re-runs skip exiftool |

#### Camera clock and UTC
Camera EXIF times are whatever the camera clock was set to; the camera's own time-zone
setting is not reliable. Establish the offset from an outside reference:
- a phone or GPS clock photographed with the camera, or phone photos of the setup (phones
  store their UTC offset);
- field notes of when the camera started;
- if needed, the sun: under midnight sun, shadow directions show local solar time.

Write the offset, and the evidence for it, in the `clock` section of the deployment config.
For Wahlenbergbreen 2026 the camera clock was on Svalbard summer time (UTC+2), established from
phone setup photos and field notes (recorded in `deployments/wahlenbergbreen-2026.yaml`). Set
`clock.drift_s_per_day` if a second reference shows the clock drifted; drift is zero at
`clock.drift_ref_camera_time` (default: the first image).

**Check the offset separately for every camera and deployment.** The Tunabreen camera
(Canon 600D) was checked separately and was also on UTC+2: a phone photo (GMT+02:00) shows it
running at 15:31 as the team left, 7 min after the timelapse started at camera time 15:23:59
(evidence in Tunabreen's `deployment.yaml`).

#### Image scale (areas in m²)
Detected areas are measured in image pixels. A pixel covers more ice the further away the
front is and the shorter the lens, so pixel thresholds do not carry over between
deployments: with the 50 mm lens at Tunabreen, 800 px is about 2.9× the area of ice that
800 px is with the 85 mm lens at Wahlenbergbreen, at the same distance. Set the scale in the
`scale` section of the config: either `m_per_px`, or `distance_to_front_m`, from which
m per px = distance × `camera.pixel_pitch_um` / `camera.focal_length_mm` (0.17 m at 2 km with a
50 mm lens on these cameras). For a front seen at an angle, give the distance at several
points along it, as `[[x_px, metres], ...]`; it is interpolated across the image. Areas
then also appear in m² (`peak_area_m2` in `events.csv`), and `detection.min_area_m2` (or
`--min-area-m2`) sets the threshold in m², which is comparable between sites. The
conversion assumes the face is roughly square-on to the camera.

### 2. Draw the glacier-front mask (`preprocess/createMask.py`)
```bash
python createMask.py                              # draw on a default frame
python createMask.py --frame 101CANON/IMG_0500    # or choose the frame
```
Click around the calving face; `U` undoes a point, `+`/`-` zoom, `W/A/S/D` pan, `R` resets,
`Enter` or `Q` saves, `Esc` quits without saving.
Keep the lower edge on the waterline: water in the mask lets drifting ice trigger false
detections. Check `preprocess/glacierMask_preview.jpg`.

The mask is saved as a polygon in full-resolution pixels (`preprocess/glacierMask.json`).
An old 1920×1080 mask PNG can be converted instead of redrawn:
`python createMask.py --from-legacy output/glacierMask.png --frame <frame it was drawn on>`.

#### Optional: stable-ground mask
```bash
python createMask.py --stable
```
If mountains, rock or land are in view, outline them: detection then steadies the camera on
ground that never moves, rather than on the ice front, which itself changes during calving.
The tool opens the glacier mask's reference frame (both masks must use the same frame) and
shows the ice-front mask in red. Draw one or more areas: click the outline of an area, press
`N` to start the next, `Enter` or `Q` to save. Include some sky along skylines (the sharp
edges are what alignment uses), and leave out glacier ice, water, snow patches that may
melt, and clouds. Check `preprocess/stableMask_preview.jpg`; a warning is printed if an area
overlaps the ice front.

On the busy Tunabreen test half hour, aligning on stable ground removed 5 of the 6 false
detections at a 5 m² threshold (including all three from one frame where the camera
shook) and kept all 7 calving events.

Where no stable ground is in view, skip this step: detection then aligns on the ice front
and the strip above it. `detection.align_region` in the deployment config (or
`--align-region`) chooses: `auto` (default; stable ground if `stableMask.json` exists),
`stable` (stop if it is missing) or `front` (ignore it). Changing the alignment rebuilds the
cache.

### 3. Detect calving events (`autoDetect/detectCalvingEvents.py`)
```bash
cd ../autoDetect
python detectCalvingEvents.py
```
- **Pass 1** reads each usable raw image once at 1/4 resolution, aligns it to the mask's
  reference frame (removing camera shake and slow drift), and caches the ice-front crop
  in `cache/`. Alignment uses the stable-ground mask if there is one, otherwise the ice
  front and the strip above it, and compares edge images rather than brightness, so it
  stays reliable when the sun is low. This takes about 12 min for 54,000 images; an interrupted run
  resumes where it stopped.
- **Pass 2** compares, for every frame, the median of the 3 frames before with the median of
  the 3 frames from that point on. It never compares across a gap. Brightness is normalised
  so exposure steps and cloud shadows cancel. Changes that persist (ice lost, a new face)
  are kept; one-frame noise (birds, waves) is not. Every changed area above the size
  threshold is kept, not only the largest one in each frame, so two calving events at
  different places at the same time are both recorded.
- Changed areas close in time are grouped into **events** when they are near the centre
  of the event's largest area (400 px) or near the event's outline so far (100 px). The
  outline keeps a large collapse, its falling debris and its spreading spray together as
  one event, while changes elsewhere on the front stay separate. A preview image is
  written for each event. With the cache in place, a whole run takes about 2 minutes.

| Output (`autoDetect/`) | What it is |
|---|---|
| `events.csv` | One row per event: UTC start/peak/end, before/after frames, changed area (full-resolution pixels, and m² if the scale is set; summed over the event's separate areas in its peak frame, `peak_n_areas`) and position |
| `event_previews/event_NNNN.jpg` | Before / after / difference image of each event, cropped from the full-resolution files |
| `events_hourly.csv` | Events per clock hour, hours observed, and **events per observed hour** |
| `frame_scores.csv` | Score (largest changed area) of every frame and how many areas were flagged, for tuning |
| `detection_meta.json` | Settings used for the run |

**Watch the events** with `python makeEventAnimations.py`: a short looping animation per
event, from a few frames before the change to a few after, cropped from the full-resolution
images and steadied (left), next to the change since the first frame (right; change on the
water is dimmed). Falling ice, a collapsing face or a plume is easy to tell from a moving
shadow edge or drifting brash ice. Open `autoDetect/event_animations/index.html` in a web
browser to scroll through all events with their preview images. Files are animated WebP
(about 0.7 MB each; also open in VS Code); `--format gif` or `--format mp4` for other
players, `--events 3,7` or `--min-area-m2 20` to make only some. The review tool
(step 4) shows the same frames, looping, while you label.

**Check the alignment** after a run with `python checkAlignment.py`. It writes, to
`autoDetect/alignment_check/`: a plot of the camera shift over the record
(`alignment_shifts.png`: slow drift is normal, sudden jumps mean the camera was knocked, red
marks are frames that could not be aligned), and before/after close-ups for a few frames
(`alignment_examples.jpg`: edges of the frame in cyan and of the reference frame in red,
white where they agree; aligned close-ups should be white). `--frames 108CANON/IMG_6371,...`
shows chosen frames, e.g. ones behind a suspicious event.

Try it on a short period first:
`python detectCalvingEvents.py --start 2026-07-29T12:00 --end 2026-07-29T14:00`.

Other options: `--no-previews` (skip the preview images), `--rebuild-cache` (re-read all
images), `--workers` (parallel processes), `--out-dir` and `--cache-dir` (e.g. to keep the
cache on a faster disk). The thresholds below default to the `detection` section of the
deployment config.

**Tuning.** Look through the previews, then re-run; only pass 2 is repeated, so this takes
about 2 minutes.
- `--min-area` (default 800 full-resolution px), or `--min-area-m2` once the scale is set,
  is the main control. Lower it to catch
  smaller ice falls (more false positives); raise it to keep only larger events. The pixel
  values below are for Wahlenbergbreen's 85 mm lens (see *Image scale*). On
  Wahlenberg (178 events at the default), events above ~1,500 px were consistently real
  calving. Smaller ones mix real ice falls with two kinds of false positive:
  - brash ice drifting at the waterline;
  - shadow edges moving across the face when the sun is low (around 01:00–04:00 UTC in
    late July). These repeat at the same spot every minute or two, so a run of small
    events at one position is a warning sign.
- `--k-sigma` (default 5) sets how far above a frame's noise level a pixel must change.
- Other settings (mask edge shrink, merge distances, window sizes) are constants at the top
  of the script.

Delete the `autoDetect/cache/` folder (about 20 GB for 54,000 images) when you have finished with a
deployment. The cache is rebuilt automatically if the manifest or mask changes.

### 4. Review and classify events (`manualReview/manualReviewCalving.py`)
```bash
cd ../manualReview
python manualReviewCalving.py                     # all events, in time order
python manualReviewCalving.py --order size        # largest first
python manualReviewCalving.py --min-area 1500     # only events at least this big (px)
python manualReviewCalving.py --min-area-m2 50    # ... or in m² (needs the scale)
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
| click | set a refined location (saved with the next label) |
| `f` | set the displayed frame as the event's frame (saved with the next label) |
| `c` | clear the refined location and frame |
| `n` or space, `b`, `j` | next, back, jump to next unreviewed |
| `+` / `-`, `p` | zoom out / in, pause animation (on the frame being shown) |
| `[` / `]` | step one frame back / forward (pauses) |
| `a` then `1`–`5` | add an extra calving event of that style at the displayed frame (and clicked location) |
| `d` | delete the last extra event added to this event |
| `q` | save and quit |

**Several calving events in one window.** A detected event can contain more than one
calving event, e.g. a sheet collapse followed 3 s later by a subaqueous event. Label the
main one as usual. For each other one: pause (`p`), step with `[` `]` to the frame where
it happens, click where it is, then press `a` and its style (`1`–`5`). You stay on the same
event, so you can add several, then label the main event. Extras are listed in purple under
the header, marked with a diamond, and saved in `manualReview/events_reviewed_extra.csv`
(style, frame, UTC time, position and the detected event they belong to). They stay
linked to their event when detection is re-run, and are included in the session backups.
For the main event, `f` records its exact frame (`refined_frame_id`, `refined_t_utc`).
The window shows up to 30 frames of each event, so in all but the longest events every
frame can be stepped through.

A label saves immediately and moves to the next unreviewed event, so you can quit at any
time and resume later. Results go to `manualReview/events_reviewed.csv`: every
`events.csv` column plus `calving_style`, `refined_x`/`refined_y` (full-resolution
pixels), `review_method` (`manual`, or which event a cluster rejection came from) and
`reviewed_at` and `labelled_as` (the event the label was given to).

**Re-running detection keeps your labels** (for a longer period, or with new settings).
When the review tool starts it:
1. copies `events_reviewed.csv` and `events_reviewed_unmatched.csv` to
   `manualReview/backups/`, with the date and time in the name (the 30 most recent are
   kept);
2. gives each label back to its event, matched by peak frame and position;
3. gives a label whose event changed slightly (a different threshold can move its peak
   frame or centre, or merge it with a neighbour) to the new event that overlaps it in time
   (±6 s) and lies within 150 px or overlaps its box. These are marked `carried over from
   <original event>` in `review_method`; `python manualReviewCalving.py --recheck` shows
   only those, to confirm them (labelling one again removes the mark);
4. keeps labels whose event is no longer detected in `events_reviewed_unmatched.csv`.
   Nothing is removed from that file until its event is detected again: each session
   tries those labels again, so they come back if you return to the earlier settings.

It prints what it did, e.g. `Labels: 198 matched exactly, 3 carried over ..., 1 not
matched`. Events new in the longer run (or newly above the threshold) are unreviewed:
`j` jumps to them.

**Still keep your own backup of `events_reviewed.csv`** somewhere outside the processing
folder: it holds your manual work, and output folders are excluded from git.

### 5. Calving catalogue and summary (`analysis/summariseCalving.py`)
```bash
cd ../analysis
python summariseCalving.py
python summariseCalving.py --min-area-m2 20     # only detected events at least this big
python summariseCalving.py --map-frames 61      # more frames in the map's median background
python summariseCalving.py --rebuild-background # remake the median background
python summariseCalving.py --full-frame         # map on the whole image, not just the front
python summariseCalving.py --no-map             # skip the map (it reads raw images)
```
Combines every documented calving event into one catalogue: detected events labelled as
calving (at the frame set with `f` during review, else the detected peak; at the clicked
location, else the detected centre) and the extra events added during review (at their own
frame and location). False positives, unsure and unreviewed events are left out. Rates use
only **fully reviewed hours** (every detected event in the hour labelled) and divide by the
hours actually observed, so a partly reviewed record or gaps in the images do not lower
them. Run it again whenever you have reviewed more.

| Output (`analysis/`) | What it is |
|---|---|
| `calving_catalogue.csv` | One row per calving event: style, UTC time, source (detected or extra), detected event, position, area (detected events only), number of calving events in the same window |
| `calving_hourly.csv` | Per clock hour: hours observed, events detected and not yet reviewed, whether fully reviewed, calving events by style, rate per observed hour |
| `calving_summary.txt` | Counts by style, review progress, rates per observed hour |
| `calving_rate.png` | Calving events per observed hour by style over time; hours not fully reviewed shaded grey |
| `calving_sizes.png` | Number of detected events at least a given area (m²), by style |
| `calving_positions.png` | Where along the front (image column) the events are, by style |
| `calving_map.png` | Every calving event as a dot coloured by style, on a median image of the ice front |
| `median_background.jpg` | The map background: median of 31 frames (`--map-frames`) spread evenly over the detection period, each aligned with the detection shifts, at half resolution. Made once and reused while the same frames are picked (`median_background.json` lists them) |

Extra events have no area of their own: the area of their detected event covers every
calving event in the window (`events_in_window` > 1).

#### Calving and the tide (`analysis/calvingTide.py`)
```bash
python calvingTide.py                          # tide source from the config (default how)
python calvingTide.py --tide-source prediction # Kartverket prediction at tide.lat, tide.lon
python calvingTide.py --tide-csv my_tide.csv   # your own tide (columns t_utc, tide_m)
```
Uses the same calving events and counting rules as `summariseCalving.py` (fully reviewed
hours only, divided by the time observed) and a tide series every 10 min, relative to mean
sea level, set in the deployment config's `tide:` section:
- `how`: observed water level at Ny-Ålesund (Kartverket tide API), × 1.13 and 17 min
  earlier, as How et al. (2019) for Tempelfjorden (`how_factor`, `how_lag_min`).
- `prediction`: Kartverket's tide prediction at `tide.lat`, `tide.lon`.
- `csv`: your own file.

Downloaded tide is saved (`tide_how.csv` or `tide_prediction.csv`) and reused. The download
needs internet access and sends only the station or site coordinates and the dates.

| Output (`analysis/`) | What it is |
|---|---|
| `calving_tide_timeseries.png` | Tide (top, ▼ high water) and calving events per observed hour by style (bottom), on one time axis |
| `calving_vs_tide.png` | Calving rate of each style at high tide and at low tide (high tide: nearer in time to high water than to low water) |
| `calving_vs_tide.csv` | Hours observed, calving events and rate, by style, at high and low tide |
| `calving_tide_events.csv` | The calving catalogue with the tide, hours from high water and tide stage (high or low) at each event |

This is for a general look at the data. Calving comes in bursts, and with a few days of
record one burst can make a tide stage look busy: check the time-series figure to see
whether a pattern repeats over several tidal cycles.

## Videos (`postprocess/`)
Both scripts read the raw images directly, label every frame with its UTC time from
`manifest.csv`, and use the detection alignment (if it has been run) to steady the camera.
Frames are piped straight into ffmpeg, so no temporary image files are written. Outputs
go to `postprocess/`. Code shared by both scripts is in `postprocess/videoTools.py`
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
are visible rather than silently skipped. Writes `timelapse_complete.mp4`, or with
`--start`/`--end` a name with their UTC times, e.g. `timelapse_20260730T1330_20260731T1200.mp4`
(`timelapse_from_...` / `timelapse_to_...` if only one is given; `--out` overrides). The whole
Wahlenberg record (54,000 images) takes about 20 minutes to make; the video lasts
images ÷ fps (36 minutes at the default 25 fps, 90 minutes at `--fps 10`).
`--step N` uses every Nth image for a quick look; `--height` sets the size (default 1080).
The video is 16:9 (1920 × 1080) by default, so it fills a normal screen without black bars:
the camera's 3:2 image is cropped to fit (84% of its height kept), mostly from the sky.
`--crop-position` sets where the crop window sits (0 = keep the top of the image, 1 = keep
the bottom; default 0.7), and `--aspect native` keeps the whole image (1620 × 1080, shown
with black bars on a 16:9 screen); other shapes work too, e.g. `--aspect 4:3`.
Under the UTC time each frame shows the `credit` text from the deployment config (e.g.
who made the video); `--credit "..."` changes it for one run, `--credit ""` leaves it out.
Image files listed in `logos` (PNG with a transparent background is best) are shown side by
side in the bottom-right corner, `logo_height_px` high in a 1080-px video (or each at its
own height: `- {file: logos/uni.png, height_px: 150}`), on a white panel
(`logo_panel: false` to leave it out); `--no-logos` leaves them out for one run. Paths are
relative to `deployment.yaml` (e.g. `logos/...` for a `logos/` folder next to it; no
leading `/`), or absolute. The logos are placed by what is visible in them, not by the
edges of their files (which may hold empty margin): their bottom is level with the bottom
of the credit box, and their right edge is as far from the side as the text on the left.
Some logo files include clear space around the logo; give those a larger `height_px` so
the logos look the same size.

### Calving events in high resolution (`createHighResCalvingMovie.py`)
```bash
python createHighResCalvingMovie.py                               # reviewed calving events
python createHighResCalvingMovie.py --styles sheet_collapse,stack_topple
python createHighResCalvingMovie.py --source detected --min-area 1500   # before reviewing
```
By default this uses events labelled as calving in `events_reviewed.csv`; false positives,
unsure and unreviewed events are left out. Extra calving events added during review are
shown in their event's window: listed in the title (e.g. "sheet collapse + subaqueous") and
marked with a labelled purple diamond from the frame where they happen. `--styles` picks a
window if its main label or any of its extras matches, so a window labelled false positive
that contains an extra calving event is included. Each event gets a 1-second title card (event,
style, UTC time, size), then the images from 5 before to 10 after the change (never across
a gap) at 3456×2304, at 3 fps (`--fps` to change). A box marks the event, or the location
you clicked during review. Small events also get an enlarged full-resolution inset in the
top right.
Writes `calving_events_highres.mp4` and `calving_events_highres_index.csv` (one row per
calving event, main and extra: where its window starts and when it happens in the video, in
seconds). With `--styles`, the styles are added to both names
(e.g. `calving_events_highres_sheet_collapse_stack_topple.mp4`), so movies of different
styles do not overwrite each other; `--out` sets a name of your own. Use `--height 1080` or `--bitrate` for a smaller
file; at the default 40 Mbit/s the movie is about 5 MB per second of video.

## Legacy scripts (`legacy/`)
The first version of the workflow is kept in `legacy/` for reference only; see
`legacy/README.md`. Do not use it: its timestamps subtract a fixed 1 h, which is wrong for
both 2026 deployments (camera clocks on UTC+2), and its videos and detections stop at the
first missing image.
- `legacy/preprocess/downscaleImages.sh`, `downscaleImagesOptimised.sh`: downscale all
  images to 1920×1080. Not needed.
- `legacy/preprocess/createTimestamps.py`, `createTimestamps2.py`: timestamped 1080p
  timelapse video. Replaced by `postprocess/createTimelapseVideo.py`.
- `legacy/autoDetect/autoDetectCalving.py`: the old frame-to-frame SSIM detector, run on
  that video. Replaced by `autoDetect/detectCalvingEvents.py`.

Outputs of these legacy scripts, safe to ignore: `preprocess/output/filelist.txt`,
`timestamps.txt`, `timestamps.ass`, `timelapse_with_timestamps.mp4`, `glacierMask.png`
(the old mask, converted to `glacierMask.json`), `preprocess/batch.lst`,
`autoDetect/calvingFrames/`, `autoDetect/output_autoDetect/` and
`manualReview/output_manualReview/`.
