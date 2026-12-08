# Legacy scripts (do not use)

The first version of the workflow, superseded by the scripts in `preprocess/`,
`autoDetect/`, `manualReview/` and `postprocess/` (see `../readME.md`). Kept for reference
only, in subfolders named after the step they belonged to.

- `preprocess/downscaleImages.sh`, `downscaleImagesOptimised.sh`: downscale every image to
  1920×1080. No longer needed: the new scripts read the raw images directly.
- `preprocess/createTimestamps.py`, `createTimestamps2.py`: timestamped 1080p timelapse
  video. Replaced by `postprocess/createTimelapseVideo.py`. **Their timestamps subtract a
  fixed 1 h, which is wrong for both Wahlenbergbreen and Tunabreen 2026 (camera clocks were
  on UTC+2)**, and the video stops at the first missing image.
- `autoDetect/autoDetectCalving.py`: the old frame-to-frame SSIM detector, run on that
  video. Replaced by `autoDetect/detectCalvingEvents.py`. Its video output also asks for a
  hardware encoder that most computers do not have.

They locate their inputs relative to the folder they are run from, so they no longer run
as they are from here.
