# detectCalving
A Python-based toolkit for detecting calving events from a series of high resolution timelapse images.

This was created for analysing timelapse imagery from Borebreen, Svalbard (08-08-2025 to 14-08-2025) during a surge. 
Images where captured every 3s using a Canon 700D setup on the northern side of the fjord. 

## Features:
- Preprocessing (./preprocess)
	1) Run downscaleImages.sh to downscale original high resolution images
	2) Run createTimestamps.py to generate a timestamps and animation of all images
	3) Run createMask.py to manually define the glacier front for autoDetectCalving.py

- Automatic Calving Detection (./autoDetect)
	1) Run autoDetectCalving.py to generate frames where calving is flagged using SSIM threshold


- Manual Calving Review (./manualReview)
	1) Run manualReviewCalving.py to validate and classify (style and specific location) of calving events


- Postprocessing (./postprocess)
	1) Run createHighResCalvingMovie.py to generate a timelapse movie of reviewed calving events in original 4K



