import os
import cv2
import re
import numpy as np
import pandas as pd
from skimage.metrics import structural_similarity as ssim

# =================================================================================
# Config
# =================================================================================
video_path = "../preprocess/output/full_timelapse_with_timestamps.mp4"
mask_path = '../preprocess/output/glacierMask.png'
save_folder = "./calvingFrames"
os.makedirs(save_folder, exist_ok=True)

# Directory to save CSV and MP4 (CalvingEvents and SSIM)
output_dir = "./output_autoDetect"
os.makedirs(output_dir, exist_ok=True)

resize_factor = 1.0
ssim_threshold = 200
bbox_buffer = 100
display_delay = 2  # ms
output_fps_ssim = 10.0              # 10.0
output_fps_calving_frames = 5.0    # 2.5

# =================================================================================
# Load file lists and original image metadata 
# =================================================================================
with open("../preprocess/output/filelist_clean.txt") as f:
    original_files = [line.strip() for line in f]

with open("../preprocess/output/timestamps.txt") as f:
    timestamps = [line.strip() for line in f]

# =================================================================================
# Setup
# =================================================================================
# Load mask
mask = None
mask_bbox = None
if mask_path:
    m = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if m is not None:
        mask = (m > 0).astype(np.uint8)
        ys, xs = np.where(mask > 0)
        y_min, y_max = np.min(ys), np.max(ys)
        x_min, x_max = np.min(xs), np.max(xs)
        mask_bbox = (x_min, y_min, x_max, y_max)
        print("Mask loaded. Bounding box:", mask_bbox)
    else:
        print("⚠ No mask found, continuing without mask.")

# Open video
cap = cv2.VideoCapture(video_path)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
fps = cap.get(cv2.CAP_PROP_FPS)
print(f"Video opened: {total_frames} frames, {fps} FPS")

# =================================================================================
# Helper functions
# =================================================================================
def compute_ssim_map(gray, prev_gray):
    if prev_gray is None:
        return None
    _, ssim_map = ssim(prev_gray, gray, full=True)
    diff = (1.0 - ssim_map) * 255
    return diff.astype(np.uint8)

# =================================================================================
# Processing loop
# =================================================================================
prev_gray_crop = None
prev_frame = None
frame_stats = []

ssim_writer = None
frame_idx = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Resize if needed
    if resize_factor != 1.0:
        frame = cv2.resize(frame, (0,0), fx=resize_factor, fy=resize_factor)

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Apply mask and crop
    if mask is not None and mask.shape == gray.shape:
        gray_masked = gray * mask
        frame_disp = cv2.bitwise_and(frame, frame, mask=mask.astype(np.uint8))

        x_min, y_min, x_max, y_max = mask_bbox
        x_min = max(0, x_min - bbox_buffer)
        y_min = max(0, y_min - bbox_buffer)
        x_max = min(gray.shape[1]-1, x_max + bbox_buffer)
        y_max = min(gray.shape[0]-1, y_max + bbox_buffer)

        gray_crop = gray_masked[y_min:y_max+1, x_min:x_max+1]
        frame_crop = frame_disp[y_min:y_max+1, x_min:x_max+1]
    else:
        gray_crop = gray
        frame_crop = frame
        x_min, y_min = 0, 0  # for later offset

    # Compute SSIM
    ssim_map = compute_ssim_map(gray_crop, prev_gray_crop)

    # Save SSIM stats if threshold passed
    if ssim_map is not None and ssim_map.max() > ssim_threshold:
        # Find max SSIM location
        y_max_pixel, x_max_pixel = np.unravel_index(np.argmax(ssim_map), ssim_map.shape)
        x_max_global = int(x_max_pixel + x_min)
        y_max_global = int(y_max_pixel + y_min)

        stats = {
            "frame": frame_idx,
            "ssim_max": ssim_map.max(),
            "ssim_mean": ssim_map.mean(),
            "ssim_min": ssim_map.min(),
            "ssim_std": ssim_map.std(),
            "original_filepath": original_files[frame_idx] if frame_idx < len(original_files) else "",
            "timestamp": timestamps[frame_idx] if frame_idx < len(timestamps) else "",
            "x_max": x_max_global,
            "y_max": y_max_global
        }
        frame_stats.append(stats)

        # Save calving frames with marker
        frame_png = os.path.join(save_folder, f"frame_{frame_idx:06d}.png")
        frame_marked = frame.copy()
        cv2.circle(frame_marked, (x_max_global, y_max_global), 25, (0,0,255), 2)
        cv2.imwrite(frame_png, frame_marked)

        if prev_frame is not None:
            prev_png = os.path.join(save_folder, f"frame_{frame_idx-1:06d}.png")
            prev_frame_marked = prev_frame.copy()
            cv2.circle(prev_frame_marked, (x_max_global, y_max_global), 25, (0,0,255), 2)
            cv2.imwrite(prev_png, prev_frame_marked)

    # Overlay SSIM for animation
    if ssim_map is not None:
        color_map = cv2.applyColorMap(ssim_map, cv2.COLORMAP_JET)
        disp = cv2.addWeighted(frame_crop, 0.6, color_map, 0.4, 0)
        # Optional: overlay max SSIM marker
        if ssim_map.max() > ssim_threshold:
            cv2.circle(disp, (x_max_pixel, y_max_pixel), 25, (0,0,255), 2)
    else:
        disp = frame_crop

    cv2.putText(disp, f"Frame {frame_idx}/{total_frames}", (10,25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)

    # Initialize SSIM writer dynamically
    if ssim_writer is None:
        h_s, w_s = disp.shape[:2]
        ssim_writer = cv2.VideoWriter(
            os.path.join(output_dir, 'calving_ssim.mp4'),
            cv2.VideoWriter_fourcc(*'avc1'),
            output_fps_ssim, (w_s, h_s)
        )

    ssim_writer.write(disp)

    # Display (optional)
    cv2.imshow("SSIM Detection", disp)
    cv2.waitKey(display_delay)

    prev_gray_crop = gray_crop.copy()
    prev_frame = frame.copy()
    frame_idx += 1

# =================================================================================
# Save animation of ONLY calving events
# =================================================================================
frame_files = [f for f in os.listdir(save_folder) if f.endswith(".png")]

def extract_frame_number(filename):
    match = re.search(r'(\d+)', filename)
    return int(match.group(1)) if match else -1

frame_files.sort(key=extract_frame_number)

if not frame_files:
    print("No calving frames found!")
else:
    first_frame = cv2.imread(os.path.join(save_folder, frame_files[0]))
    h, w = first_frame.shape[:2]

    output_path = os.path.join(output_dir, "calving_events_only.mp4")
    fourcc = cv2.VideoWriter_fourcc(*'avc1')
    writer = cv2.VideoWriter(output_path, fourcc, output_fps_calving_frames, (w, h))

    for f in frame_files:
        frame = cv2.imread(os.path.join(save_folder, f))
        writer.write(frame)

    writer.release()
    print(f"Animation of calving frames saved to '{output_path}'")

# =================================================================================
# Save CSV and release
# =================================================================================
df = pd.DataFrame(frame_stats)
csv_path = os.path.join(output_dir, "calving_event_summary.csv")
df.to_csv(csv_path, index=False)
print(f"CSV saved as '{csv_path}'")

if ssim_writer is not None:
    ssim_writer.release()
cap.release()
cv2.destroyAllWindows()
print(f"SSIM animation saved in '{os.path.join(output_dir, 'ssim_animation.mp4')}'")
