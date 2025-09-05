import os
import cv2
import pandas as pd
import numpy as np

# =================================================================================
# Config
# =================================================================================
csv_path = "../autoDetect/output_autoDetect/calving_event_summary.csv"
frames_dir = "../autoDetect/calvingFrames"
save_folder = "./output_manualReview"
os.makedirs(save_folder, exist_ok=True)
output_csv = os.path.join(save_folder, "calving_event_summary_reviewed.csv")

# Number of frames to show before the calving event
frames_before = 1
loop_delay = 0.3  # seconds per frame

# =================================================================================
# Load Data (resume if reviewed file exists)
# =================================================================================
if os.path.exists(output_csv):
    print(f"Resuming from {output_csv}")
    df = pd.read_csv(output_csv)
else:
    print(f"Starting fresh from {csv_path}")
    df = pd.read_csv(csv_path)

# Ensure required columns exist and normalize types
if "calving_style" not in df.columns:
    df["calving_style"] = ""
else:
    # Normalize: NaN -> "" and coerce to string for consistent comparisons/display
    df["calving_style"] = df["calving_style"].fillna("").astype(str)

if "refined_x" not in df.columns:
    df["refined_x"] = pd.NA
if "refined_y" not in df.columns:
    df["refined_y"] = pd.NA

# =================================================================================
# Find where to resume (first unreviewed row)
# =================================================================================
unreviewed_mask = df["calving_style"].str.strip() == ""
unreviewed_positions = np.where(unreviewed_mask.to_numpy())[0]  # integer positions for iloc

if len(unreviewed_positions) > 0:
    current_idx = int(unreviewed_positions[0])
    print(f"Resuming at row {current_idx + 1} of {len(df)} (0-based index {current_idx})")
else:
    current_idx = len(df)
    print("All frames already reviewed ✅")

# =================================================================================
# Globals
# =================================================================================
refined_point = None
calving_styles = {
    "1": "waterline",
    "2": "ice_fall",
    "3": "sheet_collapse",
    "4": "stack_topple",
    "5": "subaqeous",
    "x": "false_positive"
}

def _get_safe(row, *candidates):
    """Return first non-missing string among candidate column names from a Series; else ''."""
    for c in candidates:
        if c in row.index and pd.notna(row[c]):
            return str(row[c])
    return ""

# =================================================================================
# Mouse Callback
# =================================================================================
def click_event(event, x, y, flags, param):
    global refined_point
    if event == cv2.EVENT_LBUTTONDOWN:
        refined_point = (x, y)
        print(f"Refined location set to: {refined_point}")

# =================================================================================
# Main Review Loop
# =================================================================================
cv2.namedWindow("Calving Event Reviewer")
cv2.setMouseCallback("Calving Event Reviewer", click_event)

print("\nControls: 1/2/3/4/5/x = classify • n = next • b = back • s = save • q = quit\n")

while True:
    if current_idx < 0:
        current_idx = 0
    if current_idx >= len(df):
        print("Reached end of events.")
        break

    row = df.iloc[current_idx]

    # Determine frames to loop (before event only)
    base_frame = int(row["frame"]) if "frame" in df.columns else 0
    frame_numbers = [max(0, base_frame - i) for i in reversed(range(frames_before + 1))]

    # Continuous loop of frames until a key press
    while True:
        for fn in frame_numbers:
            frame_file = f"frame_{fn:06d}.png"
            frame_path = os.path.join(frames_dir, frame_file)

            if not os.path.exists(frame_path):
                print(f"⚠ Missing frame: {frame_file}")
                continue

            img = cv2.imread(frame_path)

            # Overlay metadata (robust to missing columns)
            frame_text = _get_safe(row, "frame")
            time_text = _get_safe(row, "timestamp", "time", "image", "filename", "path")
            style_text = (row["calving_style"] if isinstance(row["calving_style"], str) else "")
            style_text = "" if style_text.strip().lower() in ("", "nan") else style_text

            cv2.putText(img, f"Frame: {frame_text}", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.putText(img, f"Time: {time_text}", (10, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(img, f"Style: {style_text}", (10, 75),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

            # ================================================================
            # Show exactly ONE marker: click > saved refined > SSIM
            # ================================================================
            if refined_point is not None:
                # Temporary clicked point (cyan outline)
                try:
                    cv2.circle(img, refined_point, 10, (255, 255, 0), 0, lineType=cv2.LINE_AA)
                except Exception:
                    pass

            elif pd.notna(row.get("refined_x")) and pd.notna(row.get("refined_y")):
                # Saved refined point (cyan outline) overrides SSIM
                try:
                    center = (int(row["refined_x"]), int(row["refined_y"]))
                    cv2.circle(img, center, 10, (255, 255, 0), 0, lineType=cv2.LINE_AA)
                except Exception:
                    pass

            else:
                # Only show SSIM if NO refined coordinates exist
                if ("ssim_x" in df.columns and "ssim_y" in df.columns and
                    pd.notna(row.get("ssim_x")) and pd.notna(row.get("ssim_y"))):
                    try:
                        cv2.circle(img, (int(row["ssim_x"]), int(row["ssim_y"])), 8, (0, 0, 255), 0)
                    except Exception:
                        pass


                
            cv2.imshow("Calving Event Reviewer", img)
            key = cv2.waitKey(int(loop_delay * 1000)) & 0xFF

            # Exit the loop if a key is pressed
            if key != 255:  # 255 means no key was pressed
                break
        else:
            continue  # continue outer while if inner for did not break
        break  # key pressed, break outer while

    # Handle key input after looped frames
    if key == ord('q'):  # quit
        break
    elif chr(key) in calving_styles:  # classification
        style = calving_styles[chr(key)]
        df.at[df.index[current_idx], "calving_style"] = style
        print(f"Row {current_idx} (frame {frame_text}) classified as {style}")
    elif key == ord('n'):  # next event
        if refined_point is not None:
            df.at[df.index[current_idx], "refined_x"] = refined_point[0]
            df.at[df.index[current_idx], "refined_y"] = refined_point[1]
            refined_point = None
        current_idx += 1
    elif key == ord('b'):  # previous event
        current_idx -= 1
    elif key == ord('s'):  # save progress
        df.to_csv(output_csv, index=False)
        print(f"Progress saved to {output_csv}")

# =================================================================================
# Save and Exit
# =================================================================================
df.to_csv(output_csv, index=False)
cv2.destroyAllWindows()
print(f"Review complete. Results saved to {output_csv}")
