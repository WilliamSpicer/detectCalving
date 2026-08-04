import os 
import cv2
import numpy as np

# =============================
# Define input and output paths 
# =============================
image_path = '../../downscaledImages/040000.jpg'  # reference frame
mask_out = './output/glacierMask.png'   # output mask

# =============================
# Initialisation and setup
# =============================
os.makedirs(os.path.dirname(mask_out), exist_ok=True)
image_orig = cv2.imread(image_path)
clone_orig = image_orig.copy()
points = []

zoom = 1.0
pan_x, pan_y = 0, 0  # top-left corner of view
pan_step = 20        # pixels to move per key
win_name = "Draw Glacier Mask (LMB: add, +: zoom in, -: zoom out, W/A/S/D: pan, R: reset, Q: quit)"
h_orig, w_orig = image_orig.shape[:2]

# =============================
# Define functions 
# =============================
def draw_view():
    global pan_x, pan_y
    view_w = int(w_orig / zoom)
    view_h = int(h_orig / zoom)
    pan_x = max(0, min(pan_x, w_orig - view_w))
    pan_y = max(0, min(pan_y, h_orig - view_h))

    view = image_orig[pan_y:pan_y + view_h, pan_x:pan_x + view_w]
    view_resized = cv2.resize(view, (w_orig, h_orig), interpolation=cv2.INTER_LINEAR)

    for p in points:
        x_view = int((p[0] - pan_x) * w_orig / view_w)
        y_view = int((p[1] - pan_y) * h_orig / view_h)
        cv2.circle(view_resized, (x_view, y_view), 5, (0, 0, 255), -1)

    if len(points) >= 3:
        pts = []
        for p in points:
            x_view = int((p[0] - pan_x) * w_orig / view_w)
            y_view = int((p[1] - pan_y) * h_orig / view_h)
            pts.append([x_view, y_view])
        cv2.polylines(view_resized, [np.array(pts)], isClosed=True, color=(0,255,0), thickness=2)

    return view_resized

def mouse_callback(event, x, y, flags, param):
    global points
    if event == cv2.EVENT_LBUTTONDOWN:
        view_w = int(w_orig / zoom)
        view_h = int(h_orig / zoom)
        img_x = int(x * view_w / w_orig + pan_x)
        img_y = int(y * view_h / h_orig + pan_y)
        points.append((img_x, img_y))

cv2.namedWindow(win_name)
cv2.setMouseCallback(win_name, mouse_callback)

# =============================
# Running script 
# =============================
while True:
    display = draw_view()
    cv2.imshow(win_name, display)
    key = cv2.waitKey(20) & 0xFF

    if key == ord('q'):
        break
    elif key == ord('r'):
        points = []
        pan_x, pan_y = 0, 0
        zoom = 1.0
        image_orig = clone_orig.copy()
    elif key == ord('+') or key == ord('='):
        zoom = min(zoom * 1.2, 10)
    elif key == ord('-'):
        zoom = max(zoom / 1.2, 1.0)
    elif key == ord('a'):  # pan left
        pan_x -= pan_step
    elif key == ord('d'):  # pan right
        pan_x += pan_step
    elif key == ord('w'):  # pan up
        pan_y -= pan_step
    elif key == ord('s'):  # pan down
        pan_y += pan_step

cv2.destroyAllWindows()

# Create and save mask
mask = np.zeros((h_orig, w_orig), dtype=np.uint8)
if len(points) >= 3:
    cv2.fillPoly(mask, [np.array(points)], 255)
    cv2.imwrite(mask_out, mask)
    print(f"Saved glacier mask as '{mask_out}'")
else:
    print("Mask not saved — need at least 3 points.")

