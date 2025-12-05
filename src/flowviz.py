import cv2
import numpy as np
from preprocessing import to_gray, normalize_gray
from effects import flow_fluid   # uses numba + mps acceleration if available

# --- Optical flow parameters ---
resize_width = 800
pyr_scale = 0.5
levels = 3
winsize = 15
iterations = 2
poly_n = 7
poly_sigma = 1.2

# --- Motion threshold ---
motion_threshold = 3.0   # ignore small camera noise

print("🌊 Starting FlowViz — Fluid Emulsion (Fast, Low-Trail Mode)...")
print("Press 'q' to quit.")

# --- Initialize webcam ---
cap = cv2.VideoCapture(0)
ret, prev_frame = cap.read()
if not ret:
    print("❌ Cannot open webcam.")
    exit()

# --- Resize & preprocess first frame ---
prev_frame = cv2.resize(
    prev_frame,
    (resize_width, int(prev_frame.shape[0] * resize_width / prev_frame.shape[1]))
)
prev_gray = normalize_gray(to_gray(prev_frame))

# --- Black canvas for visual output ---
canvas = np.zeros_like(prev_frame)

# --- Display window ---
cv2.namedWindow("FlowViz 🌌 Fluid Emulsion", cv2.WINDOW_NORMAL)
cv2.resizeWindow("FlowViz 🌌 Fluid Emulsion", 1280, 720)

frame_id = 0

# --- Main loop ---
while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame_id += 1

    frame = cv2.resize(
        frame,
        (resize_width, int(frame.shape[0] * resize_width / frame.shape[1]))
    )
    gray = normalize_gray(to_gray(frame))

    # --- Compute optical flow every frame (or every 2 for more FPS) ---
    if frame_id % 1 == 0:
        flow = cv2.calcOpticalFlowFarneback(
            prev_gray, gray, None,
            pyr_scale, levels, winsize,
            iterations, poly_n, poly_sigma, 0
        )
    else:
        flow *= 0.98  # small decay for skipped frames

    # --- Magnitude for motion detection ---
    mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    mag[mag < motion_threshold] = 0
    flow[mag < motion_threshold] = 0

    # --- Generate fast fluid visualization ---
    output = flow_fluid(canvas, flow, mag,
                        diffusion=0.85,   # faster diffusion = less smearing
                        fade=0.94)        # faster fade = minimal trails

    # --- Show result ---
    cv2.imshow("FlowViz 🌌 Fluid Emulsion", output)

    # --- Controls ---
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break

    prev_gray = gray.copy()

# --- Cleanup ---
cap.release()
cv2.destroyAllWindows()
print("🛑 Stream closed.")
