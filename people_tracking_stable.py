import cv2
import numpy as np
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort

# -----------------------------
# PARAMETERS
# -----------------------------
VIDEO_SOURCE = 0
LINE_Y = 250
MIN_BOX_AREA = 2000
STABILITY_FRAMES = 4
COUNT_COOLDOWN = 12

# -----------------------------
# MODELS
# -----------------------------
model = YOLO("yolov8n.pt")
tracker = DeepSort(max_age=25)

# -----------------------------
# VARIABLES
# -----------------------------
entered = 0
exited = 0
track_history = {}
cooldown_tracker = {}

# Heatmap
heatmap = np.zeros((480, 640), dtype=np.float32)

# -----------------------------
# START VIDEO
# -----------------------------
cap = cv2.VideoCapture(VIDEO_SOURCE)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (640, 480))
    results = model(frame, verbose=False)

    detections = []

    # -----------------------------
    # EXTRACT PERSON DETECTIONS
    # -----------------------------
    for r in results[0].boxes:
        cls = int(r.cls[0])
        if cls != 0:  
            continue

        x1, y1, x2, y2 = map(int, r.xyxy[0])
        area = (x2 - x1) * (y2 - y1)

        if area < MIN_BOX_AREA:
            continue

        detections.append(([x1, y1, x2, y2], r.conf[0].item(), "person"))

    # -----------------------------
    # TRACK PEOPLE
    # -----------------------------
    tracks = tracker.update_tracks(detections, frame=frame)

    for track in tracks:
        if not track.is_confirmed():
            continue

        track_id = track.track_id
        x1, y1, x2, y2 = track.to_ltrb()
        cx = int((x1 + x2) / 2)
        cy = int((y1 + y2) / 2)

        # Store movement history
        if track_id not in track_history:
            track_history[track_id] = []
        track_history[track_id].append(cy)

        # Stabilize movement: use last N frames
        if len(track_history[track_id]) < STABILITY_FRAMES:
            continue

        last_positions = track_history[track_id][-STABILITY_FRAMES:]

        # Add to heatmap
        heatmap[cy-5:cy+5, cx-5:cx+5] += 2.0

        # Cooldown checking
        if track_id in cooldown_tracker and cooldown_tracker[track_id] > 0:
            cooldown_tracker[track_id] -= 1
            continue

        # -----------------------------
        # DIRECTION CHECK
        # -----------------------------
        if last_positions[0] < LINE_Y and last_positions[-1] > LINE_Y:
            entered += 1
            cooldown_tracker[track_id] = COUNT_COOLDOWN

        elif last_positions[0] > LINE_Y and last_positions[-1] < LINE_Y:
            exited += 1
            cooldown_tracker[track_id] = COUNT_COOLDOWN

        # -----------------------------
        # DRAW BOX + ID
        # -----------------------------
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
        cv2.putText(frame, f"ID {track_id}", (int(x1), int(y1)-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    # -----------------------------
    # DRAW LINE
    # -----------------------------
    cv2.line(frame, (0, LINE_Y), (640, LINE_Y), (255, 255, 255), 2)

    # -----------------------------
    # HEATMAP OVERLAY
    # -----------------------------
    heatmap_blur = cv2.GaussianBlur(heatmap, (45, 45), 0)
    heatmap_norm = cv2.normalize(heatmap_blur, None, 0, 255, cv2.NORM_MINMAX)
    heatmap_color = cv2.applyColorMap(heatmap_norm.astype(np.uint8), cv2.COLORMAP_JET)

    overlay = cv2.addWeighted(frame, 0.6, heatmap_color, 0.4, 0)

    # -----------------------------
    # COUNTERS ON SCREEN
    # -----------------------------
    cv2.putText(overlay, f"Entered: {entered}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)

    cv2.putText(overlay, f"Exited: {exited}", (20, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

    # -----------------------------
    # SHOW FINAL OUTPUT
    # -----------------------------
    cv2.imshow("People Detection + Direction + Heatmap (Stable)", overlay)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
