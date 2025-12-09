import cv2
import numpy as np
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort

# -------------------------------
# 1. INITIAL SETUP
# -------------------------------

model = YOLO("yolov8n.pt")  # Use YOLOv8 nano for fast FPS

tracker = DeepSort(
    max_age=20,
    n_init=2,
    nms_max_overlap=0.5,
    max_cosine_distance=0.35,
    embedder="mobilenet",
)

# VIDEO CAPTURE (webcam)
cap = cv2.VideoCapture(0)

# HORIZONTAL LINE for Entry/Exit
line_y = 250

entered = 0
exited = 0
track_memory = {}  # store last positions of IDs

# Heatmap layer
heatmap = None


# -------------------------------
# 2. FUNCTION TO DRAW HEATMAP
# -------------------------------
def update_heatmap(frame, bbox):
    global heatmap

    if heatmap is None:
        heatmap = np.zeros((frame.shape[0], frame.shape[1]), dtype=np.float32)

    x1, y1, x2, y2 = bbox
    cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)

    cv2.circle(heatmap, (cx, cy), 20, 2, -1)  # add movement heat region


def overlay_heatmap(frame):
    heatmap_norm = cv2.normalize(heatmap, None, 0, 255, cv2.NORM_MINMAX)
    heatmap_color = cv2.applyColorMap(heatmap_norm.astype(np.uint8), cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(frame, 0.6, heatmap_color, 0.4, 0)
    return overlay


# -------------------------------
# 3. MAIN LOOP
# -------------------------------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, classes=[0])  # Detect only person class 0

    detections = []
    for r in results[0].boxes:
        x1, y1, x2, y2 = r.xyxy[0].cpu().numpy().astype(int)
        conf = float(r.conf[0])

        detections.append(([x1, y1, x2 - x1, y2 - y1], conf, "person"))

    tracks = tracker.update_tracks(detections, frame=frame)

    for track in tracks:
        if not track.is_confirmed():
            continue

        track_id = track.track_id
        x1, y1, w, h = track.to_ltrb()
        x1, y1, w, h = int(x1), int(y1), int(w), int(h)
        y2 = h

        # Add Heatmap
        update_heatmap(frame, (x1, y1, w, h))

        # Direction Detection Logic
        cy = (y1 + y2) // 2

        if track_id not in track_memory:
            track_memory[track_id] = cy
            continue

        previous_y = track_memory[track_id]

        # If moving downward → Enter
        if previous_y < line_y <= cy:
            entered += 1
            direction = "IN"
            color = (0, 255, 0)

        # If moving upward → Exit
        elif previous_y > line_y >= cy:
            exited += 1
            direction = "OUT"
            color = (0, 0, 255)

        else:
            direction = "-"
            color = (255, 255, 0)

        track_memory[track_id] = cy

        # Draw bounding box
        cv2.rectangle(frame, (x1, y1), (w, h), color, 2)
        cv2.putText(frame, f"ID {track_id} | {direction}", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    # Draw horizontal line
    cv2.line(frame, (0, line_y), (frame.shape[1], line_y), (255, 255, 255), 2)

    # Overlay heatmap
    if heatmap is not None:
        frame = overlay_heatmap(frame)

    # Display counts
    cv2.putText(frame, f"Entered: {entered}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 3)

    cv2.putText(frame, f"Exited: {exited}", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)

    cv2.imshow("People Detection + Direction + Heatmap", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
