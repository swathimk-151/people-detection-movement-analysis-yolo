import cv2
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
import numpy as np
import time

# -------------------------
# YOLO MODEL (Use your existing adaptive code here if needed)
# -------------------------
model = YOLO("yolov8n.pt")

# -------------------------
# DeepSORT Tracker
# -------------------------
tracker = DeepSort(max_age=30, n_init=3)

# -------------------------
# Video Capture
# -------------------------
cap = cv2.VideoCapture(0)

# Store previous positions to detect direction
prev_positions = {}

# Entry / Exit counters
enter_count = 0
exit_count = 0

# Virtual line (horizontal)
LINE_Y = 250  

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_resized = cv2.resize(frame, (640, 480))

    results = model(frame_resized, verbose=False)

    detections = []

    # -------------------------
    # Extract YOLO detections for DeepSORT
    # -------------------------
    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])

            # Only track PEOPLE (class 0)
            if cls == 0:
                x1, y1, x2, y2 = box.xyxy[0]
                w = x2 - x1
                h = y2 - y1

                detections.append(([x1, y1, w, h], conf, 'person'))

    # -------------------------
    # TRACK using DeepSORT
    # -------------------------
    tracks = tracker.update_tracks(detections, frame=frame_resized)

    # Draw the virtual line
    cv2.line(frame_resized, (0, LINE_Y), (640, LINE_Y), (255, 255, 0), 2)

    for track in tracks:
        if not track.is_confirmed():
            continue

        track_id = track.track_id
        x1, y1, x2, y2 = map(int, track.to_ltrb())

        # Draw bounding box + ID
        cv2.rectangle(frame_resized, (x1, y1), (x2, y2), (0, 255, 255), 2)
        cv2.putText(frame_resized, f"ID {track_id}", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

        # -------------------------
        # Movement / Direction Detection
        # -------------------------
        cx = int((x1 + x2) / 2)
        cy = int((y1 + y2) / 2)

        if track_id in prev_positions:
            prev_x, prev_y = prev_positions[track_id]

            # detect crossing
            if prev_y < LINE_Y and cy >= LINE_Y:
                enter_count += 1
                direction = "Entering"
            elif prev_y > LINE_Y and cy <= LINE_Y:
                exit_count += 1
                direction = "Exiting"
            else:
                direction = "Moving"

        else:
            direction = "Tracking"

        prev_positions[track_id] = (cx, cy)

        # Show direction
        cv2.putText(frame_resized, direction, (x1, y2 + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)

        # Draw center point
        cv2.circle(frame_resized, (cx, cy), 5, (0, 0, 255), -1)

    # -------------------------
    # Print entry-exit counts
    # -------------------------
    cv2.putText(frame_resized, f"Entered: {enter_count}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    cv2.putText(frame_resized, f"Exited: {exit_count}", (10, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,100,255), 2)

    cv2.imshow("YOLO + DeepSORT Movement Tracking", frame_resized)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
