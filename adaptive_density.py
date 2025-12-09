import cv2
from ultralytics import YOLO
from collections import deque
import time
VIDEO_SOURCE = 0                 
LIGHT_MODEL_PATH = "yolov8n.pt" 
HEAVY_MODEL_PATH = "yolov8x.pt" 
IMG_W, IMG_H = 640, 480       
CONF_THRESHOLD = 0.3             
SMOOTH_WINDOW = 5           
LOW_THRESH = 10                  
MED_THRESH = 30                 
light_model = YOLO(LIGHT_MODEL_PATH) 
heavy_model = YOLO(HEAVY_MODEL_PATH)  
cap = cv2.VideoCapture(VIDEO_SOURCE)
if not cap.isOpened():
    print("Error: Could not open video or webcam.")
    exit()
count_buffer = deque(maxlen=SMOOTH_WINDOW)
prev_time = time.time()
def detect_people(yolo_model, frame):
    results = yolo_model(frame, imgsz=IMG_W, conf=CONF_THRESHOLD)
    detections = []
    for res in results:
        boxes = getattr(res, "boxes").data.tolist()
        for box in boxes:
            x1, y1, x2, y2, conf_score, cls = box
            if int(cls) == 0 and conf_score >= CONF_THRESHOLD:
                detections.append((int(x1), int(y1), int(x2), int(y2), float(conf_score)))
    return detections
while True:
    ret, frame = cap.read()
    if not ret:
        print("End of video stream or cannot grab frame.")
        break
    resized_frame = cv2.resize(frame, (IMG_W, IMG_H))
    temp_detections = detect_people(light_model, resized_frame)
    temp_count = len(temp_detections)
    count_buffer.append(temp_count)
    smoothed_count = int(round(sum(count_buffer) / len(count_buffer)))
    if smoothed_count < LOW_THRESH:
        density_label = "Low"
    elif smoothed_count < MED_THRESH:
        density_label = "Medium"
    else:
        density_label = "High"
    if density_label == 'Low':
        detections = detect_people(heavy_model, resized_frame)  
    else:
        detections = temp_detections 
    curr_time = time.time()
    fps = 1.0 / (curr_time - prev_time) if curr_time != prev_time else 0.0
    prev_time = curr_time
    for (x1, y1, x2, y2, conf_score) in detections:
        cv2.rectangle(resized_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(resized_frame, f"{conf_score:.2f}", (x1, y1 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    cv2.putText(resized_frame, f"People: {smoothed_count}", (10, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.putText(resized_frame, f"Density: {density_label}", (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.putText(resized_frame, f"FPS: {fps:.1f}", (10, 78),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
    cv2.imshow("Adaptive Crowd Density Estimation", resized_frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()

