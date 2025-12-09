import cv2
from ultralytics import YOLO
from collections import deque
import time
import numpy as np
VIDEO_SOURCE = 0               
IMG_W, IMG_H = 640, 480
CONF_THRESHOLD = 0.3
DENSITY_THRESHOLD = 10           
MOVING_AVERAGE_FRAMES = 5    
SWITCH_COOLDOWN = 2              
light_model = YOLO("yolov8n.pt")  
heavy_model = YOLO("yolov8x.pt")  
current_model = light_model       
last_switch_time = time.time()
density_history = deque(maxlen=MOVING_AVERAGE_FRAMES)
def count_people(results):
    count = 0
    for r in results:
        count += sum(1 for cls in r.boxes.cls if int(cls) == 0)
    return count
cap = cv2.VideoCapture(VIDEO_SOURCE)
while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame_resized = cv2.resize(frame, (IMG_W, IMG_H))
    results = current_model(frame_resized)
    people_count = count_people(results)
    density_history.append(people_count)
    avg_density = np.mean(density_history)
    now = time.time()
    if now - last_switch_time > SWITCH_COOLDOWN:
        if avg_density <= DENSITY_THRESHOLD and current_model != heavy_model:
            print(f"[{time.strftime('%H:%M:%S')}] Switching to HEAVY model (low density). People: {avg_density:.1f}")
            current_model = heavy_model
            last_switch_time = now
        elif avg_density > DENSITY_THRESHOLD and current_model != light_model:
            print(f"[{time.strftime('%H:%M:%S')}] Switching to LIGHT model (high density). People: {avg_density:.1f}")
            current_model = light_model
            last_switch_time = now
    annotated_frame = results[0].plot()
    cv2.putText(annotated_frame, f"People: {people_count}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
    cv2.putText(annotated_frame, f"Avg Density: {avg_density:.1f}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255), 2)
    cv2.putText(annotated_frame, f"Model: {'HEAVY' if current_model == heavy_model else 'LIGHT'}", (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,0,0), 2)
    
    cv2.imshow("Adaptive Crowd Detection", annotated_frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()
