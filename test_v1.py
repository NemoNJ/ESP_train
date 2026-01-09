import cv2
import numpy as np
from ultralytics import YOLO
import math

# Load the YOLO model
model = YOLO("best.pt")
cap = cv2.VideoCapture(0)
LINE_X1 = 180    # เส้นซ้าย
LINE_X2 = 460   # เส้นขวา
object_in_zone = False

# Loop through the video frames
while cap.isOpened():
    # Read a frame from the video
    success, frame = cap.read()

    if success:
        # Run YOLO tracking with confidence threshold
        results = model.track(frame, persist=True, conf=0.7)
        
        # Get the annotated frame
        annotated_frame = results[0].plot()
        frame_height, frame_width = frame.shape[:2]
        center_x_frame = frame_width // 2
        center_y_frame = frame_height // 2
        
        # ตัวแปรสำหรับตรวจสอบว่ามีวัตถุที่ accept หรือไม่
        accept_object = False
        
        if object_in_zone:
            line_color = (0, 255, 0)  
        else:
            line_color = (0, 0, 255)  
        
        cv2.line(annotated_frame, (LINE_X1, 0), (LINE_X1, frame_height), line_color, 2)
        cv2.line(annotated_frame, (LINE_X2, 0), (LINE_X2, frame_height), line_color, 2)
        # วาดจุดกลางเฟรม (สีแดง)
        cv2.circle(annotated_frame, (center_x_frame, center_y_frame), 8, (0, 0, 255), -1)
        
        # If there are detections
        if results[0].boxes is not None and len(results[0].boxes) > 0:
            # Get boxes data
            boxes = results[0].boxes.xyxy.cpu().numpy()
            confidences = results[0].boxes.conf.cpu().numpy()
            class_ids = results[0].boxes.cls.cpu().numpy()
            
            # Get track IDs if available
            if results[0].boxes.id is not None:
                track_ids = results[0].boxes.id.cpu().numpy().astype(int)
            else:
                track_ids = np.arange(len(boxes))
            
            # Process each detection
            for i, box in enumerate(boxes):
                # Double-check confidence (optional safety check)
                if confidences[i] < 0.45:
                    continue
                
                x1, y1, x2, y2 = box
                
                # Calculate center point
                center_x = int((x1 + x2) / 2)
                center_y = int((y1 + y2) / 2)
                distance_x = center_x - center_x_frame
                
                # ตรวจสอบเงื่อนไข accept: -2 < distance_x < 2
                if -15 < distance_x < 15:
                    accept_object = True
                    # วาดวงกลมสีเขียวรอบจุดกลางวัตถุที่ accept
                    cv2.circle(annotated_frame, (center_x, center_y), 25, (0, 255, 0), 3)
                
                if center_x >= LINE_X1 and center_x <= LINE_X2:
                    object_in_zone = True
                elif center_x < LINE_X1 or center_x > LINE_X2:
                    object_in_zone = False
                
                # Calculate bounding box height
                bbox_height = int(y2 - y1)
                
                # Draw center point
                cv2.circle(annotated_frame, (center_x, center_y), 6, (0, 255, 0), -1)
                cv2.circle(annotated_frame, (center_x, center_y), 8, (0, 0, 0), 2)
                
                # Draw crosshair
                crosshair_size = 15
                cv2.line(annotated_frame, (center_x - crosshair_size, center_y), 
                         (center_x + crosshair_size, center_y), (0, 255, 0), 2)
                cv2.line(annotated_frame, (center_x, center_y - crosshair_size), 
                         (center_x, center_y + crosshair_size), (0, 255, 0), 2)
                
                # Prepare display text
                text = f"H:{bbox_height} Y:{distance_x:+}"
                
                # Calculate text position
                text_x = int(x1)
                text_y = int(y1) - 10
                if text_y < 20:
                    text_y = int(y2) + 20
                
                # Draw text
                cv2.putText(annotated_frame, text, 
                           (text_x + 5, text_y - 15),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, 
                           (0, 255, 255), 2)
        
        # แสดงคำว่า "ACCEPT" ที่กลางภาพถ้ามีวัตถุที่ตรงกับเงื่อนไข
        if accept_object:
            # กำหนดขนาดและตำแหน่งของข้อความ
            text = "ACCEPT"
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 1.5
            thickness = 3
            
            # คำนวณขนาดข้อความเพื่อจัดตำแหน่งกลางภาพ
            text_size = cv2.getTextSize(text, font, font_scale, thickness)[0]
            text_x = center_x_frame - text_size[0] // 2
            text_y = center_y_frame + text_size[1] // 2
            
            # วาดพื้นหลังข้อความ
            cv2.rectangle(annotated_frame, 
                         (text_x - 10, text_y - text_size[1] - 10),
                         (text_x + text_size[0] + 10, text_y + 10),
                         (0, 100, 0), -1)  # สีเขียวเข้ม
            
            # วาดขอบข้อความ
            cv2.rectangle(annotated_frame, 
                         (text_x - 10, text_y - text_size[1] - 10),
                         (text_x + text_size[0] + 10, text_y + 10),
                         (0, 255, 0), 2)  # สีเขียวสด
            
            # วาดข้อความ "ACCEPT"
            cv2.putText(annotated_frame, text, 
                       (text_x, text_y),
                       font, font_scale, 
                       (255, 255, 255), thickness)  # สีขาว

        cv2.imshow("REAI COMEBACK TRACKING SYSTEM", annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    else:
        break
cap.release()
cv2.destroyAllWindows()