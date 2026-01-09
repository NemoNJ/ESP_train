# import cv2
# from ultralytics import YOLO

# # Load the YOLO11 model
# model = YOLO("best.pt")
# cap = cv2.VideoCapture(0)

# # Loop through the video frames
# while cap.isOpened():
#     # Read a frame from the video
#     success, frame = cap.read()

#     if success:
#         # Run YOLO11 tracking on the frame, persisting tracks between frames
#         results = model.track(frame, persist=True)

#         # Visualize the results on the frame
#         annotated_frame = results[0].plot()

#         # Display the annotated frame
#         cv2.imshow("YOLO11 Tracking", annotated_frame)

#         # Break the loop if 'q' is pressed
#         if cv2.waitKey(1) & 0xFF == ord("q"):
#             break
#     else:
#         # Break the loop if the end of the video is reached
#         break

# # Release the video capture object and close the display window
# cap.release()
# cv2.destroyAllWindows()

import cv2
import numpy as np
from ultralytics import YOLO
import math

# Load the YOLO model
model = YOLO("best.pt")
cap = cv2.VideoCapture(0)

# Loop through the video frames
while cap.isOpened():
    # Read a frame from the video
    success, frame = cap.read()

    if success:
        # Run YOLO tracking on the frame, persisting tracks between frames
        results = model.track(frame, persist=True)
        
        # Get the annotated frame
        annotated_frame = results[0].plot()
        frame_height, frame_width = frame.shape[:2]
        center_x_frame = frame_width // 2
        center_y_frame = frame_height // 2
        
        # วาดจุดกลางเฟรม (สีแดง)
        cv2.circle(annotated_frame, (center_x_frame, center_y_frame), 8, (0, 0, 255), -1)  # จุดแดงใหญ่
        # If there are detections
        if results[0].boxes is not None and len(results[0].boxes) > 0:
            # Get boxes data
            boxes = results[0].boxes.xyxy.cpu().numpy()  # [x1, y1, x2, y2]
            confidences = results[0].boxes.conf.cpu().numpy()
            class_ids = results[0].boxes.cls.cpu().numpy()
            
            # Get track IDs if available
            if results[0].boxes.id is not None:
                track_ids = results[0].boxes.id.cpu().numpy().astype(int)
            else:
                track_ids = np.arange(len(boxes))
            
            # Process each detection
            for i, box in enumerate(boxes):
                x1, y1, x2, y2 = box
                
                # Calculate center point
                center_x = int((x1 + x2) / 2)
                center_y = int((y1 + y2) / 2)
                
                # Calculate bounding box height (in pixels)
                bbox_height = int(y2 - y1)
                
                # Draw center point
                cv2.circle(annotated_frame, (center_x, center_y), 6, (0, 255, 0), -1)  # Green dot
                cv2.circle(annotated_frame, (center_x, center_y), 8, (0, 0, 0), 2)  # Black border
                
                # Draw crosshair
                crosshair_size = 15
                cv2.line(annotated_frame, (center_x - crosshair_size, center_y), 
                         (center_x + crosshair_size, center_y), (0, 255, 0), 2)
                cv2.line(annotated_frame, (center_x, center_y - crosshair_size), 
                         (center_x, center_y + crosshair_size), (0, 255, 0), 2)
                
                # Prepare display text
                text = f"H : {bbox_height}px"
                
                # Calculate text position (above bounding box)
                text_x = int(x1)
                text_y = int(y1) - 10
                if text_y < 20:  # If too close to top, put below
                    text_y = int(y2) + 20
                
                # Draw background for text
                text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
                # cv2.rectangle(annotated_frame, 
                #             (text_x, text_y - text_size[1] - 5),
                #             (text_x + text_size[0] + 10, text_y + 15),
                #             (0, 0, 0), -1)
                
                # Draw text
                cv2.putText(annotated_frame, text, 
                           (text_x + 5, text_y - 15),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, 
                           (0, 255, 255), 2)
                
                # Display coordinates on frame (optional)
                # coord_text = f"Center: ({center_x}, {center_y})"
                # cv2.putText(annotated_frame, coord_text,
                #            (10, 30 + i * 30),
                #            cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                #            (255, 255, 255), 2)
        
        # Display FPS (optional)
        # cv2.putText(annotated_frame, f"Objects: {len(boxes) if 'boxes' in locals() else 0}", 
        #             (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        # Display the annotated frame
        cv2.imshow("YOLO Tracking with Center Points", annotated_frame)

        # Break the loop if 'q' is pressed
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    else:
        # Break the loop if the end of the video is reached
        break

# Release the video capture object and close the display window
cap.release()
cv2.destroyAllWindows()