import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32
from geometry_msgs.msg import Twist
from ultralytics import YOLO
import math
import time

class VisionController(Node):
    def __init__(self):
        super().__init__('vision_controller_node')
        
        # ---- Publishers ----
        self.direction_pub = self.create_publisher(Twist, '/robot_direction', 10)
        self.velocity_pub = self.create_publisher(Float32, '/robot_velocity', 10)
        self.camera_pub = self.create_publisher(Int32, '/move_camera', 10)
        self.front_pot_error_pub = self.create_publisher(Float32, '/Front_pot_error', 10)
        self.front_pot_turn_pub = self.create_publisher(Float32, '/Front_pot_turn', 10)
        
        # ---- Load YOLO model ----
        self.model = YOLO("best.pt")
        
        # ---- Camera setup ----
        self.cap = cv2.VideoCapture(0)
        
        # ---- Zone boundaries ----
        self.LINE_X1 = 180    # เส้นซ้าย
        self.LINE_X2 = 460    # เส้นขวา
        
        # ---- State variables ----
        self.object_in_zone = False
        self.found_object = False
        self.searching = True
        self.search_start_time = None
        self.search_duration = 5.0  # 5 วินาที
        self.camera_moved = False
        
        # ---- Robot control parameters ----
        self.search_speed = 70.0  # ความเร็วหมุนหา object
        self.approach_speed = 50.0  # ความเร็วเดินเข้าใกล้
        self.max_speed = 240.0
        
        # ---- Frame properties ----
        self.frame_height = 0
        self.frame_width = 0
        self.center_x_frame = 0
        
        # ---- Timers ----
        self.cmd_timer = self.create_timer(0.05, self.publish_commands)  # 20 Hz
        self.vision_timer = self.create_timer(0.033, self.process_vision)  # ~30 Hz
        
        self.get_logger().info("Vision Controller Node Started - Searching for object...")
    
    def process_vision(self):
        """Process video frames and detect objects"""
        if not self.cap.isOpened():
            self.get_logger().error("Cannot open camera")
            return
        
        # Read a frame from the video
        success, frame = self.cap.read()
        
        if not success:
            return
        
        # Update frame properties
        self.frame_height, self.frame_width = frame.shape[:2]
        self.center_x_frame = self.frame_width // 2
        
        # Run YOLO tracking
        results = self.model.track(frame, persist=True, conf=0.7)
        annotated_frame = results[0].plot()
        
        # Draw zone lines
        line_color = (0, 255, 0) if self.object_in_zone else (0, 0, 255)
        cv2.line(annotated_frame, (self.LINE_X1, 0), (self.LINE_X1, self.frame_height), line_color, 2)
        cv2.line(annotated_frame, (self.LINE_X2, 0), (self.LINE_X2, self.frame_height), line_color, 2)
        
        # Draw center point
        cv2.circle(annotated_frame, (self.center_x_frame, self.frame_height//2), 8, (0, 0, 255), -1)
        
        # Reset detection flag
        current_object_found = False
        accept_object = False
        distance_x = 0
        
        # Process detections
        if results[0].boxes is not None and len(results[0].boxes) > 0:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            confidences = results[0].boxes.conf.cpu().numpy()
            
            for i, box in enumerate(boxes):
                if confidences[i] < 0.65:
                    continue
                
                x1, y1, x2, y2 = box
                center_x = int((x1 + x2) / 2)
                center_y = int((y1 + y2) / 2)
                
                # Calculate distance from center
                distance_x = float(center_x - self.center_x_frame)
                
                # Check if object is acceptably centered
                if -15 < distance_x < 15:
                    accept_object = True
                    cv2.circle(annotated_frame, (center_x, center_y), 25, (0, 255, 0), 3)
                
                # Check if object is in zone
                if self.LINE_X1 <= center_x <= self.LINE_X2:
                    self.object_in_zone = True
                    self.publish_front_pot_turn(0.0)  # Publish 0 when in zone
                else:
                    self.object_in_zone = False
                    self.publish_front_pot_turn(1.0)  # Publish 1 when not in zone
                
                # Publish error for PID control
                self.publish_front_pot_error(distance_x)
                
                # Mark object found
                current_object_found = True
                
                # Draw detection visuals
                cv2.circle(annotated_frame, (center_x, center_y), 6, (0, 255, 0), -1)
                crosshair_size = 15
                cv2.line(annotated_frame, (center_x - crosshair_size, center_y), 
                         (center_x + crosshair_size, center_y), (0, 255, 0), 2)
                cv2.line(annotated_frame, (center_x, center_y - crosshair_size), 
                         (center_x, center_y + crosshair_size), (0, 255, 0), 2)
                
                # Display info
                bbox_height = int(y2 - y1)
                text = f"H:{bbox_height} Y:{distance_x:+}"
                text_y = int(y1) - 10 if int(y1) > 20 else int(y2) + 20
                cv2.putText(annotated_frame, text, 
                           (int(x1) + 5, text_y - 15),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, 
                           (0, 255, 255), 2)
        
        # Update object found state
        if current_object_found:
            if not self.found_object:
                self.get_logger().info("Object found! Stopping search...")
                self.searching = False
                self.search_start_time = None
            self.found_object = True
        else:
            if self.found_object:
                self.get_logger().info("Object lost, resuming search...")
                self.found_object = False
                self.start_search()
        
        # Handle search timeout
        if self.searching and self.search_start_time:
            if time.time() - self.search_start_time > self.search_duration:
                if not self.camera_moved:
                    self.get_logger().info("Search timeout - Moving camera up")
                    self.camera_pub.publish(Int32(data=1))
                    self.camera_moved = True
                    # Reset timer for next check
                    self.search_start_time = time.time()
        
        # Draw ACCEPT text if object is centered
        if accept_object:
            self.draw_accept_text(annotated_frame)
        
        # Display status text
        status_text = "SEARCHING" if self.searching else "TRACKING"
        status_color = (0, 255, 255) if self.searching else (0, 255, 0)
        cv2.putText(annotated_frame, f"Status: {status_text}", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
        
        # Show frame
        cv2.imshow("VISION CONTROL SYSTEM", annotated_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            self.cleanup()
    
    def start_search(self):
        """Start searching for object"""
        self.searching = True
        self.found_object = False
        self.search_start_time = time.time()
        self.camera_moved = False
        self.get_logger().info("Starting object search...")
    
    def publish_commands(self):
        """Publish robot control commands based on current state"""
        direction_msg = Twist()
        velocity_msg = Float32()
        
        if self.searching:
            # STEP 1: Search for object (rotate left)
            direction_msg.linear.x = 0.0
            direction_msg.angular.z = -1.0  # Rotate left
            velocity_msg.data = self.search_speed
            self.get_logger().debug(f"Searching: Rotating left at speed {self.search_speed}", throttle_duration_sec=2.0)
            
        elif self.found_object:
            # STEP 2: Object found - approach it
            if self.object_in_zone:
                # Object is in zone - move forward
                direction_msg.linear.x = 1.0
                direction_msg.angular.z = 0.0
                velocity_msg.data = self.approach_speed
                self.get_logger().debug(f"Approaching: Moving forward at speed {self.approach_speed}")
            else:
                # Object not in zone - rotate to center it
                direction_msg.linear.x = 0.0
                # Determine rotation direction based on position
                # (This would be enhanced with PID control using /Front_pot_error)
                direction_msg.angular.z = -1.0 if self.object_in_zone is False else 1.0
                velocity_msg.data = self.search_speed * 0.5
                
        else:
            # No action
            direction_msg.linear.x = 0.0
            direction_msg.angular.z = 0.0
            velocity_msg.data = 0.0
        
        # Publish commands
        self.direction_pub.publish(direction_msg)
        self.velocity_pub.publish(velocity_msg)
    
    def publish_front_pot_error(self, error_value):
        """Publish front pot error (distance_x)"""
        msg = Float32()
        msg.data = float(error_value)
        self.front_pot_error_pub.publish(msg)
    
    def publish_front_pot_turn(self, turn_value):
        """Publish front pot turn status (0 or 1)"""
        msg = Float32()
        msg.data = float(turn_value)
        self.front_pot_turn_pub.publish(msg)
    
    def draw_accept_text(self, frame):
        """Draw ACCEPT text on frame"""
        text = "ACCEPT"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 1.5
        thickness = 3
        
        text_size = cv2.getTextSize(text, font, font_scale, thickness)[0]
        text_x = self.center_x_frame - text_size[0] // 2
        text_y = self.frame_height // 2 + text_size[1] // 2
        
        # Draw background
        cv2.rectangle(frame, 
                     (text_x - 10, text_y - text_size[1] - 10),
                     (text_x + text_size[0] + 10, text_y + 10),
                     (0, 100, 0), -1)
        
        # Draw border
        cv2.rectangle(frame, 
                     (text_x - 10, text_y - text_size[1] - 10),
                     (text_x + text_size[0] + 10, text_y + 10),
                     (0, 255, 0), 2)
        
        # Draw text
        cv2.putText(frame, text, 
                   (text_x, text_y),
                   font, font_scale, 
                   (255, 255, 255), thickness)
    
    def cleanup(self):
        """Cleanup resources"""
        self.get_logger().info("Shutting down...")
        self.cap.release()
        cv2.destroyAllWindows()
        
        # Publish stop command
        stop_direction = Twist()
        stop_velocity = Float32(data=0.0)
        self.direction_pub.publish(stop_direction)
        self.velocity_pub.publish(stop_velocity)
        
        self.destroy_node()

def main(args=None):
    rclpy.init(args=args)
    
    try:
        node = VisionController()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if 'node' in locals():
            node.cleanup()
        rclpy.shutdown()

if __name__ == '__main__':
    main()