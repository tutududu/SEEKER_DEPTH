#!/usr/bin/env python3

import rospy
import cv2
import torch
import numpy as np
import time
from threading import Lock
from collections import deque
from datetime import datetime
from sensor_msgs.msg import Image
from std_msgs.msg import String
from cv_bridge import CvBridge
from ultralytics import YOLO


class YOLOInferenceNode:
    def __init__(self):
        rospy.init_node('yolo_inference_node', anonymous=True)
        
        # Initialize CV bridge
        self.bridge = CvBridge()
        
        # ROS Parameters
        self.model_path = rospy.get_param('~model_path', '/home/swarm1/ros/yolo_ws/runs/best.pt')
        self.confidence_threshold = rospy.get_param('~confidence_threshold', 0.5)
        # self.image_topic = rospy.get_param("~image_topic", "/stitched/image_raw")
        # self.image_topic = rospy.get_param("~image_topic", "/fisheye/bleft/image_raw")
        self.image_topic = rospy.get_param("~image_topic", "/left/left/image_raw")
        self.video_output_topic = rospy.get_param('~video_output_topic', '/yolov8_pose/annotated')
        self.data_output_topic = rospy.get_param('~data_output_topic', '/yolov8_pose/detections')
        
        # YOLO class ID to actual signpost ID mapping (customizable here)
        # Format: {yolo_class_index: actual_signpost_id}
        self.class_id_mapping = {
            0: 1,   # YOLO class 0 -> ID1
            1: 10,   # YOLO class 1 -> ID10
            2: 2,   # YOLO class 2 -> ID2
            3: 3,   # YOLO class 3 -> ID3
            4: 4,   # YOLO class 4 -> ID4
            5: 5,   # YOLO class 5 -> ID5
            6: 6,   # YOLO class 6 -> ID6
            7: 7,   # YOLO class 7 -> ID7
            8: 8,   # YOLO class 8 -> ID8
            9: 9   # YOLO class 9 -> ID9
        }
        
        # Initialize device detection and model loading
        self.device = self._detect_device()
        rospy.loginfo(f"Using device: {self.device}")
        
        try:
            self.model = YOLO(self.model_path)
            self.model.to(self.device)
            rospy.loginfo(f"Model loaded successfully: {self.model_path}")
        except Exception as e:
            rospy.logerr(f"Failed to load model: {e}")
            rospy.signal_shutdown("Model loading failed")
            return
        
        # FPS monitoring
        self.fps_lock = Lock()
        self.inference_times = deque(maxlen=30)  # Store last 30 inference times
        self.last_fps_print = time.time()
        
        # Publishers
        self.video_pub = rospy.Publisher(self.video_output_topic, Image, queue_size=1)
        self.data_pub = rospy.Publisher(self.data_output_topic, String, queue_size=1)
        
        # Subscriber
        self.image_sub = rospy.Subscriber(self.image_topic, Image, self.image_callback, queue_size=1)
        
        rospy.loginfo("YOLOv8 Inference Node initialized")
        rospy.loginfo(f"Subscribing to: {self.image_topic}")
        rospy.loginfo(f"Publishing video to: {self.video_output_topic}")
        rospy.loginfo(f"Publishing data to: {self.data_output_topic}")
        rospy.loginfo(f"Confidence threshold: {self.confidence_threshold}")
        
    def _detect_device(self):
        """Detect and return the appropriate device for inference"""
        if torch.cuda.is_available():
            device = 'cuda'
            gpu_name = torch.cuda.get_device_name(0)
            rospy.loginfo(f"CUDA available - GPU: {gpu_name}")
        else:
            device = 'cpu'
            rospy.loginfo("CUDA not available, using CPU")
        return device
    
    def _update_fps_stats(self, inference_time):
        """Update FPS statistics and print average FPS every second"""
        with self.fps_lock:
            self.inference_times.append(inference_time)
            
            current_time = time.time()
            if current_time - self.last_fps_print >= 1.0:
                if len(self.inference_times) > 0:
                    avg_inference_time = sum(self.inference_times) / len(self.inference_times)
                    avg_fps = 1.0 / avg_inference_time if avg_inference_time > 0 else 0
                    rospy.loginfo(f"Average FPS: {avg_fps:.2f}")
                self.last_fps_print = current_time
    
    def _format_timestamp(self, ros_time):
        """Format ROS time to readable string"""
        # Convert ROS time to datetime
        timestamp = ros_time.to_sec()
        dt = datetime.fromtimestamp(timestamp)
        return dt.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]  # Remove last 3 digits of microseconds
    
    def _draw_annotations(self, image, detections, timestamp_str):
        """Draw bounding boxes, labels, and confidence scores on image"""
        annotated_image = image.copy()
        
        # Draw timestamp at the top
        cv2.putText(annotated_image, timestamp_str, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        for detection in detections:
            x1, y1, x2, y2 = detection['bbox']
            confidence = detection['confidence']
            actual_id = detection['id']
            
            # Draw bounding box
            cv2.rectangle(annotated_image, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
            
            # Prepare label text
            label = f"ID{actual_id}: {confidence:.2f}"
            
            # Get text size for background rectangle
            (text_width, text_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            
            # Draw label background
            cv2.rectangle(annotated_image, (int(x1), int(y1) - text_height - 10), 
                         (int(x1) + text_width, int(y1)), (0, 255, 0), -1)
            
            # Draw label text
            cv2.putText(annotated_image, label, (int(x1), int(y1) - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        
        return annotated_image
    
    def _process_detections(self, results):
        """Process YOLO results and return structured detection data"""
        detections = []
        
        if results and len(results) > 0:
            result = results[0]  # Get first result
            
            if result.boxes is not None:
                boxes = result.boxes.xyxy.cpu().numpy()  # x1, y1, x2, y2
                confidences = result.boxes.conf.cpu().numpy()
                class_ids = result.boxes.cls.cpu().numpy().astype(int)
                
                for i, (box, conf, cls_id) in enumerate(zip(boxes, confidences, class_ids)):
                    if conf >= self.confidence_threshold:
                        # Map YOLO class ID to actual signpost ID
                        actual_id = self.class_id_mapping.get(cls_id)  # Fallback to cls_id + 1
                        
                        detection = {
                            'bbox': box,
                            'confidence': float(conf),
                            'class_id': int(cls_id),
                            'id': actual_id
                        }
                        detections.append(detection)
        
        return detections
    
    def _create_data_message(self, detections, timestamp_str):
        """Create structured data message in the required format"""
        # Group detections by ID and keep only the highest confidence for each ID
        id_detections = {}
        for detection in detections:
            actual_id = detection['id']
            if actual_id not in id_detections or detection['confidence'] > id_detections[actual_id]['confidence']:
                id_detections[actual_id] = detection
        
        # Create message for all IDs (1-10)
        message_lines = [f"Timestamp: {timestamp_str}\n"]
        for id_num in range(1, 11):
            if id_num in id_detections:
                bbox = id_detections[id_num]['bbox']
                bbox_str = f"({bbox[0]:.1f}, {bbox[1]:.1f}, {bbox[2]:.1f}, {bbox[3]:.1f})"
                message_lines.append(f"ID_{id_num}: {bbox_str}\n")
            else:
                message_lines.append(f"ID_{id_num}:\n")
        
        return ''.join(message_lines)
    
    def image_callback(self, msg):
        """Main callback function for processing images"""
        start_time = time.time()
        
        try:
            # Convert ROS image to OpenCV format
            cv_image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
            
            # Format timestamp
            timestamp_str = self._format_timestamp(msg.header.stamp)
            
            # Run YOLO inference
            results = self.model(cv_image, conf=self.confidence_threshold, verbose=False)
            
            # Process detections
            detections = self._process_detections(results)
            
            # Create annotated image
            annotated_image = self._draw_annotations(cv_image, detections, timestamp_str)
            
            # Convert back to ROS image message and publish
            try:
                annotated_msg = self.bridge.cv2_to_imgmsg(annotated_image, "bgr8")
                annotated_msg.header = msg.header  # Preserve original header with timestamp
                self.video_pub.publish(annotated_msg)
            except Exception as e:
                rospy.logerr(f"Failed to publish video: {e}")
            
            # Create and publish data message
            try:
                data_message = self._create_data_message(detections, timestamp_str)
                data_msg = String()
                data_msg.data = data_message
                self.data_pub.publish(data_msg)
            except Exception as e:
                rospy.logerr(f"Failed to publish data: {e}")
            
            # Update FPS statistics
            inference_time = time.time() - start_time
            self._update_fps_stats(inference_time)
            
        except Exception as e:
            rospy.logerr(f"Error in image callback: {e}")
    
    def run(self):
        """Main run loop"""
        rospy.loginfo("YOLOv8 Inference Node is running...")
        rospy.spin()


if __name__ == '__main__':
    try:
        node = YOLOInferenceNode()
        node.run()
    except rospy.ROSInterruptException:
        rospy.loginfo("YOLOv8 Inference Node shutting down")
    except Exception as e:
        rospy.logerr(f"Fatal error: {e}")