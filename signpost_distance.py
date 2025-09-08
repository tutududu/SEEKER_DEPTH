#!/usr/bin/env python3
"""
ROS 1 Node for Signpost Pose Estimation from YOLO Detection
Processes bounding boxes to estimate 6DOF pose of signboards with circles and polygons
Publishes visualization as ROS video stream
"""

import rospy
import cv2
import numpy as np
from std_msgs.msg import String
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import tf.transformations as tf_trans
from typing import Dict, List, Tuple, Optional
import re
from yolov8_ros.msg import PoseDetection, PoseDetections


class SignpostPoseEstimator:
    def __init__(self):
        """Initialize the ROS node and set up subscribers/publishers"""
        rospy.init_node('signpost_pose_estimator', anonymous=True)
        
        # Camera parameters (update these with your actual values)
        self.camera_matrix = np.array([
            [330.211365304314,  0,                  308.982098113314],
            [0,                 332.13054944157,    241.408245138681],
            [0,                 0,                  1]
        ])
        self.dist_coeffs = np.array(
            [-0.0219079165739399, -0.0363912013182347, -0.00518933829514295,
             -0.00637642889064764, 0.00683806648534958])
        
        # Bridge for image conversion
        self.bridge = CvBridge()
        
        # Define 3D reference points for each signboard type (in meters)
        self.object_points_triangle = self._get_triangle_signboard_3d_points()
        self.object_points_rhombus = self._get_rhombus_signboard_3d_points()
        
        # Publishers
        self.pose_publishers = {}
        for i in range(1, 11):
            topic_name = f'/signpost_{i}/pose'
            self.pose_publishers[i] = rospy.Publisher(
                topic_name, PoseStamped, queue_size=1
            )
        
        # Visualization publisher - publishes annotated image stream
        self.vis_publisher = rospy.Publisher('/yolov8_pose/distance', Image, queue_size=1)
        
        # Subscribers
        self.detection_sub = rospy.Subscriber('/yolov8_pose/detections', String, self.detection_callback)
        self.image_sub = rospy.Subscriber('/left/left/image_raw', Image, self.image_callback)
        
        # Storage for latest image and detections
        self.current_image = None
        self.current_detections = {}  # Store all current detections for visualization
        
        # Visualization parameters
        self.visualization_enabled = True
        self.show_axes = False  # Disabled 3D axes visualization
        self.show_features = True
        self.axes_length = 0.1  # Length of 3D axes in meters
        
        # ROI expansion parameters
        self.roi_expansion_factor = 0.1  # Expand ROI by 10% on all sides
        
        # Temporal filtering for stable distance estimation
        self.distance_history = {}  # Store recent distance measurements per sign
        self.max_history_size = 10  # Number of recent measurements to keep
        self.distance_outlier_threshold = 0.5  # Reject measurements deviating more than 50cm
        self.distance_history = {}
        self.last_seen = {}
        self.reset_timeout = 2.0  # seconds, tune as needed

        
        rospy.loginfo("Signpost Pose Estimator initialized")
        rospy.loginfo("Visualization stream publishing to: /yolov8_pose/distance")
    
    def _get_triangle_signboard_3d_points(self) -> np.ndarray:
        
        points = np.array([
            # Circle centers (left and right)
            [0.0, 0.0, 0.0],            # Circle 1 center (left)
            [0.175, 0.0, 0.0],          # Circle 2 center (right)
            
            # Inverted triangle vertices (base at top, point at bottom)
            [-0.03629, 0.19125, 0.0],   # Triangle top-left vertex
            [0.20826, 0.19125, 0.0],    # Triangle top-right vertex  
            [0.08693, 0.01134, 0.0],    # Triangle bottom vertex (point)
        ], dtype=np.float32)
        
        rospy.loginfo("Triangle signboard 3D points (PLEASE MEASURE AND ADJUST):")
        for i, point in enumerate(points):
            label = ["Circle1", "Circle2", "Triangle Top-Left", "Triangle Top-Right", "Triangle Bottom"][i]
            rospy.loginfo(f"  {label}: ({point[0]:.4f}, {point[1]:.4f}, {point[2]:.4f})")
        
        return points
    
    def _get_rhombus_signboard_3d_points(self) -> np.ndarray:
        
        points = np.array([
            # Circle centers (left and right)
            [0.0, 0.0, 0.0],            # Circle 1 center (left)
            [0.175, 0.0, 0.0],          # Circle 2 center (right)
            
            # Rhombus vertices (diamond shape)
            [0.08806, 0.24002, 0.0],    # Rhombus top vertex
            [-0.03455, 0.11741, 0.0],   # Rhombus left vertex
            [0.08806, 0.00446, 0.0],    # Rhombus bottom vertex
            [0.2103, 0.11741, 0.0],     # Rhombus right vertex
        ], dtype=np.float32)
        
        rospy.loginfo("Rhombus signboard 3D points (PLEASE MEASURE AND ADJUST):")
        for i, point in enumerate(points):
            label = ["Circle1", "Circle2", "Rhombus Top", "Rhombus Left", "Rhombus Bottom", "Rhombus Right"][i]
            rospy.loginfo(f"  {label}: ({point[0]:.4f}, {point[1]:.4f}, {point[2]:.4f})")
        
        return points
    
    def expand_roi(self, bbox: Tuple[float, float, float, float], img_width: int, img_height: int) -> Tuple[int, int, int, int]:

        x_min, y_min, x_max, y_max = bbox
        
        # Calculate current width and height
        width = x_max - x_min
        height = y_max - y_min
        
        # Calculate expansion amounts
        x_expand = width * self.roi_expansion_factor
        y_expand = height * self.roi_expansion_factor
        
        # Expand the ROI
        new_x_min = max(0, int(x_min - x_expand))
        new_y_min = max(0, int(y_min - y_expand))
        new_x_max = min(img_width, int(x_max + x_expand))
        new_y_max = min(img_height, int(y_max + y_expand))
        
        return new_x_min, new_y_min, new_x_max, new_y_max
    
    def parse_detection_message(self, msg: str) -> Dict[int, Tuple[float, float, float, float]]:

        detections = {}
        
        # Parse each line looking for ID patterns
        lines = msg.strip().split('\n')
        for line in lines:
            # Match pattern: ID_X: (x1, y1, x2, y2)
            match = re.match(r'ID_(\d+):\s*\(([\d.]+),\s*([\d.]+),\s*([\d.]+),\s*([\d.]+)\)', line)
            if match:
                id_num = int(match.group(1))
                x_min = float(match.group(2))
                y_min = float(match.group(3))
                x_max = float(match.group(4))
                y_max = float(match.group(5))
                detections[id_num] = (x_min, y_min, x_max, y_max)
        
        return detections
    
    def detect_circles(self, roi: np.ndarray) -> List[Tuple[int, int]]:
    
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(gray, (9, 9), 2)

        # Detect circles using HoughCircles
        circles = cv2.HoughCircles(
            blurred,
            cv2.HOUGH_GRADIENT,
            dp=1,
            minDist=20,   # reduced for more detections
            param1=50,
            param2=30,    # higher -> fewer detections, lower -> more but noisier
            minRadius=5,
            maxRadius=40
        )

        if circles is not None:
            circles = np.round(circles[0, :]).astype("int")  # [x, y, r]
            rospy.logdebug(f"Detected {len(circles)} circles")

            # Sort by radius (confidence proxy: bigger, clearer edges often score higher)
            circles = sorted(circles, key=lambda c: -c[2])  

            best_pair = None
            min_score = float("inf")

            # Compare all pairs of circles
            for i in range(len(circles)):
                for j in range(i + 1, len(circles)):
                    (x1, y1, r1), (x2, y2, r2) = circles[i], circles[j]

                    # Check similarity in radius
                    size_diff = abs(r1 - r2)
                    if size_diff > 5:  # threshold: radii must be close
                        continue

                    # Check similarity in y-axis
                    y_diff = abs(y1 - y2)
                    if y_diff > 10:  # threshold: vertical alignment
                        continue

                    # Score = weighted sum of size and y alignment
                    score = size_diff + 0.5 * y_diff
                    if score < min_score:
                        min_score = score
                        best_pair = [(x1, y1), (x2, y2)]

            if best_pair is not None:
                rospy.loginfo(f"Selected 2 best circles with score {min_score:.2f}")
                return best_pair

            rospy.logdebug("No valid circle pair found, falling back to ellipse detection")

        # Fallback: Detect ellipses using contour detection
        centers = self.detect_ellipses(gray)

        if len(centers) >= 2:
            rospy.loginfo(f"Detected {len(centers)} ellipses as fallback")
            # c_color = (255, 0, 0)
            return centers[:2]

        return centers


    def detect_ellipses(self, gray: np.ndarray) -> List[Tuple[int, int]]:

        # Apply adaptive threshold for better edge detection
        binary = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, 11, 2
        )
        
        # Morphological operations to clean up the image
        kernel = np.ones((3, 3), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        
        # Find contours
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        ellipse_centers = []
        valid_ellipses = []
        
        for contour in contours:
            # Filter by area
            area = cv2.contourArea(contour)
            if area < 100 or area > 5000:  # Adjust these thresholds based on your circles
                continue
            
            # Need at least 5 points to fit an ellipse
            if len(contour) < 5:
                continue
            
            try:
                # Fit ellipse to contour
                ellipse = cv2.fitEllipse(contour)
                center, (width, height), angle = ellipse
                
                # Filter by aspect ratio (circles viewed at angle shouldn't be too elongated)
                aspect_ratio = min(width, height) / max(width, height)
                if aspect_ratio < 0.3:  # Too elongated, probably not a circle
                    continue
                
                # Filter by size
                if min(width, height) < 20 or max(width, height) > 100:
                    continue
                
                # Check circularity (how well the contour fits the ellipse)
                ellipse_area = np.pi * (width/2) * (height/2)
                circularity = area / ellipse_area
                if circularity < 0.6 or circularity > 1.4:
                    continue
                
                valid_ellipses.append({
                    'center': (int(center[0]), int(center[1])),
                    'size': width * height,  # Use area for sorting
                    'aspect_ratio': aspect_ratio
                })
                
            except:
                continue
        
        # Sort by size (larger ellipses first) and return centers
        valid_ellipses.sort(key=lambda x: x['size'], reverse=True)
        ellipse_centers = [e['center'] for e in valid_ellipses]
        
        # Return up to 2 largest ellipses
        return ellipse_centers[:2]
    
    def detect_polygon_corners(self, roi: np.ndarray, num_corners: int) -> List[Tuple[int, int]]:

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        
        # Method 1: Improved contour-based detection with multiple thresholding
        corners = self._contour_based_corner_detection(gray, num_corners)
        if len(corners) == num_corners:
            rospy.loginfo(f"Contour method found {len(corners)} corners")
            return corners
        
        rospy.logwarn(f"All corner detection methods failed for {num_corners} corners")
        return corners if corners else []
    
    def _contour_based_corner_detection(self, gray: np.ndarray, num_corners: int) -> List[Tuple[int, int]]:
        """Enhanced contour-based corner detection with multiple thresholding approaches"""
        best_corners = []
        
        # Try multiple thresholding methods
        thresholding_methods = [
            # Otsu's method
            lambda img: cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1],
            # Adaptive threshold
            lambda img: cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                            cv2.THRESH_BINARY_INV, 11, 2),
            # Fixed threshold (original)
            lambda img: cv2.threshold(img, 127, 255, cv2.THRESH_BINARY_INV)[1],
            # Mean-based threshold
            lambda img: cv2.threshold(img, int(np.mean(img)), 255, cv2.THRESH_BINARY_INV)[1]
        ]
        
        for thresh_method in thresholding_methods:
            try:
                binary = thresh_method(gray)
                
                # Morphological operations to clean up
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
                binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
                binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
                
                # Find contours
                contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                
                if not contours:
                    continue
                
                # Filter contours by area and find the best polygon candidate
                valid_contours = []
                for contour in contours:
                    area = cv2.contourArea(contour)
                    if 200 < area < 20000:  # Reasonable polygon size
                        valid_contours.append(contour)
                
                if not valid_contours:
                    continue
                
                # Try different epsilon values for polygon approximation
                for contour in sorted(valid_contours, key=cv2.contourArea, reverse=True)[:3]:
                    perimeter = cv2.arcLength(contour, True)
                    for epsilon_factor in [0.01, 0.02, 0.03, 0.04, 0.05]:
                        epsilon = epsilon_factor * perimeter
                        approx = cv2.approxPolyDP(contour, epsilon, True)
                        
                        if len(approx) == num_corners:
                            corners = [(point[0][0], point[0][1]) for point in approx]
                            if self._validate_polygon_shape(corners, num_corners):
                                return corners
                        
                        # Store best attempt
                        if len(approx) >= 3 and len(best_corners) < len(approx) <= num_corners + 2:
                            best_corners = [(point[0][0], point[0][1]) for point in approx]
                            
            except Exception as e:
                rospy.logdebug(f"Contour method failed: {e}")
                continue
        return []
        
    def match_points_to_reference(self, circles: List[Tuple[int, int]], corners: List[Tuple[int, int]], object_points: np.ndarray, sign_id: int) -> Optional[np.ndarray]:

        try:
            # Sort circles consistently (left to right based on x-coordinate)
            sorted_circles = sorted(circles[:2], key=lambda p: p[0])
            
            # Sort corners based on polygon type and geometric properties
            if 1 <= sign_id <= 5:  # Triangle
                sorted_corners = self._sort_triangle_corners(corners)
            else:  # Rhombus
                sorted_corners = self._sort_rhombus_corners(corners)
            
            if sorted_corners is None:
                rospy.logwarn(f"Failed to sort corners for sign ID {sign_id}")
                return None
            
            # Combine in the same order as 3D reference points
            # Reference order: [circle1, circle2, corner1, corner2, corner3, ...]
            ordered_points = sorted_circles + sorted_corners
            
            return np.array(ordered_points, dtype=np.float32)
            
        except Exception as e:
            rospy.logerr(f"Point matching failed for sign {sign_id}: {e}")
            return None
    
    def _sort_triangle_corners(self, corners: List[Tuple[int, int]]) -> Optional[List[Tuple[int, int]]]:
        """Sort inverted triangle corners in consistent order: top-left, top-right, bottom point"""
        if len(corners) != 3:
            return None
        
        try:
            # Find the bottom point (highest y-coordinate for inverted triangle)
            bottom_vertex = max(corners, key=lambda p: p[1])
            
            # Get the other two points (top vertices)
            remaining = [p for p in corners if p != bottom_vertex]
            
            # Sort the top two points by x-coordinate (left to right)
            top_vertices = sorted(remaining, key=lambda p: p[0])
            
            # Return in order: top-left, top-right, bottom point
            return top_vertices + [bottom_vertex]
            
        except Exception as e:
            rospy.logdebug(f"Inverted triangle sorting failed: {e}")
            return None
    
    def _sort_rhombus_corners(self, corners: List[Tuple[int, int]]) -> Optional[List[Tuple[int, int]]]:
        """Sort rhombus corners in consistent order: top, left, bottom, right"""
        if len(corners) != 4:
            return None
        
        try:
            # Calculate centroid
            cx = sum(p[0] for p in corners) / 4
            cy = sum(p[1] for p in corners) / 4
            
            # Sort by angle from centroid (starting from top, going clockwise)
            def angle_from_center(point):
                dx = point[0] - cx
                dy = point[1] - cy
                angle = np.arctan2(dy, dx)
                # Adjust angle so that top point (negative dy) comes first
                # Convert to 0-2π range with top at 0
                adjusted_angle = (angle + 3 * np.pi / 2) % (2 * np.pi)
                return adjusted_angle
            
            sorted_corners = sorted(corners, key=angle_from_center)
            
            return sorted_corners
            
        except Exception as e:
            rospy.logdebug(f"Rhombus sorting failed: {e}")
            return None
    
    def apply_temporal_filter(self, sign_id: int, distance: float) -> float:
        now = rospy.Time.now().to_sec()

        # Initialize history and last_seen if sign is new
        if sign_id not in self.distance_history:
            self.distance_history[sign_id] = []
            self.last_seen[sign_id] = now

        # Check if history should be reset due to timeout
        time_since_seen = now - self.last_seen[sign_id]
        if time_since_seen > self.reset_timeout:
            rospy.logdebug(f"Sign {sign_id}: history reset after {time_since_seen:.2f}s of inactivity")
            self.distance_history[sign_id] = []

        # Update last seen timestamp
        self.last_seen[sign_id] = now

        history = self.distance_history[sign_id]

        # If we have previous measurements, check for outliers
        if len(history) > 2:
            recent_median = np.median(history[-5:])  # Median of last 5 measurements

            # Reject measurements that deviate too much from recent trend
            if abs(distance - recent_median) > self.distance_outlier_threshold:
                rospy.logdebug(f"Sign {sign_id}: Rejecting outlier distance {distance:.3f}m "
                             f"(median: {recent_median:.3f}m)")
                # Return filtered estimate instead of outlier
                return self._get_filtered_distance(history)

        # Add current measurement to history
        history.append(distance)

        # Keep only recent measurements
        if len(history) > self.max_history_size:
            history.pop(0)

        # Return filtered distance
        return self._get_filtered_distance(history)


    def _get_filtered_distance(self, history: List[float]) -> float:
        """Get filtered distance from history using median and moving average"""
        if len(history) == 0:
            return 0.0
        elif len(history) == 1:
            return history[0]
        elif len(history) <= 3:
            # Use simple average for small history
            return np.mean(history)
        else:
            # Use median of recent measurements for stability
            recent_measurements = history[-5:]  # Last 5 measurements
            return np.median(recent_measurements)


    def _validate_polygon_shape(self, corners: List[Tuple[int, int]], expected_corners: int) -> bool:
        
        if len(corners) != expected_corners:
            return False
        
        try:
            # Convert to numpy array for easier computation
            points = np.array(corners, dtype=np.float32)
            
            # Check if points form a convex polygon (for most signboards)
            hull = cv2.convexHull(points)
            if len(hull) != expected_corners:
                return False
            
            # Check if polygon area is reasonable
            area = cv2.contourArea(points)
            if area < 100 or area > 10000:
                return False
            
            # Check angle constraints for specific polygons
            if expected_corners == 3:  # Triangle
                angles = self._calculate_triangle_angles(points)
                # All angles should be between 30 and 120 degrees for reasonable triangles
                if any(angle < 45 or angle > 85 for angle in angles):
                    return False
            
            elif expected_corners == 4:  # Rhombus/Rectangle
                angles = self._calculate_quadrilateral_angles(points)
                # Check if it could be a rhombus (opposite angles should be similar)
                if not self._is_reasonable_quadrilateral(angles):
                    return False
            
            return True
            
        except Exception as e:
            rospy.logdebug(f"Polygon validation failed: {e}")
            return False
    
    def _calculate_triangle_angles(self, points):
        angles = []
        for i in range(3):
            p1 = points[i]
            p2 = points[(i + 1) % 3]
            p3 = points[(i + 2) % 3]
            
            v1 = p1 - p2
            v2 = p3 - p2
            
            cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
            cos_angle = np.clip(cos_angle, -1.0, 1.0)
            angle = np.degrees(np.arccos(cos_angle))
            angles.append(angle)
        
        return angles
    
    def _calculate_quadrilateral_angles(self, points):
        angles = []
        for i in range(4):
            p1 = points[(i - 1) % 4]
            p2 = points[i]
            p3 = points[(i + 1) % 4]
            
            v1 = p1 - p2
            v2 = p3 - p2
            
            cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
            cos_angle = np.clip(cos_angle, -1.0, 1.0)
            angle = np.degrees(np.arccos(cos_angle))
            angles.append(angle)
        
        return angles
    
    def _is_reasonable_quadrilateral(self, angles):
        # Sum of internal angles should be 360 degrees
        if abs(sum(angles) - 360) > 20:
            return False
        
        # All angles should be between 60 and 120 degrees for reasonable quadrilaterals
        if any(angle < 60 or angle > 120 for angle in angles):
            return False
        
        return True
    
    def solve_pose(self, image_points: np.ndarray, object_points: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray, float]]:

        if len(image_points) < 4:
            rospy.logwarn(f"Insufficient points for PnP: {len(image_points)}")
            return None
        
        try:
            # Try multiple PnP methods for better stability
            methods = [
                (cv2.SOLVEPNP_IPPE, "IPPE"),
                (cv2.SOLVEPNP_SQPNP, "SQPNP"), 
                (cv2.SOLVEPNP_EPNP, "EPNP"),
                (cv2.SOLVEPNP_ITERATIVE, "ITERATIVE")
            ]
            
            best_result = None
            best_reprojection_error = float('inf')
            
            for method, method_name in methods:
                try:
                    success, rvec, tvec = cv2.solvePnP(
                        object_points,
                        image_points,
                        self.camera_matrix,
                        self.dist_coeffs,
                        flags=method
                    )
                    
                    if success:
                        # Calculate reprojection error to validate solution quality
                        projected_points, _ = cv2.projectPoints(
                            object_points, rvec, tvec, self.camera_matrix, self.dist_coeffs
                        )
                        
                        reprojection_error = np.mean([
                            np.linalg.norm(image_points[i] - projected_points[i].ravel())
                            for i in range(len(image_points))
                        ])
                        
                        # Keep the solution with lowest reprojection error
                        if reprojection_error < best_reprojection_error:
                            best_reprojection_error = reprojection_error
                            distance = np.linalg.norm(tvec)
                            best_result = (rvec, tvec, distance)
                            
                            rospy.logdebug(f"Method {method_name}: distance={distance:.3f}m, "
                                         f"reprojection_error={reprojection_error:.2f}px")
                
                except Exception as e:
                    rospy.logdebug(f"Method {method_name} failed: {e}")
                    continue
            
            # Accept solutions with reasonable reprojection error (increased threshold for initial tuning)
            if best_result is not None and best_reprojection_error < 50.0:  # Temporarily increased for tuning
                rospy.loginfo(f"Best solution: reprojection_error={best_reprojection_error:.2f}px, distance={best_result[2]:.3f}m")
                return best_result
            else:
                rospy.logwarn(f"All PnP methods failed or have high reprojection error: {best_reprojection_error:.2f}px")
                rospy.logwarn("This usually means the 3D reference points don't match the actual signboard layout!")
                rospy.logwarn("Please measure your signboard and update the 3D reference points in the code.")
            
        except Exception as e:
            rospy.logerr(f"PnP solving failed: {e}")
        
        return None
    
    def process_detection(self, sign_id: int, bbox: Tuple[float, float, float, float], 
                         image: np.ndarray) -> Optional[Dict]:

        h, w = image.shape[:2]
        
        # Expand ROI to ensure all features are captured
        expanded_bbox = self.expand_roi(bbox, w, h)
        x_min, y_min, x_max, y_max = expanded_bbox
        
        rospy.logdebug(f"ID {sign_id}: Original bbox: {bbox}, Expanded bbox: {expanded_bbox}")
        
        # Crop ROI with expanded boundaries
        roi = image[y_min:y_max, x_min:x_max]
        
        if roi.size == 0:
            rospy.logwarn(f"Empty ROI for ID {sign_id}")
            return None
        
        # Detect circles (with ellipse fallback)
        circles = self.detect_circles(roi)
        if len(circles) < 2:
            rospy.logwarn(f"Not enough circles/ellipses detected for ID {sign_id}: {len(circles)}")
            return None
        
        # Determine polygon type based on ID
        if 1 <= sign_id <= 5:
            # Triangle signboard
            num_corners = 3
            object_points = self.object_points_triangle
        else:
            # Rhombus signboard
            num_corners = 4
            object_points = self.object_points_rhombus
        
        # Detect polygon corners
        corners = self.detect_polygon_corners(roi, num_corners)
        if len(corners) != num_corners:
            rospy.logwarn(f"Incorrect number of corners for ID {sign_id}: {len(corners)} vs {num_corners}")
            return None
        
        # Convert to absolute coordinates
        abs_circles = [(x_min + x, y_min + y) for x, y in circles[:2]]
        abs_corners = [(x_min + x, y_min + y) for x, y in corners]
        
        # Sort and match points consistently to 3D reference points
        ordered_image_points = self.match_points_to_reference(
            abs_circles, abs_corners, object_points, sign_id
        )
        
        if ordered_image_points is None:
            rospy.logwarn(f"Failed to match points to reference for ID {sign_id}")
            return None
        
        # Solve pose with matched points
        result = self.solve_pose(ordered_image_points, object_points)
        
        if result is not None:
            rvec, tvec, distance = result
            
            # Apply temporal filtering for stable distance estimation
            filtered_distance = self.apply_temporal_filter(sign_id, distance)
            
            detection_data = {
                'id': sign_id,
                'bbox': expanded_bbox,  # Store expanded bbox for visualization
                'original_bbox': bbox,  # Keep original for reference
                'circles': abs_circles,
                'corners': abs_corners,
                'rvec': rvec,
                'tvec': tvec,
                'distance': filtered_distance,
                'raw_distance': distance  # Store unfiltered distance for debugging
            }
            return detection_data
        
        return None
    
    def publish_pose(self, sign_id: int, rvec: np.ndarray, tvec: np.ndarray):

        pose_msg = PoseStamped()
        pose_msg.header.stamp = rospy.Time.now()
        pose_msg.header.frame_id = "camera_frame"
        
        # Set position
        pose_msg.pose.position.x = tvec[0][0]
        pose_msg.pose.position.y = tvec[1][0]
        pose_msg.pose.position.z = tvec[2][0]
        
        # Convert rotation vector to quaternion
        rotation_matrix, _ = cv2.Rodrigues(rvec)
        quaternion = tf_trans.quaternion_from_matrix(
            np.vstack([np.hstack([rotation_matrix, [[0], [0], [0]]]), [0, 0, 0, 1]])
        )
        
        pose_msg.pose.orientation.x = quaternion[0]
        pose_msg.pose.orientation.y = quaternion[1]
        pose_msg.pose.orientation.z = quaternion[2]
        pose_msg.pose.orientation.w = quaternion[3]
        
        # Publish
        self.pose_publishers[sign_id].publish(pose_msg)
        rospy.loginfo(f"Published pose for signpost {sign_id} - Distance: {np.linalg.norm(tvec):.3f}m")
    
    def draw_visualization(self, image: np.ndarray) -> np.ndarray:

        vis_image = image.copy()
        
        # Draw each detection
        for sign_id, detection_data in self.current_detections.items():
            # Draw expanded bounding box in green
            x_min, y_min, x_max, y_max = detection_data['bbox']
            cv2.rectangle(vis_image, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
            
            # Draw original bounding box in blue (thinner line)
            if 'original_bbox' in detection_data:
                ox_min, oy_min, ox_max, oy_max = map(int, detection_data['original_bbox'])
                cv2.rectangle(vis_image, (ox_min, oy_min), (ox_max, oy_max), (255, 0, 0), 1)
            
            if self.show_features:
                # Draw detected circles
                for cx, cy in detection_data['circles']:
                    cv2.circle(vis_image, (int(cx), int(cy)), 5, (255,0,0), -1)
                    cv2.circle(vis_image, (int(cx), int(cy)), 20, (255,0,0), 2)
                
                # Draw polygon corners and connect them
                corner_points = np.array(detection_data['corners'], dtype=np.int32)
                if len(corner_points) > 2:
                    cv2.drawContours(vis_image, [corner_points], -1, (0, 0, 255), 2)
                for cx, cy in detection_data['corners']:
                    cv2.circle(vis_image, (int(cx), int(cy)), 5, (0, 0, 255), -1)
            
            # COMMENTED OUT: 3D axes visualization
            # if self.show_axes:
            #     # Draw 3D axes at the signpost origin
            #     rvec = detection_data['rvec']
            #     tvec = detection_data['tvec']
            #     
            #     axes_3d = np.array([
            #         [0, 0, 0],                          # Origin
            #         [self.axes_length, 0, 0],           # X-axis (red)
            #         [0, self.axes_length, 0],           # Y-axis (green)
            #         [0, 0, self.axes_length]            # Z-axis (blue)
            #     ], dtype=np.float32)
            #     
            #     axes_2d, _ = cv2.projectPoints(
            #         axes_3d, rvec, tvec, self.camera_matrix, self.dist_coeffs
            #     )
            #     axes_2d = axes_2d.astype(int)
            #     
            #     # Draw axes
            #     origin = tuple(axes_2d[0].ravel())
            #     cv2.arrowedLine(vis_image, origin, tuple(axes_2d[1].ravel()), (0, 0, 255), 3)  # X-axis (red)
            #     cv2.arrowedLine(vis_image, origin, tuple(axes_2d[2].ravel()), (0, 255, 0), 3)  # Y-axis (green)
            #     cv2.arrowedLine(vis_image, origin, tuple(axes_2d[3].ravel()), (255, 0, 0), 3)  # Z-axis (blue)
            
            # Add text label with ID and distance
            label = f"ID {sign_id}: {detection_data['distance']:.2f}m"
            cv2.putText(vis_image, label, (x_min, y_min - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        # Add timestamp
        timestamp = rospy.Time.now()
        time_text = f"Time: {timestamp.secs}.{timestamp.nsecs:09d}"
        cv2.putText(vis_image, time_text, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Add detection count
        count_text = f"Detections: {len(self.current_detections)}"
        cv2.putText(vis_image, count_text, (10, 50),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return vis_image
    
    def publish_visualization(self):
        """Publish the visualization as a ROS image message"""
        if self.current_image is None or not self.visualization_enabled:
            return
        
        # Create visualization
        vis_image = self.draw_visualization(self.current_image)
        
        # Convert to ROS message and publish
        try:
            vis_msg = self.bridge.cv2_to_imgmsg(vis_image, "bgr8")
            vis_msg.header.stamp = rospy.Time.now()
            vis_msg.header.frame_id = "camera_frame"
            self.vis_publisher.publish(vis_msg)
        except Exception as e:
            rospy.logerr(f"Failed to publish visualization: {e}")
    
    def detection_callback(self, msg: String):

        if self.current_image is None:
            rospy.logwarn("No image available yet")
            return
        
        # Parse detection message
        detections = self.parse_detection_message(msg.data)
        
        if not detections:
            rospy.logdebug("No detections in message")
            # Clear current detections and publish empty visualization
            self.current_detections.clear()
            self.publish_visualization()
            return
        
        # Clear previous detections
        self.current_detections.clear()
        
        # Process each detection
        for sign_id, bbox in detections.items():
            detection_data = self.process_detection(sign_id, bbox, self.current_image)
            
            if detection_data is not None:
                # Store detection for visualization
                self.current_detections[sign_id] = detection_data
                
                # Publish pose
                self.publish_pose(sign_id, detection_data['rvec'], detection_data['tvec'])
        
        # Publish visualization with all current detections
        self.publish_visualization()
    
    def image_callback(self, msg: Image):
        try:
            self.current_image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
            
            # If no recent detections, publish raw image to visualization stream
            if not self.current_detections:
                self.publish_visualization()
                
        except Exception as e:
            rospy.logerr(f"Failed to convert image: {e}")
    
    def run(self):
        """Main loop"""
        rospy.loginfo("Signpost Pose Estimator running...")
        rospy.spin()


if __name__ == '__main__':
    try:
        estimator = SignpostPoseEstimator()
        estimator.run()
    except rospy.ROSInterruptException:
        pass