"""YOLO-based object detection and tracking utilities."""

import os
from typing import List, Optional, Tuple

import cv2
import numpy as np
from tqdm import tqdm
from ultralytics import YOLO


def xywh_to_xyxy(box: np.ndarray) -> np.ndarray:
    """Convert bounding box from xywh (center, width, height) to xyxy format.
    
    Args:
        box: [x_center, y_center, width, height]
        
    Returns:
        [x1, y1, x2, y2]
    """
    x_center, y_center, w, h = box
    x1 = x_center - w / 2
    y1 = y_center - h / 2
    x2 = x_center + w / 2
    y2 = y_center + h / 2
    return np.array([x1, y1, x2, y2])


class YOLOTracker:
    """YOLO-based object tracker."""
    
    def __init__(self, model_path: str = "yolo11n.pt"):
        """Initialize YOLO tracker.
        
        Args:
            model_path: Path to YOLO model file
        """
        self.model = YOLO(model_path)
    
    def select_object_interactive(
        self,
        frame: np.ndarray,
        output_path: str,
        window_name: str = "Select Object"
    ) -> Optional[Tuple[int, np.ndarray]]:
        """Display first frame with detected objects and let user click to select one.
        
        If display is not available, saves image to file and prompts for object ID.
        
        Args:
            frame: First frame [H, W, 3], RGB format
            output_path: Path to save the detection image if display is unavailable
            window_name: Name of the OpenCV window
            
        Returns:
            Tuple of (box_index, bounding_box) or None if no selection
            bounding_box is in xyxy format [x1, y1, x2, y2]
        """
        # Run detection on first frame
        results = self.model.predict(frame, verbose=False)
        result = results[0]
        
        if result.boxes is None or len(result.boxes) == 0:
            print("No objects detected in first frame!")
            return None
        
        # Get boxes and convert to xyxy format
        boxes_xywh = result.boxes.xywh.cpu().numpy()
        boxes_xyxy = np.array([xywh_to_xyxy(box) for box in boxes_xywh])
        
        # If only one object detected, automatically select it
        if len(boxes_xyxy) == 1:
            selected_box_idx = 0
            selected_box = boxes_xyxy[selected_box_idx]
            print(f"Only one object detected. Automatically selected object 0 with bounding box: {selected_box}")
            return (selected_box_idx, selected_box)
        
        # Create visualization frame
        vis_frame = frame.copy()
        
        # Draw all boxes with numbers
        for i, box in enumerate(boxes_xyxy):
            x1, y1, x2, y2 = box.astype(int)
            # Clip to image bounds
            x1 = max(0, min(x1, vis_frame.shape[1] - 1))
            y1 = max(0, min(y1, vis_frame.shape[0] - 1))
            x2 = max(0, min(x2, vis_frame.shape[1] - 1))
            y2 = max(0, min(y2, vis_frame.shape[0] - 1))
            
            # Draw rectangle
            color = (255, 0, 0)  # Red for all boxes
            cv2.rectangle(vis_frame, (x1, y1), (x2, y2), color, 2)
            
            # Draw number
            cv2.putText(
                vis_frame,
                str(i),
                (x1 + 5, y1 + 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                color,
                2
            )
        
        # Check if display is available before trying to use it
        # The Qt error can cause an abort, so we're very conservative
        display_available = False
        import os
        display_env = os.environ.get('DISPLAY', '').strip()
        
        # Be very conservative: only try display if DISPLAY is set
        # But don't test it (testing can cause Qt abort)
        # We'll try in the try block below and catch any errors
        # If DISPLAY is not set, definitely skip display
        if not display_env:
            # No DISPLAY variable, definitely headless
            display_available = False
        else:
            # DISPLAY is set, but Qt might still fail
            # We'll try in the try block, but be prepared for it to fail
            # Don't test here as that can cause abort
            display_available = True
        
        # Try to display interactively, fallback to file + command line if display unavailable
        if display_available:
            try:
                # Recreate window for actual use
                cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
                
                # Draw bounding boxes with numbers
                selected_box_idx = None
                click_pos = [None]
                
                def mouse_callback(event, x, y, flags, param):
                    if event == cv2.EVENT_LBUTTONDOWN:
                        click_pos[0] = (x, y)
                        # Check which box was clicked
                        for i, box in enumerate(boxes_xyxy):
                            x1, y1, x2, y2 = box.astype(int)
                            if x1 <= x <= x2 and y1 <= y <= y2:
                                param[0] = i
                                break
                
                cv2.setMouseCallback(window_name, mouse_callback, [selected_box_idx])
                
                print("Click on a bounding box to select an object. Press 'q' to quit.")
                
                while selected_box_idx is None:
                    # Draw all boxes
                    vis_frame_draw = vis_frame.copy()
                    for i, box in enumerate(boxes_xyxy):
                        x1, y1, x2, y2 = box.astype(int)
                        # Clip to image bounds
                        x1 = max(0, min(x1, vis_frame.shape[1] - 1))
                        y1 = max(0, min(y1, vis_frame.shape[0] - 1))
                        x2 = max(0, min(x2, vis_frame.shape[1] - 1))
                        y2 = max(0, min(y2, vis_frame.shape[0] - 1))
                        
                        # Draw rectangle
                        color = (0, 255, 0) if i == selected_box_idx else (255, 0, 0)
                        cv2.rectangle(vis_frame_draw, (x1, y1), (x2, y2), color, 2)
                        
                        # Draw number
                        cv2.putText(
                            vis_frame_draw,
                            str(i),
                            (x1 + 5, y1 + 25),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.8,
                            color,
                            2
                        )
                    
                    # Convert RGB to BGR for OpenCV display
                    vis_frame_bgr = cv2.cvtColor(vis_frame_draw, cv2.COLOR_RGB2BGR)
                    cv2.imshow(window_name, vis_frame_bgr)
                    
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        cv2.destroyWindow(window_name)
                        return None
                    
                    # Check if a box was clicked
                    if click_pos[0] is not None:
                        x, y = click_pos[0]
                        for i, box in enumerate(boxes_xyxy):
                            x1, y1, x2, y2 = box.astype(int)
                            if x1 <= x <= x2 and y1 <= y <= y2:
                                selected_box_idx = i
                                break
                        click_pos[0] = None
                
                cv2.destroyWindow(window_name)
                
            except (cv2.error, Exception) as e:
                # If display fails during use, fall back to file-based selection
                display_available = False
                print(f"Display error during use: {e}")
        
        if not display_available:
            # Display not available, save image and prompt for input
            print("Could not connect to display.")
            print("Saving detection image to file and prompting for object ID...")
            
            # Convert RGB to BGR for saving
            vis_frame_bgr = cv2.cvtColor(vis_frame, cv2.COLOR_RGB2BGR)
            
            # Generate output image path (replace video extension with image extension)
            base_path = os.path.splitext(output_path)[0]
            detection_image_path = f"{base_path}_detections.jpg"
            
            # Save the image
            cv2.imwrite(detection_image_path, vis_frame_bgr)
            print(f"Saved detection image to: {detection_image_path}")
            print(f"Found {len(boxes_xyxy)} detected objects (numbered 0 to {len(boxes_xyxy) - 1})")
            
            # Prompt user for object ID
            while True:
                try:
                    user_input = input(f"Enter the object ID to track (0-{len(boxes_xyxy) - 1}): ").strip()
                    selected_box_idx = int(user_input)
                    if 0 <= selected_box_idx < len(boxes_xyxy):
                        break
                    else:
                        print(f"Invalid ID. Please enter a number between 0 and {len(boxes_xyxy) - 1}.")
                except ValueError:
                    print("Invalid input. Please enter a number.")
                except (KeyboardInterrupt, EOFError):
                    print("\nCancelled by user.")
                    return None
        
        # Get the selected box
        selected_box = boxes_xyxy[selected_box_idx]
        
        # For first frame, we don't have track IDs yet, so we'll use the box index
        # and track it in subsequent frames
        print(f"Selected object {selected_box_idx} with bounding box: {selected_box}")
        
        return (selected_box_idx, selected_box)
    
    def track_object(
        self,
        frames: np.ndarray,
        initial_bbox: np.ndarray,
        selected_box_idx: int
    ) -> Tuple[List[np.ndarray], Optional[int]]:
        """Track object across all frames using YOLO.
        
        Args:
            frames: Video frames [num_frames, H, W, 3], RGB format
            initial_bbox: Initial bounding box in xyxy format [x1, y1, x2, y2]
            selected_box_idx: Index of selected box from first frame
            
        Returns:
            Tuple of (list of bounding boxes for each frame, selected_track_id)
            Each bounding box is in xyxy format [x1, y1, x2, y2]
        """
        num_frames = len(frames)
        bboxes = []
        selected_track_id = None
        
        for frame_idx in tqdm(range(num_frames), desc="YOLO tracking"):
            frame = frames[frame_idx]
            
            # Run YOLO tracking
            results = self.model.track(frame, persist=True, verbose=False)
            result = results[0]
            
            # Get bounding box for selected object
            current_bbox = None
            current_track_id = None
            
            if result.boxes is not None and result.boxes.is_track:
                boxes_xywh = result.boxes.xywh.cpu().numpy()
                track_ids = result.boxes.id.int().cpu().tolist()
                
                # On first frame, find the track ID for the selected box
                if frame_idx == 0:
                    # Match selected box to a track ID
                    boxes_xyxy_frame0 = np.array([xywh_to_xyxy(box) for box in boxes_xywh])
                    # Find closest match to initial_bbox
                    best_match_idx = None
                    best_iou = 0.0
                    
                    for i, box in enumerate(boxes_xyxy_frame0):
                        # Compute IoU
                        x1_i = max(initial_bbox[0], box[0])
                        y1_i = max(initial_bbox[1], box[1])
                        x2_i = min(initial_bbox[2], box[2])
                        y2_i = min(initial_bbox[3], box[3])
                        
                        if x2_i > x1_i and y2_i > y1_i:
                            intersection = (x2_i - x1_i) * (y2_i - y1_i)
                            area1 = (initial_bbox[2] - initial_bbox[0]) * (initial_bbox[3] - initial_bbox[1])
                            area2 = (box[2] - box[0]) * (box[3] - box[1])
                            union = area1 + area2 - intersection
                            iou = intersection / union if union > 0 else 0.0
                            
                            if iou > best_iou:
                                best_iou = iou
                                best_match_idx = i
                    
                    if best_match_idx is not None:
                        selected_track_id = track_ids[best_match_idx]
                        current_track_id = selected_track_id
                        current_bbox = xywh_to_xyxy(boxes_xywh[best_match_idx])
                    else:
                        # Fallback: use initial bbox
                        current_bbox = initial_bbox
                else:
                    # Find the box with the selected track ID
                    if selected_track_id is not None and selected_track_id in track_ids:
                        idx = track_ids.index(selected_track_id)
                        current_track_id = selected_track_id
                        current_bbox = xywh_to_xyxy(boxes_xywh[idx])
                    else:
                        # Object lost tracking, use previous bbox
                        if len(bboxes) > 0:
                            current_bbox = bboxes[-1]
                        else:
                            current_bbox = initial_bbox
            
            # If no tracking result, use previous or initial bbox
            if current_bbox is None:
                if len(bboxes) > 0:
                    current_bbox = bboxes[-1]
                else:
                    current_bbox = initial_bbox
            
            bboxes.append(current_bbox.copy())
        
        return bboxes, selected_track_id
    
    def track_frame(
        self,
        frame: np.ndarray,
        frame_idx: int,
        previous_bbox: Optional[np.ndarray],
        track_id: Optional[int]
    ) -> Tuple[np.ndarray, Optional[int]]:
        """Track object in a single frame using YOLO.
        
        Args:
            frame: Single frame [H, W, 3], RGB format
            frame_idx: Current frame index (0 for first frame)
            previous_bbox: Previous frame bounding box in xyxy format [x1, y1, x2, y2], or None
            track_id: Track ID from previous frame, or None
            
        Returns:
            Tuple of (current_bbox in xyxy format [x1, y1, x2, y2], updated_track_id)
        """
        # Run YOLO tracking
        results = self.model.track(frame, persist=True, verbose=False)
        result = results[0]
        
        current_bbox = None
        current_track_id = None
        
        if result.boxes is not None and result.boxes.is_track:
            boxes_xywh = result.boxes.xywh.cpu().numpy()
            track_ids = result.boxes.id.int().cpu().tolist()
            
            if track_id is not None and track_id in track_ids:
                # Find the box with the matching track ID
                idx = track_ids.index(track_id)
                current_track_id = track_id
                current_bbox = xywh_to_xyxy(boxes_xywh[idx])
            elif previous_bbox is not None:
                # Try to match by IoU with previous bbox
                boxes_xyxy = np.array([xywh_to_xyxy(box) for box in boxes_xywh])
                best_match_idx = None
                best_iou = 0.0
                
                for i, box in enumerate(boxes_xyxy):
                    # Compute IoU
                    x1_i = max(previous_bbox[0], box[0])
                    y1_i = max(previous_bbox[1], box[1])
                    x2_i = min(previous_bbox[2], box[2])
                    y2_i = min(previous_bbox[3], box[3])
                    
                    if x2_i > x1_i and y2_i > y1_i:
                        intersection = (x2_i - x1_i) * (y2_i - y1_i)
                        area1 = (previous_bbox[2] - previous_bbox[0]) * (previous_bbox[3] - previous_bbox[1])
                        area2 = (box[2] - box[0]) * (box[3] - box[1])
                        union = area1 + area2 - intersection
                        iou = intersection / union if union > 0 else 0.0
                        
                        if iou > best_iou:
                            best_iou = iou
                            best_match_idx = i
                
                if best_match_idx is not None and best_iou > 0.3:  # Threshold for matching
                    current_track_id = track_ids[best_match_idx]
                    current_bbox = xywh_to_xyxy(boxes_xywh[best_match_idx])
        
        # If no tracking result, use previous bbox
        if current_bbox is None:
            if previous_bbox is not None:
                current_bbox = previous_bbox.copy()
            else:
                # Fallback: return None bbox
                return None, None
        
        return current_bbox, current_track_id

