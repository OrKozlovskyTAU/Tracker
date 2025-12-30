from collections import defaultdict
import os
from pathlib import Path

import cv2
import numpy as np

from ultralytics import YOLO


def draw_rotated_box(img, box_xywhr, color=(0, 255, 0), thickness=2):
    """Draw a rotated bounding box on the image.
    
    Args:
        img: Image to draw on
        box_xywhr: Oriented bounding box in format [x, y, w, h, angle]
                   where (x, y) is center, w/h are width/height, angle is rotation in degrees
        color: Box color (B, G, R)
        thickness: Line thickness
    """
    x, y, w, h, angle = box_xywhr
    
    # Convert angle from degrees to radians
    angle_rad = np.deg2rad(angle)
    
    # Calculate the four corners of the rotated rectangle
    cos_a = np.cos(angle_rad)
    sin_a = np.sin(angle_rad)
    
    # Half dimensions
    half_w = w / 2.0
    half_h = h / 2.0
    
    # Corner points relative to center
    corners = np.array([
        [-half_w, -half_h],
        [half_w, -half_h],
        [half_w, half_h],
        [-half_w, half_h]
    ])
    
    # Rotate corners
    rotation_matrix = np.array([
        [cos_a, -sin_a],
        [sin_a, cos_a]
    ])
    
    rotated_corners = corners @ rotation_matrix.T
    
    # Translate to image coordinates
    corners_img = rotated_corners + np.array([x, y])
    corners_img = corners_img.astype(np.int32)
    
    # Draw the rotated rectangle
    cv2.polylines(img, [corners_img], isClosed=True, color=color, thickness=thickness)
    
    return corners_img


# Load the YOLO11 model (use OBB model if available, otherwise regular model with OBB mode)
# Note: For OBB tracking, you may need a model trained for OBB detection
# Try: YOLO("yolo11n-obb.pt") or YOLO("yolo11n.pt") with task='obb'
try:
    model = YOLO("yolo11n-obb.pt")
except:
    # Fallback to regular model - will use OBB mode if supported
    model = YOLO("yolo11n.pt")

# Set the directory path containing images
image_dir = "/home/dcor/orkozlovsky/repos/Tracker/data/captures_frames_multiview_106"
image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}

# Get all image files from the directory
image_files = sorted([
    f for f in os.listdir(image_dir)
    if Path(f).suffix.lower() in image_extensions
])

# Store the track history
track_history = defaultdict(lambda: [])

# Initialize video writer
output_video_path = "ultralytics_tracker/output_tracking_obb.mp4"
video_writer = None
fps = 30.0  # Frames per second for output video

# Loop through the images
for image_file in image_files:
    # Read the image
    image_path = os.path.join(image_dir, image_file)
    frame = cv2.imread(image_path)

    if frame is None:
        print(f"Failed to read image: {image_path}")
        continue

    # Initialize video writer on first frame
    if video_writer is None:
        height, width = frame.shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video_writer = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

    # Run YOLO11 OBB tracking on the frame, persisting tracks between frames
    # Try OBB mode - if not supported, will fall back to regular tracking
    try:
        result = model.track(frame, persist=True, task='obb')[0]
    except:
        # Fallback to regular tracking if OBB not supported
        result = model.track(frame, persist=True)[0]

    # Get the oriented bounding boxes and track IDs
    if result.obb is not None and result.obb.is_track:
        # OBB format: xywhr (x, y, width, height, rotation in degrees)
        boxes_obb = result.obb.xywhr.cpu().numpy()
        track_ids = result.obb.id.int().cpu().tolist()
        
        # Draw OBB boxes and tracks
        for box_obb, track_id in zip(boxes_obb, track_ids):
            x, y, w, h, angle = box_obb
            
            # Draw rotated bounding box
            draw_rotated_box(frame, box_obb, color=(0, 255, 0), thickness=2)
            
            # Draw track ID
            cv2.putText(frame, f"ID: {int(track_id)}", 
                       (int(x - w/2), int(y - h/2 - 10)),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            # Store track history (center point)
            track = track_history[track_id]
            track.append((float(x), float(y)))  # x, y center point
            if len(track) > 30:  # retain 30 tracks for 30 frames
                track.pop(0)

            # Draw the tracking lines
            if len(track) > 1:
                points = np.array(track).astype(np.int32).reshape((-1, 1, 2))
                cv2.polylines(frame, [points], isClosed=False, color=(230, 230, 230), thickness=2)
    
    elif result.boxes is not None and result.boxes.is_track:
        # Fallback: if OBB not available, use regular boxes but indicate it
        boxes = result.boxes.xywh.cpu()
        track_ids = result.boxes.id.int().cpu().tolist()
        
        # Visualize with regular boxes (as fallback)
        for box, track_id in zip(boxes, track_ids):
            x, y, w, h = box
            x1, y1 = int(x - w/2), int(y - h/2)
            x2, y2 = int(x + w/2), int(y + h/2)
            
            # Draw regular bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
            cv2.putText(frame, f"ID: {int(track_id)} (BB)", 
                       (x1, y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
            
            # Store track history
            track = track_history[track_id]
            track.append((float(x), float(y)))
            if len(track) > 30:
                track.pop(0)

            # Draw tracking lines
            if len(track) > 1:
                points = np.array(track).astype(np.int32).reshape((-1, 1, 2))
                cv2.polylines(frame, [points], isClosed=False, color=(200, 200, 200), thickness=2)

    # Write the frame to the output video
    video_writer.write(frame)

# Release the video writer
if video_writer is not None:
    video_writer.release()
    print(f"OBB tracking video saved to: {output_video_path}")

