from collections import defaultdict
import os
from pathlib import Path

import cv2
import numpy as np

from ultralytics import YOLO

# Load the YOLO11 model
model = YOLO("yolo11n.pt")

# Set the directory path containing images
image_dir = "/home/dcor/orkozlovsky/repos/tapnet/data/captures_frames_multiview_106"
image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}

# Get all image files from the directory
image_files = sorted([
    f for f in os.listdir(image_dir)
    if Path(f).suffix.lower() in image_extensions
])

# Store the track history
track_history = defaultdict(lambda: [])

# Initialize video writer
output_video_path = "ultralytics_tracker/output_tracking.mp4"
video_writer = None
fps = 30.0  # Frames per second for output video

# Loop through the images
for image_file in image_files:
    # Read the image
    image_path = os.path.join(image_dir, image_file)
    frame = cv2.imread(image_path)

    if frame is not None:
        # Initialize video writer on first frame
        if video_writer is None:
            height, width = frame.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            video_writer = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

        # Run YOLO11 tracking on the frame, persisting tracks between frames
        result = model.track(frame, persist=True)[0]

        # Get the boxes and track IDs
        if result.boxes and result.boxes.is_track:
            boxes = result.boxes.xywh.cpu()
            track_ids = result.boxes.id.int().cpu().tolist()

            # Visualize the result on the frame
            frame = result.plot()

            # Plot the tracks
            for box, track_id in zip(boxes, track_ids):
                x, y, w, h = box
                track = track_history[track_id]
                track.append((float(x), float(y)))  # x, y center point
                if len(track) > 30:  # retain 30 tracks for 30 frames
                    track.pop(0)

                # Draw the tracking lines
                points = np.hstack(track).astype(np.int32).reshape((-1, 1, 2))
                cv2.polylines(frame, [points], isClosed=False, color=(230, 230, 230), thickness=10)

        # Write the frame to the output video
        video_writer.write(frame)
    else:
        print(f"Failed to read image: {image_path}")

# Release the video writer
if video_writer is not None:
    video_writer.release()
    print(f"Video saved to: {output_video_path}")