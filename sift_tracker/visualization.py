"""Custom visualization functions for SIFT tracker."""

import cv2
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.collections as mcollections
from matplotlib.colors import hsv_to_rgb
from matplotlib.patches import Rectangle
import numpy as np
from tqdm import tqdm
from typing import Optional, List


def plot_rainbow_tracks(
    frames: np.ndarray,
    tracks: np.ndarray,
    valid_features: np.ndarray,
    point_size: float = 0.015,
    linewidth: float = 1.5,
    tail_length: Optional[int] = None,
    bboxes: Optional[List[np.ndarray]] = None
) -> np.ndarray:
    """Plot rainbow tracks with matplotlib showing feature trails.
    
    Custom implementation for SIFT tracker - not based on tapnet implementation.
    Each tracked feature gets a unique color from the rainbow spectrum, and
    trails show the path of each feature over time.
    
    Args:
        frames: Video frames [num_frames, height, width, 3], uint8 [0, 255]
        tracks: Feature tracks [num_features, num_frames, 2] in (x, y) coordinates
        valid_features: Boolean mask [num_features, num_frames] indicating valid tracks
        point_size: Size of points as ratio of minimum image dimension (default: 0.015)
        linewidth: Width of trail lines (default: 1.5)
        tail_length: Maximum number of previous frames to show in trail (None = all)
        bboxes: Optional list of bounding boxes [x1, y1, x2, y2] for each frame
        
    Returns:
        Visualized frames [num_frames, height, width, 3], uint8 [0, 255]
    """
    num_frames, height, width = frames.shape[:3]
    num_features = tracks.shape[0]
    
    # Ensure frames are uint8
    if frames.dtype != np.uint8:
        if frames.max() <= 1.0:
            frames = (frames * 255).astype(np.uint8)
        else:
            frames = frames.astype(np.uint8)
    
    # Calculate point size in pixels
    min_dimension = min(height, width)
    point_size_pixels = min_dimension * point_size
    
    # Create HSV colormap for rainbow colors
    cmap = plt.cm.hsv
    feature_colors = cmap(np.linspace(0, 1, num_features))
    
    # Convert colors from [0, 1] to [0, 255] RGB
    feature_colors_rgb = (feature_colors[:, :3] * 255).astype(np.uint8)
    
    # Clip tracks to image bounds
    tracks_clipped = np.clip(tracks, [0, 0], [width - 1, height - 1])
    
    # Prepare output frames
    output_frames = []
    
    for frame_idx in tqdm(range(num_frames), desc="Visualizing tracks"):
        # Create figure
        fig = plt.figure(
            figsize=(width / 100, height / 100),
            dpi=100,
            frameon=False
        )
        ax = fig.add_subplot(111)
        ax.axis('off')
        ax.set_xlim(0, width)
        ax.set_ylim(height, 0)  # Invert y-axis for image coordinates
        
        # Display frame
        ax.imshow(frames[frame_idx], extent=[0, width, height, 0])
        
        # Draw bounding box if provided
        if bboxes is not None and frame_idx < len(bboxes):
            bbox = bboxes[frame_idx]
            if bbox is not None and len(bbox) >= 4:
                try:
                    x1, y1, x2, y2 = bbox[:4]
                    # Ensure valid coordinates
                    if x2 > x1 and y2 > y1:
                        # Clip to image bounds
                        x1 = max(0, min(float(x1), width))
                        y1 = max(0, min(float(y1), height))
                        x2 = max(0, min(float(x2), width))
                        y2 = max(0, min(float(y2), height))
                        
                        # Only draw if box is valid
                        if x2 > x1 and y2 > y1:
                            # Draw rectangle (note: matplotlib uses (x, y, width, height))
                            rect = Rectangle(
                                (x1, y1),
                                x2 - x1,
                                y2 - y1,
                                linewidth=2,
                                edgecolor='yellow',
                                facecolor='none',
                                zorder=5
                            )
                            ax.add_patch(rect)
                except (ValueError, TypeError, IndexError):
                    # Skip invalid bbox
                    pass
        
        # Draw trails and points for each feature
        for feature_idx in range(num_features):
            if not valid_features[feature_idx, frame_idx]:
                continue
            
            # Safety check: skip if coordinates are invalid (NaN or inf)
            if not (np.isfinite(tracks_clipped[feature_idx, frame_idx, 0]) and 
                    np.isfinite(tracks_clipped[feature_idx, frame_idx, 1])):
                continue
            
            # Get feature color
            color = feature_colors[feature_idx]
            color_rgb = feature_colors_rgb[feature_idx]
            
            # Determine tail start (how many frames back to show)
            if tail_length is None:
                tail_start = 0
            else:
                tail_start = max(0, frame_idx - tail_length + 1)
            
            # Collect valid points for trail
            trail_points = []
            trail_alphas = []
            
            for prev_idx in range(tail_start, frame_idx + 1):
                if valid_features[feature_idx, prev_idx]:
                    pt = tracks_clipped[feature_idx, prev_idx]
                    trail_points.append(pt)
                    # Fade out older points
                    alpha = 0.3 + 0.7 * (prev_idx - tail_start) / max(1, frame_idx - tail_start)
                    trail_alphas.append(alpha)
            
            # Draw trail lines with rainbow gradient
            if len(trail_points) > 1:
                trail_array = np.array(trail_points)
                # Create line segments with rainbow gradient along the trail
                segments = []
                segment_colors = []
                num_segments = len(trail_points) - 1
                for i in range(num_segments):
                    segments.append([trail_points[i], trail_points[i + 1]])
                    # Create rainbow gradient: hue varies from 0 to 1 along the trail
                    # Use the position along the trail to determine hue
                    hue = (i / max(1, num_segments)) % 1.0  # Cycle through HSV hue
                    # Convert HSV to RGB for rainbow effect
                    rainbow_color = hsv_to_rgb([hue, 1.0, 1.0])  # Full saturation and value
                    # Use average alpha for line segment
                    avg_alpha = (trail_alphas[i] + trail_alphas[i + 1]) / 2
                    segment_colors.append((*rainbow_color, avg_alpha))
                
                if segments:
                    lc = mcollections.LineCollection(
                        segments,
                        colors=segment_colors,
                        linewidths=linewidth,
                        alpha=1.0
                    )
                    ax.add_collection(lc)
            
            # Draw current point with rainbow color (use end of trail hue)
            if len(trail_points) > 0:
                current_pt = trail_points[-1]
                # Use the last segment's hue for the point, or cycle through rainbow
                num_segments = len(trail_points) - 1
                if num_segments > 0:
                    hue = (num_segments / max(1, num_segments)) % 1.0
                else:
                    hue = feature_idx / max(1, num_features)  # Fallback to feature-based hue
                point_color = hsv_to_rgb([hue, 1.0, 1.0])
                ax.scatter(
                    current_pt[0],
                    current_pt[1],
                    s=point_size_pixels ** 2,
                    c=[point_color],
                    edgecolors='white',
                    linewidths=0.5,
                    zorder=10
                )
        
        # Convert figure to numpy array
        fig.canvas.draw()
        # Use buffer_rgba() for newer matplotlib versions (3.5+)
        # This returns RGBA format, we extract RGB
        try:
            buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
            buf = buf.reshape(fig.canvas.get_width_height()[::-1] + (4,))
            # Convert RGBA to RGB by dropping alpha channel
            buf = buf[:, :, :3]
        except AttributeError:
            # Fallback: try tostring_argb (older matplotlib)
            try:
                buf = np.frombuffer(fig.canvas.tostring_argb(), dtype=np.uint8)
                buf = buf.reshape(fig.canvas.get_width_height()[::-1] + (4,))
                # ARGB format: convert to RGB by reordering channels
                # ARGB -> RGB: take channels 1,2,3 (skip alpha at index 0)
                buf = buf[:, :, 1:4]
            except AttributeError:
                # Last fallback: tostring_rgb (very old matplotlib)
                buf = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
                buf = buf.reshape(fig.canvas.get_width_height()[::-1] + (3,))
        
        # Resize if needed to match original frame size
        if buf.shape[:2] != (height, width):
            buf = cv2.resize(buf, (width, height), interpolation=cv2.INTER_LINEAR)
        
        output_frames.append(buf)
        plt.close(fig)
    
    return np.array(output_frames, dtype=np.uint8)


def save_tracks_video(
    video_frames: np.ndarray,
    output_path: str,
    fps: float = 30.0
) -> None:
    """Save visualized tracks to video file.
    
    Args:
        video_frames: Video frames [num_frames, height, width, 3], uint8 [0, 255]
        output_path: Output video file path (e.g., 'output.mp4')
        fps: Frames per second for output video
    """
    if len(video_frames) == 0:
        raise ValueError("Empty video frames")
    
    num_frames, height, width = video_frames.shape[:3]
    
    # Determine codec based on file extension
    if output_path.endswith('.mp4'):
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    elif output_path.endswith('.avi'):
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
    else:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    
    # Create video writer
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    if not out.isOpened():
        raise RuntimeError(f"Failed to open video writer for {output_path}")
    
    # Write frames (convert RGB to BGR for OpenCV)
    for frame in video_frames:
        # Ensure frame is uint8
        if frame.dtype != np.uint8:
            frame = frame.astype(np.uint8)
        
        # Convert RGB to BGR
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        out.write(frame_bgr)
    
    out.release()
    print(f"Saved video with {num_frames} frames to {output_path}")


def visualize_single_frame(
    frame: np.ndarray,
    tracks: np.ndarray,
    valid_features: np.ndarray,
    frame_idx: int,
    keyframe_idx: int,
    num_keypoints: int,
    point_size: float = 0.015
) -> np.ndarray:
    """Visualize a single frame with tracked keypoints and info panel.
    
    Args:
        frame: Frame image [H, W, 3], uint8, RGB format
        tracks: Feature tracks for current frame [num_features, 2] (x, y)
        valid_features: Boolean mask [num_features] for current frame
        frame_idx: Current frame index
        keyframe_idx: Current keyframe index
        num_keypoints: Number of tracked keypoints (valid features)
        point_size: Size of points as ratio of minimum image dimension
        
    Returns:
        Visualized frame [H, W, 3], uint8 with keypoints and info panel
    """
    # Ensure frame is uint8
    if frame.dtype != np.uint8:
        if frame.max() <= 1.0:
            frame = (frame * 255).astype(np.uint8)
        else:
            frame = frame.astype(np.uint8)
    
    # Convert RGB to BGR for OpenCV
    vis_frame = cv2.cvtColor(frame.copy(), cv2.COLOR_RGB2BGR)
    
    height, width = vis_frame.shape[:2]
    min_dimension = min(height, width)
    point_size_pixels = int(min_dimension * point_size)
    
    # Draw keypoints (only valid ones)
    for i in range(len(tracks)):
        if valid_features[i] and np.isfinite(tracks[i, 0]) and np.isfinite(tracks[i, 1]):
            x, y = int(tracks[i, 0]), int(tracks[i, 1])
            # Clip to image bounds
            x = max(0, min(x, width - 1))
            y = max(0, min(y, height - 1))
            
            # Draw circle for keypoint
            cv2.circle(vis_frame, (x, y), point_size_pixels, (0, 255, 0), -1)  # Green filled circle
            cv2.circle(vis_frame, (x, y), point_size_pixels, (255, 255, 255), 1)  # White border
    
    # Draw info panel in top-left corner
    panel_height = 100
    panel_width = 250
    panel_x = 10
    panel_y = 10
    
    # Create semi-transparent background
    overlay = vis_frame.copy()
    cv2.rectangle(overlay, (panel_x, panel_y), (panel_x + panel_width, panel_y + panel_height), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.7, vis_frame, 0.3, 0, vis_frame)
    
    # Draw text
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6
    font_thickness = 2
    text_color = (255, 255, 255)  # White
    
    y_offset = 25
    line_height = 25
    
    # Frame ID
    text = f"Frame ID: {frame_idx}"
    cv2.putText(vis_frame, text, (panel_x + 5, panel_y + y_offset), font, font_scale, text_color, font_thickness)
    
    # Keyframe ID
    text = f"Keyframe ID: {keyframe_idx}"
    cv2.putText(vis_frame, text, (panel_x + 5, panel_y + y_offset + line_height), font, font_scale, text_color, font_thickness)
    
    # Number of tracked keypoints
    text = f"Tracked Keypoints: {num_keypoints}"
    cv2.putText(vis_frame, text, (panel_x + 5, panel_y + y_offset + 2 * line_height), font, font_scale, text_color, font_thickness)
    
    # Convert back to RGB
    vis_frame_rgb = cv2.cvtColor(vis_frame, cv2.COLOR_BGR2RGB)
    
    return vis_frame_rgb


