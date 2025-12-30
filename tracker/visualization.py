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


def draw_info_panel(
    image: np.ndarray,
    text_lines: List[str],
    is_rgb: bool = True
) -> np.ndarray:
    """Draw info panel on an image.
    
    Args:
        image: Image array [H, W, 3], uint8 (RGB or BGR)
        text_lines: List of text strings to display in the info panel
        is_rgb: If True, image is RGB format; if False, BGR format
        
    Returns:
        Image with info panel drawn [H, W, 3], same format as input
    """
    # Convert to BGR for OpenCV operations
    if is_rgb:
        vis_frame = cv2.cvtColor(image.copy(), cv2.COLOR_RGB2BGR)
    else:
        vis_frame = image.copy()
    
    height, width = vis_frame.shape[:2]
    min_dimension = min(height, width)
    
    # Font properties
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale_pct = 0.001  # 0.1% of minimum dimension for font scale
    font_thickness_pct = 0.003  # 0.3% of minimum dimension for font thickness
    
    font_scale = min_dimension * font_scale_pct
    font_thickness = max(1, int(min_dimension * font_thickness_pct))
    text_color = (255, 255, 255)  # White
    
    # Measure text dimensions to determine panel size
    max_text_width = 0
    total_text_height = 0
    text_heights = []
    
    for text in text_lines:
        (text_width, text_height), baseline = cv2.getTextSize(
            text, font, font_scale, font_thickness
        )
        max_text_width = max(max_text_width, text_width)
        text_heights.append(text_height + baseline)
        total_text_height += text_height + baseline
    
    # Add spacing between lines
    avg_text_height = total_text_height / len(text_lines) if text_lines else 0
    line_spacing = int(avg_text_height * 0.3)
    total_text_height += line_spacing * (len(text_lines) - 1)
    
    # Add padding around text
    padding_pct = 0.15
    padding_x = int(max_text_width * padding_pct)
    padding_y = int(total_text_height * padding_pct)
    
    # Calculate panel dimensions
    panel_width = max_text_width + 2 * padding_x
    panel_height = total_text_height + 2 * padding_y
    
    # Panel position (small offset from top-left corner)
    panel_x_pct = 0.01
    panel_y_pct = 0.01
    panel_x = int(width * panel_x_pct)
    panel_y = int(height * panel_y_pct)
    
    # Create semi-transparent background
    overlay = vis_frame.copy()
    cv2.rectangle(overlay, (panel_x, panel_y), (panel_x + panel_width, panel_y + panel_height), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.7, vis_frame, 0.3, 0, vis_frame)
    
    # Draw text lines
    text_x = panel_x + padding_x
    current_y = panel_y + padding_y
    
    for i, text in enumerate(text_lines):
        (_, text_height), baseline = cv2.getTextSize(
            text, font, font_scale, font_thickness
        )
        text_y = current_y + text_height
        cv2.putText(vis_frame, text, (text_x, text_y), font, font_scale, text_color, font_thickness)
        current_y += text_heights[i] + line_spacing
    
    # Convert back to RGB if needed
    if is_rgb:
        vis_frame = cv2.cvtColor(vis_frame, cv2.COLOR_BGR2RGB)
    
    return vis_frame


def plot_rainbow_tracks(
    frames: np.ndarray,
    tracks: np.ndarray,
    valid_features: np.ndarray,
    point_size: float = 0.015,
    linewidth: float = 1.5,
    tail_length: Optional[int] = None,
    bboxes: Optional[List[np.ndarray]] = None,
    frame_indices: Optional[np.ndarray] = None,
    keyframe_indices: Optional[np.ndarray] = None,
    num_keypoints_per_frame: Optional[np.ndarray] = None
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
        frame_indices: Optional array of frame indices [num_frames] (default: [0, 1, 2, ...])
        keyframe_indices: Optional array of keyframe indices [num_frames] (default: 0 for all)
        num_keypoints_per_frame: Optional array of keypoint counts [num_frames] (computed from valid_features if None)
        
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
    
    # Set up frame info arrays
    if frame_indices is None:
        frame_indices = np.arange(num_frames)
    if keyframe_indices is None:
        keyframe_indices = np.zeros(num_frames, dtype=int)
    if num_keypoints_per_frame is None:
        num_keypoints_per_frame = valid_features.sum(axis=0)
    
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
        
        # Add info panel
        if frame_idx < len(frame_indices):
            frame_idx_val = int(frame_indices[frame_idx])
            keyframe_idx_val = int(keyframe_indices[frame_idx])
            num_keypoints_val = int(num_keypoints_per_frame[frame_idx])
            text_lines = [
                f"Frame ID: {frame_idx_val}",
                f"Keyframe ID: {keyframe_idx_val}",
                f"Tracked Keypoints: {num_keypoints_val}"
            ]
            buf = draw_info_panel(buf, text_lines, is_rgb=True)
        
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
    # First, determine font properties as percentage of image size
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale_pct = 0.001  # 0.1% of minimum dimension for font scale
    font_thickness_pct = 0.003  # 0.3% of minimum dimension for font thickness
    
    font_scale = min_dimension * font_scale_pct
    font_thickness = max(1, int(min_dimension * font_thickness_pct))
    text_color = (255, 255, 255)  # White
    
    # Prepare all text strings
    text_lines = [
        f"Frame ID: {frame_idx}",
        f"Keyframe ID: {keyframe_idx}",
        f"Tracked Keypoints: {num_keypoints}"
    ]
    
    # Measure text dimensions to determine panel size
    max_text_width = 0
    total_text_height = 0
    text_heights = []
    
    for text in text_lines:
        (text_width, text_height), baseline = cv2.getTextSize(
            text, font, font_scale, font_thickness
        )
        max_text_width = max(max_text_width, text_width)
        text_heights.append(text_height + baseline)
        total_text_height += text_height + baseline
    
    # Add spacing between lines (use average text height as spacing)
    avg_text_height = total_text_height / len(text_lines) if text_lines else 0
    line_spacing = int(avg_text_height * 0.3)  # 30% of average text height as spacing
    total_text_height += line_spacing * (len(text_lines) - 1)
    
    # Add padding around text (percentage of text size)
    padding_pct = 0.15  # 15% padding
    padding_x = int(max_text_width * padding_pct)
    padding_y = int(total_text_height * padding_pct)
    
    # Calculate panel dimensions
    panel_width = max_text_width + 2 * padding_x
    panel_height = total_text_height + 2 * padding_y
    
    # Panel position (small offset from top-left corner, as percentage of image)
    panel_x_pct = 0.01  # 1% of image width
    panel_y_pct = 0.01  # 1% of image height
    panel_x = int(width * panel_x_pct)
    panel_y = int(height * panel_y_pct)
    
    # Create semi-transparent background
    overlay = vis_frame.copy()
    cv2.rectangle(overlay, (panel_x, panel_y), (panel_x + panel_width, panel_y + panel_height), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.7, vis_frame, 0.3, 0, vis_frame)
    
    # Draw text lines
    text_x = panel_x + padding_x
    current_y = panel_y + padding_y
    
    for i, text in enumerate(text_lines):
        # Get text dimensions for this line
        (_, text_height), baseline = cv2.getTextSize(
            text, font, font_scale, font_thickness
        )
        # Y coordinate for putText is the bottom of the text (baseline position)
        # So we add text_height to current_y to position correctly
        text_y = current_y + text_height
        cv2.putText(vis_frame, text, (text_x, text_y), font, font_scale, text_color, font_thickness)
        # Move to next line position (add full height including baseline, plus spacing)
        current_y += text_heights[i] + line_spacing
    
    # Convert back to RGB
    vis_frame_rgb = cv2.cvtColor(vis_frame, cv2.COLOR_BGR2RGB)
    
    return vis_frame_rgb


def project_bbox_with_homography(bbox: np.ndarray, homography: np.ndarray) -> np.ndarray:
    """Project bounding box corners using homography transformation.
    
    Args:
        bbox: Bounding box in xyxy format [x1, y1, x2, y2]
        homography: Homography matrix [3, 3] (transforms from reference to target frame)
        
    Returns:
        Projected corner points [4, 2] as (x, y) coordinates
    """
    x1, y1, x2, y2 = bbox
    
    # Convert bbox to 4 corner points
    corners = np.array([
        [x1, y1],  # top-left
        [x2, y1],  # top-right
        [x2, y2],  # bottom-right
        [x1, y2]   # bottom-left
    ], dtype=np.float32)
    
    # Reshape for cv2.perspectiveTransform: [N, 1, 2]
    corners_reshaped = corners.reshape(-1, 1, 2)
    
    # Apply homography transformation
    projected_corners = cv2.perspectiveTransform(corners_reshaped, homography)
    
    # Reshape back to [4, 2]
    return projected_corners.reshape(-1, 2)


def visualize_bbox_projection(
    frames: np.ndarray,
    first_bbox: np.ndarray,
    homographies: List[np.ndarray],
    bbox_color: tuple = (0, 255, 255),  # Cyan in BGR
    line_thickness: int = 2,
    bbox_offsets: Optional[List[tuple]] = None
) -> np.ndarray:
    """Visualize bounding box projection across frames using homographies.
    
    Args:
        frames: Video frames [num_frames, height, width, 3], uint8 [0, 255]
        first_bbox: First frame's bounding box in xyxy format [x1, y1, x2, y2]
        homographies: List of homography matrices [3, 3] from each frame to reference
        bbox_color: Color for bbox in BGR format (default: cyan)
        line_thickness: Thickness of bbox lines
        
    Returns:
        Visualized frames [num_frames, height, width, 3], uint8 [0, 255]
    """
    num_frames, height, width = frames.shape[:3]
    
    # Ensure frames are uint8
    if frames.dtype != np.uint8:
        if frames.max() <= 1.0:
            frames = (frames * 255).astype(np.uint8)
        else:
            frames = frames.astype(np.uint8)
    
    output_frames = []
    
    for frame_idx in tqdm(range(num_frames), desc="Visualizing bbox projection"):
        # Copy frame and convert RGB to BGR for OpenCV
        if frames[frame_idx].shape[2] == 3:
            # Assume RGB, convert to BGR
            frame_bgr = cv2.cvtColor(frames[frame_idx], cv2.COLOR_RGB2BGR)
        else:
            frame_bgr = frames[frame_idx].copy()
        
        if frame_idx == 0:
            # First frame: draw bbox directly
            x1, y1, x2, y2 = first_bbox.astype(int)
            # Clip to image bounds
            x1 = max(0, min(x1, width - 1))
            y1 = max(0, min(y1, height - 1))
            x2 = max(0, min(x2, width - 1))
            y2 = max(0, min(y2, height - 1))
            
            # Draw rectangle - ensure all types are correct
            pt1 = (int(x1), int(y1))
            pt2 = (int(x2), int(y2))
            # Ensure color is a tuple of 3 integers
            # Handle nested tuples or lists (e.g., if default was set with trailing comma)
            flat_color = bbox_color
            # Flatten if nested
            while isinstance(flat_color, (tuple, list)) and len(flat_color) > 0:
                if isinstance(flat_color[0], (tuple, list)):
                    flat_color = flat_color[0]
                else:
                    break
            # Extract color values
            if isinstance(flat_color, (tuple, list)) and len(flat_color) >= 3:
                try:
                    color = (int(float(flat_color[0])), int(float(flat_color[1])), int(float(flat_color[2])))
                except (ValueError, TypeError):
                    color = (0, 255, 255)  # Default cyan
            else:
                color = (0, 255, 255)  # Default cyan
            thickness = int(line_thickness) if isinstance(line_thickness, (int, float, np.integer, np.floating)) else 2
            
            cv2.rectangle(frame_bgr, pt1, pt2, color, thickness)
        else:
            # Project bbox using inverse homography (reference -> frame_i)
            # Now homographies are in full frame coordinates, so we can use them directly
            if frame_idx < len(homographies) and homographies[frame_idx] is not None:
                try:
                    # Homographies are now in full frame coordinates, so we can use them directly
                    # homographies[frame_idx] is frame_i -> reference (in full frame coordinates)
                    # We need reference -> frame_i, so use inverse
                    inv_homography = np.linalg.inv(homographies[frame_idx])
                    
                    # Project bbox corners directly (both bbox and homography are in full frame coordinates)
                    projected_corners = project_bbox_with_homography(first_bbox, inv_homography)
                    
                    # Clip corners to image bounds
                    projected_corners[:, 0] = np.clip(projected_corners[:, 0], 0, width - 1)
                    projected_corners[:, 1] = np.clip(projected_corners[:, 1], 0, height - 1)
                    
                    # Convert to integer for drawing
                    corners_int = projected_corners.astype(np.int32)
                    
                    # Draw filled polygon outline - ensure color is a tuple of 3 integers
                    # Handle nested tuples or lists (e.g., if default was set with trailing comma)
                    flat_color = bbox_color
                    # Flatten if nested
                    while isinstance(flat_color, (tuple, list)) and len(flat_color) > 0:
                        if isinstance(flat_color[0], (tuple, list)):
                            flat_color = flat_color[0]
                        else:
                            break
                    # Extract color values
                    if isinstance(flat_color, (tuple, list)) and len(flat_color) >= 3:
                        try:
                            color = (int(float(flat_color[0])), int(float(flat_color[1])), int(float(flat_color[2])))
                        except (ValueError, TypeError):
                            color = (0, 255, 255)  # Default cyan
                    else:
                        color = (0, 255, 255)  # Default cyan
                    thickness = int(line_thickness) if isinstance(line_thickness, (int, float, np.integer, np.floating)) else 2
                    
                    cv2.polylines(frame_bgr, [corners_int], isClosed=True, color=color, thickness=thickness)
                except (np.linalg.LinAlgError, ValueError) as e:
                    # Invalid homography, skip drawing for this frame
                    pass
            else:
                # No homography available, skip
                pass
        
        # Convert back to RGB
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        output_frames.append(frame_rgb)
    
    return np.array(output_frames, dtype=np.uint8)


