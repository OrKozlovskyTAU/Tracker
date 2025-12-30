"""Script for projecting bbox from first frame to subsequent frames using SIFT feature matching."""

import argparse
import glob
import os
import sys
from typing import List, Tuple, Optional, Dict
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm

# Add repo root to path for imports
_script_dir = os.path.dirname(os.path.abspath(__file__))
_repo_root = os.path.dirname(_script_dir)
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)

from tracker.sift_features import SIFTFeatureExtractor
from tracker.utils import compute_homography, compute_affine
from tracker.yolo_tracker import YOLOTracker, xywh_to_xyxy
from tracker.visualization import draw_info_panel


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description='Project bbox from first frame to subsequent frames using SIFT feature matching'
    )
    parser.add_argument(
        '--input_dir',
        type=str,
        required=True,
        help='Directory containing input images'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='output',
        help='Output directory for result images (default: output)'
    )
    parser.add_argument(
        '--n_frames',
        type=int,
        default=5,
        help='Process every Nth frame (default: 5)'
    )
    parser.add_argument(
        '--yolo_model',
        type=str,
        default='yolo11n.pt',
        help='Path to YOLO model (default: yolo11n.pt)'
    )
    parser.add_argument(
        '--sift_nfeatures',
        type=int,
        default=0,
        help='Maximum number of SIFT features to retain (0 = unlimited, default: 0)'
    )
    parser.add_argument(
        '--sift_contrast_threshold',
        type=float,
        default=0.04,
        help='SIFT contrast threshold - lower values detect more features (default: 0.04)'
    )
    parser.add_argument(
        '--sift_edge_threshold',
        type=float,
        default=10.0,
        help='SIFT edge threshold - higher values allow more edge-like features (default: 10.0)'
    )
    parser.add_argument(
        '--sift_sigma',
        type=float,
        default=1.6,
        help='SIFT Gaussian sigma for initial octave (default: 1.6)'
    )
    parser.add_argument(
        '--sift_ratio_threshold',
        type=float,
        default=0.75,
        help='Ratio threshold for Lowe\'s ratio test in feature matching (default: 0.75)'
    )
    parser.add_argument(
        '--homography_ransac_threshold',
        type=float,
        default=5.0,
        help='RANSAC reprojection threshold for homography computation (default: 5.0)'
    )
    parser.add_argument(
        '--homography_confidence',
        type=float,
        default=0.99,
        help='Confidence level for RANSAC homography computation (default: 0.99)'
    )
    parser.add_argument(
        '--homography_max_iters',
        type=int,
        default=2000,
        help='Maximum number of RANSAC iterations for homography computation (default: 2000)'
    )
    parser.add_argument(
        '--use_affine',
        action='store_true',
        help='Use affine transformation instead of full homography (default: False, uses homography)'
    )
    parser.add_argument(
        '--min_inliers',
        type=int,
        default=30,
        help='Minimum number of inliers required for successful match (default: 10)'
    )
    parser.add_argument(
        '--fps',
        type=float,
        default=10.0,
        help='Frames per second for output video (default: 10.0)'
    )
    parser.add_argument(
        '--no_video',
        action='store_true',
        help='Disable video creation from projected images (default: video is created)'
    )
    return parser.parse_args()


def get_image_files(input_dir: str) -> List[str]:
    """Get list of image files from directory.
    
    Args:
        input_dir: Directory containing input images
        
    Returns:
        List of image file paths
    """
    # Find all image files
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff', '*.tif']
    image_files = []
    for ext in image_extensions:
        image_files.extend(glob.glob(os.path.join(input_dir, ext)))
        image_files.extend(glob.glob(os.path.join(input_dir, ext.upper())))
    
    if not image_files:
        raise ValueError(f'No image files found in {input_dir}')
    
    # Sort files (alphabetical/numeric)
    image_files.sort()
    
    return image_files


def load_image(image_path: str) -> np.ndarray:
    """Load an image from file.
    
    Args:
        image_path: Path to image file
        
    Returns:
        Image array [H, W, 3], uint8, RGB format
    """
    img = Image.open(image_path).convert('RGB')
    return np.array(img, dtype=np.uint8)


def filter_keypoints_by_bbox(keypoints: List, descriptors: np.ndarray, bbox: np.ndarray) -> Tuple[List, np.ndarray]:
    """Filter keypoints and descriptors to only those inside the bbox.
    
    Args:
        keypoints: List of cv2.KeyPoint objects
        descriptors: Descriptor array [N, 128]
        bbox: Bounding box in xyxy format [x1, y1, x2, y2]
        
    Returns:
        Tuple of (filtered_keypoints, filtered_descriptors)
    """
    x1, y1, x2, y2 = bbox
    
    filtered_keypoints = []
    filtered_indices = []
    
    for i, kp in enumerate(keypoints):
        x, y = kp.pt
        if x1 <= x <= x2 and y1 <= y <= y2:
            filtered_keypoints.append(kp)
            filtered_indices.append(i)
    
    if len(filtered_indices) == 0:
        return [], None
    
    filtered_descriptors = descriptors[filtered_indices]
    
    return filtered_keypoints, filtered_descriptors


def project_bbox_corners(bbox: np.ndarray, transform: np.ndarray) -> np.ndarray:
    """Project bbox corners from first frame to current frame using transformation.
    
    Args:
        bbox: Bounding box in xyxy format [x1, y1, x2, y2]
        transform: Transformation matrix [3, 3] (homography) or [2, 3] (affine)
        
    Returns:
        Projected corners as [4, 2] array (x, y coordinates)
    """
    x1, y1, x2, y2 = bbox
    
    # Define 4 corners of the bbox
    corners = np.array([
        [x1, y1, 1],  # top-left
        [x2, y1, 1],  # top-right
        [x2, y2, 1],  # bottom-right
        [x1, y2, 1]   # bottom-left
    ], dtype=np.float32)
    
    # Handle both homography (3x3) and affine (2x3) transformations
    if transform.shape == (2, 3):
        # Affine transformation: convert to 3x3 by appending [0, 0, 1]
        transform_3x3 = np.vstack([transform, [0, 0, 1]])
    elif transform.shape == (3, 3):
        # Homography transformation
        transform_3x3 = transform
    else:
        raise ValueError(f"Unsupported transformation matrix shape: {transform.shape}")
    
    # Transform corners using transformation matrix
    projected_corners = (transform_3x3 @ corners.T).T
    
    # Convert from homogeneous coordinates
    projected_corners = projected_corners[:, :2] / projected_corners[:, 2:3]
    
    return projected_corners.astype(np.float32)


def draw_bbox(image: np.ndarray, bbox: np.ndarray, color: Tuple[int, int, int] = (0, 255, 0), 
              thickness: int = 2) -> np.ndarray:
    """Draw a bounding box on an image.
    
    Args:
        image: Image array [H, W, 3], RGB format
        bbox: Bounding box in xyxy format [x1, y1, x2, y2] or corners [4, 2]
        color: BGR color tuple
        thickness: Line thickness
        
    Returns:
        Image with bbox drawn
    """
    vis_image = image.copy()
    
    # Convert RGB to BGR for OpenCV
    vis_image_bgr = cv2.cvtColor(vis_image, cv2.COLOR_RGB2BGR)
    
    if bbox.shape == (4, 2):
        # Projected bbox (quadrilateral)
        corners = bbox.astype(np.int32)
        cv2.polylines(vis_image_bgr, [corners], isClosed=True, color=color, thickness=thickness)
    else:
        # Regular bbox (rectangle)
        x1, y1, x2, y2 = bbox.astype(int)
        cv2.rectangle(vis_image_bgr, (x1, y1), (x2, y2), color, thickness)
    
    # Convert back to RGB
    return cv2.cvtColor(vis_image_bgr, cv2.COLOR_BGR2RGB)


def create_sidebyside_visualization(
    first_frame: np.ndarray,
    current_frame: np.ndarray,
    first_bbox: np.ndarray,
    projected_bbox: np.ndarray,
    first_keypoints: List,
    current_keypoints: List,
    matches: List,
    inlier_mask: np.ndarray
) -> np.ndarray:
    """Create side-by-side visualization with feature matches.
    
    Args:
        first_frame: First frame [H, W, 3], RGB
        current_frame: Current frame [H, W, 3], RGB
        first_bbox: Bbox in first frame [x1, y1, x2, y2]
        projected_bbox: Projected bbox in current frame [4, 2]
        first_keypoints: Keypoints from first frame
        current_keypoints: Keypoints from current frame
        matches: List of cv2.DMatch objects
        inlier_mask: Boolean mask indicating inliers [len(matches)]
        
    Returns:
        Side-by-side visualization [H, 2*W, 3], RGB
    """
    # Ensure both frames have the same height
    h1, w1 = first_frame.shape[:2]
    h2, w2 = current_frame.shape[:2]
    
    target_height = max(h1, h2)
    
    # Compute scale factors
    scale1 = target_height / h1 if h1 != target_height else 1.0
    scale2 = target_height / h2 if h2 != target_height else 1.0
    
    # Resize frames to same height if needed
    if scale1 != 1.0:
        new_w1 = int(w1 * scale1)
        first_frame = cv2.resize(first_frame, (new_w1, target_height))
        # Adjust bbox coordinates
        first_bbox = (first_bbox * scale1).astype(np.float32)
    else:
        new_w1 = w1
    
    if scale2 != 1.0:
        new_w2 = int(w2 * scale2)
        current_frame = cv2.resize(current_frame, (new_w2, target_height))
        # Adjust projected bbox coordinates
        projected_bbox = (projected_bbox * scale2).astype(np.float32)
    else:
        new_w2 = w2
    
    # Draw bboxes
    first_frame_vis = draw_bbox(first_frame, first_bbox, color=(0, 255, 0), thickness=2)
    current_frame_vis = draw_bbox(current_frame, projected_bbox, color=(0, 255, 0), thickness=2)
    
    # Convert to BGR for OpenCV drawing
    first_frame_bgr = cv2.cvtColor(first_frame_vis, cv2.COLOR_RGB2BGR)
    current_frame_bgr = cv2.cvtColor(current_frame_vis, cv2.COLOR_RGB2BGR)
    
    # Draw keypoints and matches
    inlier_color = (0, 255, 0)  # Green in BGR for inliers
    outlier_color = (0, 0, 255)  # Red in BGR for outliers
    keypoint_color = (0, 0, 255)  # Red in BGR
    
    # Draw keypoints on first frame (adjust coordinates by scale1)
    for kp in first_keypoints:
        x, y = int(kp.pt[0] * scale1), int(kp.pt[1] * scale1)
        cv2.circle(first_frame_bgr, (x, y), 3, keypoint_color, -1)
    
    # Draw keypoints on current frame (adjust coordinates by scale2)
    for kp in current_keypoints:
        x, y = int(kp.pt[0] * scale2), int(kp.pt[1] * scale2)
        cv2.circle(current_frame_bgr, (x, y), 3, keypoint_color, -1)
    
    # Combine frames side by side first
    combined = np.hstack([first_frame_bgr, current_frame_bgr])
    
    # Draw match lines connecting keypoints across both images
    # Use green for inliers, red for outliers
    for i, match in enumerate(matches):
        pt1 = first_keypoints[match.queryIdx].pt
        pt2 = current_keypoints[match.trainIdx].pt
        x1, y1 = int(pt1[0] * scale1), int(pt1[1] * scale1)
        x2, y2 = int(pt2[0] * scale2), int(pt2[1] * scale2)
        # Draw line from keypoint in first frame to keypoint in current frame
        # x2 needs to be offset by the width of the first frame
        # Use green for inliers, red for outliers
        if i < len(inlier_mask) and inlier_mask[i]:
            color = inlier_color  # Green for inliers
        else:
            color = outlier_color  # Red for outliers
        cv2.line(combined, (x1, y1), (new_w1 + x2, y2), color, 1)
    
    # Convert back to RGB
    return cv2.cvtColor(combined, cv2.COLOR_BGR2RGB)


@dataclass
class Keyframe:
    """Data structure to store keyframe information."""
    frame_idx: int
    keypoints: List
    descriptors: np.ndarray
    bbox: np.ndarray
    homography_to_first: np.ndarray  # Homography from this keyframe to first frame
    projected_bbox: np.ndarray  # Bbox from first frame projected to this keyframe


def try_match_to_keyframe(
    current_keypoints: List,
    current_descriptors: np.ndarray,
    keyframe: Keyframe,
    feature_extractor: SIFTFeatureExtractor,
    args,
    transform_type_str: str
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[List], int]:
    """Try to match current frame to a keyframe.
    
    Args:
        current_keypoints: Keypoints from current frame
        current_descriptors: Descriptors from current frame
        keyframe: Keyframe to match against
        feature_extractor: SIFT feature extractor
        args: Command-line arguments
        transform_type_str: 'homography' or 'affine'
        
    Returns:
        Tuple of (transform, inlier_mask, matches, num_inliers)
        Returns (None, None, None, 0) if matching fails
    """
    # Match features between current frame and keyframe
    matches = feature_extractor.match_features(
        keyframe.descriptors,
        current_descriptors,
        ratio_threshold=args.sift_ratio_threshold
    )
    
    # Check minimum number of matches required
    min_matches = 3 if args.use_affine else 4
    if len(matches) < min_matches:
        return None, None, None, 0
    
    # Extract matched points
    keyframe_points = np.float32([
        keyframe.keypoints[m.queryIdx].pt 
        for m in matches
    ]).reshape(-1, 2)
    
    current_points = np.float32([
        current_keypoints[m.trainIdx].pt 
        for m in matches
    ]).reshape(-1, 2)
    
    # Compute transformation from keyframe to current frame
    # Note: We compute H_keyframe_to_current (not H_current_to_keyframe) 
    # because we need to chain it properly and then invert for projection
    if args.use_affine:
        transform, mask = compute_affine(
            keyframe_points,
            current_points,
            ransac_threshold=args.homography_ransac_threshold,
            confidence=args.homography_confidence,
            max_iters=args.homography_max_iters
        )
    else:
        transform, mask = compute_homography(
            keyframe_points,
            current_points,
            ransac_threshold=args.homography_ransac_threshold,
            confidence=args.homography_confidence,
            max_iters=args.homography_max_iters
        )
    
    if transform is None:
        return None, None, None, 0
    
    # Convert mask to boolean array (1 = inlier, 0 = outlier)
    inlier_mask = (mask.ravel() == 1) if len(mask) > 0 else np.zeros(len(matches), dtype=bool)
    num_inliers = int(inlier_mask.sum())
    
    # Check if inliers meet threshold
    if num_inliers < args.min_inliers:
        return None, None, None, 0
    
    return transform, inlier_mask, matches, num_inliers


def main():
    """Main function."""
    args = parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    print(f'Output directory: {args.output_dir}')
    
    # Get image files
    print('Finding image files...')
    image_files = get_image_files(args.input_dir)
    num_frames = len(image_files)
    print(f'Found {num_frames} images in {args.input_dir}')
    
    if num_frames == 0:
        print('No images found. Exiting.')
        return
    
    # Initialize YOLO tracker
    print(f'Initializing YOLO tracker with model: {args.yolo_model}')
    yolo_tracker = YOLOTracker(args.yolo_model)
    
    # Initialize SIFT feature extractor
    print(f'Initializing SIFT feature extractor with parameters:')
    print(f'  nfeatures={args.sift_nfeatures}, contrast_threshold={args.sift_contrast_threshold},')
    print(f'  edge_threshold={args.sift_edge_threshold}, sigma={args.sift_sigma},')
    print(f'  ratio_threshold={args.sift_ratio_threshold}')
    transform_type = 'affine' if args.use_affine else 'homography'
    print(f'Using {transform_type} transformation with parameters:')
    print(f'  ransac_threshold={args.homography_ransac_threshold},')
    print(f'  confidence={args.homography_confidence},')
    print(f'  max_iters={args.homography_max_iters}')
    feature_extractor = SIFTFeatureExtractor(
        nfeatures=args.sift_nfeatures,
        contrast_threshold=args.sift_contrast_threshold,
        edge_threshold=args.sift_edge_threshold,
        sigma=args.sift_sigma
    )
    
    # Process first frame
    print('Processing first frame...')
    first_frame = load_image(image_files[0])
    print(f'First frame size: {first_frame.shape[1]}x{first_frame.shape[0]}')
    
    # Run YOLO detection on first frame
    results = yolo_tracker.model.predict(first_frame, verbose=False)
    result = results[0]
    
    if result.boxes is None or len(result.boxes) == 0:
        print('No objects detected in first frame! Exiting.')
        return
    
    # Automatically select first detected object
    boxes_xywh = result.boxes.xywh.cpu().numpy()
    first_bbox = xywh_to_xyxy(boxes_xywh[0])
    print(f'Selected first detected object with bbox: {first_bbox}')
    
    # Extract SIFT features from first frame
    all_first_keypoints, all_first_descriptors = feature_extractor.detect_and_compute(first_frame)
    
    if all_first_descriptors is None or len(all_first_keypoints) == 0:
        print('No SIFT features detected in first frame! Exiting.')
        return
    
    # Filter features to only those inside the bbox
    first_keypoints, first_descriptors = filter_keypoints_by_bbox(
        all_first_keypoints, all_first_descriptors, first_bbox
    )
    
    if first_descriptors is None or len(first_keypoints) == 0:
        print('No SIFT features found inside bbox in first frame! Exiting.')
        return
    
    print(f'Detected {len(all_first_keypoints)} SIFT features in first frame, '
          f'{len(first_keypoints)} inside bbox')
    
    # Initialize keyframes list with first frame
    # Homography from first frame to itself is identity
    identity_homography = np.eye(3, dtype=np.float32)
    # For first frame, projected_bbox is the same as bbox (no projection needed)
    keyframes: List[Keyframe] = [
        Keyframe(
            frame_idx=0,
            keypoints=first_keypoints,
            descriptors=first_descriptors,
            bbox=first_bbox,
            homography_to_first=identity_homography,
            projected_bbox=first_bbox.copy()
        )
    ]
    print(f'Initialized keyframes with first frame (frame 0)')
    
    # Initialize tracking state
    current_bbox = first_bbox.copy()
    track_id = None
    
    # Process every Nth frame
    print(f'Processing every {args.n_frames} frame(s)...')
    
    frames_to_process = list(range(0, num_frames, args.n_frames))
    if 0 not in frames_to_process:
        frames_to_process.insert(0, 0)  # Always include first frame
    frames_to_process = sorted(set(frames_to_process))[1:]  # Remove first frame, keep unique
    
    for frame_idx in tqdm(frames_to_process, desc="Processing frames"):
        # Load current frame
        current_frame = load_image(image_files[frame_idx])
        
        # Track bbox using YOLO
        current_bbox, track_id = yolo_tracker.track_frame(
            current_frame, frame_idx, current_bbox, track_id
        )
        
        if current_bbox is None:
            print(f'Warning: Failed to track bbox in frame {frame_idx}. Skipping.')
            continue
        
        # Extract SIFT features from current frame
        all_current_keypoints, all_current_descriptors = feature_extractor.detect_and_compute(current_frame)
        
        if all_current_descriptors is None or len(all_current_keypoints) == 0:
            print(f'Warning: No SIFT features detected in frame {frame_idx}. Skipping.')
            continue
        
        # Filter features to only those inside the tracked bbox
        current_keypoints, current_descriptors = filter_keypoints_by_bbox(
            all_current_keypoints, all_current_descriptors, current_bbox
        )
        
        if current_descriptors is None or len(current_keypoints) == 0:
            print(f'Warning: No SIFT features found inside bbox in frame {frame_idx}. Skipping.')
            continue
        
        # Fallback matching logic
        transform = None
        inlier_mask = None
        matches = None
        num_inliers = 0
        num_outliers = 0
        used_keyframe_idx = 0  # Default to first frame
        transform_type_str = 'affine' if args.use_affine else 'homography'
        
        # First attempt: Try matching to first frame
        first_frame_keyframe = keyframes[0]
        transform_to_keyframe, inlier_mask_temp, matches_temp, num_inliers_temp = try_match_to_keyframe(
            current_keypoints,
            current_descriptors,
            first_frame_keyframe,
            feature_extractor,
            args,
            transform_type_str
        )
        
        if transform_to_keyframe is not None and num_inliers_temp >= args.min_inliers:
            # Success with first frame
            # transform_to_keyframe is H_first_to_current (from try_match_to_keyframe)
            # This is correct for projection, use it directly
            transform = transform_to_keyframe
            inlier_mask = inlier_mask_temp
            matches = matches_temp
            num_inliers = num_inliers_temp
            num_outliers = len(matches) - num_inliers
            used_keyframe_idx = 0
        else:
            # Fallback: Try keyframes in reverse order (most recent first)
            success = False
            for keyframe in reversed(keyframes[1:]):  # Skip first frame (already tried)
                transform_to_keyframe, inlier_mask_temp, matches_temp, num_inliers_temp = try_match_to_keyframe(
                    current_keypoints,
                    current_descriptors,
                    keyframe,
                    feature_extractor,
                    args,
                    transform_type_str
                )
                
                if transform_to_keyframe is not None and num_inliers_temp >= args.min_inliers:
                    # Success with this keyframe - chain homography to first frame
                    # transform_to_keyframe maps keyframe_points -> current_points (H_keyframe_to_current)
                    # keyframe.homography_to_first maps keyframe_points -> first_points (H_keyframe_to_first)
                    # To get H_first_to_current: 
                    #   H_first_to_current = H_keyframe_to_current @ inv(H_keyframe_to_first)
                    #   = H_keyframe_to_current @ H_first_to_keyframe
                    
                    # Convert affine 2x3 to 3x3 if needed for matrix multiplication
                    if transform_to_keyframe.shape == (2, 3):
                        transform_to_keyframe_3x3 = np.vstack([transform_to_keyframe, [0, 0, 1]])
                    else:
                        transform_to_keyframe_3x3 = transform_to_keyframe
                    
                    # Invert keyframe_to_first to get first_to_keyframe
                    keyframe_to_first_3x3 = keyframe.homography_to_first
                    first_to_keyframe = np.linalg.inv(keyframe_to_first_3x3)
                    
                    # Chain homography: first -> keyframe -> current
                    transform = transform_to_keyframe_3x3 @ first_to_keyframe
                    inlier_mask = inlier_mask_temp
                    matches = matches_temp
                    num_inliers = num_inliers_temp
                    num_outliers = len(matches) - num_inliers
                    used_keyframe_idx = keyframe.frame_idx
                    success = True
                    break
            
            if not success:
                print(f'Warning: Failed to match frame {frame_idx} to any keyframe. Skipping.')
                continue
        
        # Project bbox from first frame to current frame
        projected_bbox = project_bbox_corners(first_bbox, transform)
        
        # Create keyframe if this is a keyframe interval frame
        # Keyframes are created at the same interval as --n_frames
        if frame_idx % args.n_frames == 0 and frame_idx > 0:
            # We have transform which is H_first_to_current (used for projection)
            # We need to store H_current_to_first for keyframe chaining
            # Ensure transform is 3x3 for inversion
            if transform.shape == (2, 3):
                transform_3x3 = np.vstack([transform, [0, 0, 1]])
            else:
                transform_3x3 = transform.copy()
            
            # Invert to get H_current_to_first
            current_to_first = np.linalg.inv(transform_3x3)
            
            # Store this as a new keyframe
            new_keyframe = Keyframe(
                frame_idx=frame_idx,
                keypoints=current_keypoints.copy(),
                descriptors=current_descriptors.copy(),
                bbox=current_bbox.copy(),
                homography_to_first=current_to_first,
                projected_bbox=projected_bbox.copy()
            )
            keyframes.append(new_keyframe)
            print(f'Created new keyframe at frame {frame_idx} (total keyframes: {len(keyframes)})')
        
        # Determine which keypoints to use for visualization
        # If we matched to first frame, use first_keypoints
        # If we matched to another keyframe, use that keyframe's keypoints
        if used_keyframe_idx == 0:
            vis_keyframe_keypoints = first_keypoints
            vis_keyframe_frame = first_frame
            vis_keyframe_bbox = first_bbox
        else:
            # Find the keyframe that was used
            used_keyframe = next(kf for kf in keyframes if kf.frame_idx == used_keyframe_idx)
            vis_keyframe_keypoints = used_keyframe.keypoints
            # Load the keyframe frame for visualization
            vis_keyframe_frame = load_image(image_files[used_keyframe_idx])
            vis_keyframe_bbox = used_keyframe.projected_bbox
        
        # Create side-by-side visualization with feature matches
        sidebyside_vis = create_sidebyside_visualization(
            vis_keyframe_frame,
            current_frame,
            vis_keyframe_bbox,
            projected_bbox,
            vis_keyframe_keypoints,
            current_keypoints,
            matches,
            inlier_mask
        )
        
        # Create current frame visualization with projected bbox only
        bbox_only_vis = draw_bbox(current_frame, projected_bbox, color=(0, 255, 0), thickness=2)
        
        # Add info panels to both visualizations
        text_lines = [
            f"Frame ID: {frame_idx}",
            f"Keyframe ID: {used_keyframe_idx}",
            f"Inliers: {num_inliers}",
            f"Outliers: {num_outliers}"
        ]
        
        sidebyside_vis = draw_info_panel(sidebyside_vis, text_lines, is_rgb=True)
        bbox_only_vis = draw_info_panel(bbox_only_vis, text_lines, is_rgb=True)
        
        # Save images
        matches_filename = os.path.join(args.output_dir, f'frame_{frame_idx:05d}_matches.png')
        projected_filename = os.path.join(args.output_dir, f'frame_{frame_idx:05d}_projected.png')
        
        # Convert RGB to BGR for saving
        sidebyside_bgr = cv2.cvtColor(sidebyside_vis, cv2.COLOR_RGB2BGR)
        bbox_only_bgr = cv2.cvtColor(bbox_only_vis, cv2.COLOR_RGB2BGR)
        
        cv2.imwrite(matches_filename, sidebyside_bgr)
        cv2.imwrite(projected_filename, bbox_only_bgr)
    
    print(f'Done! Processed {len(frames_to_process)} frames.')
    print(f'Results saved to {args.output_dir}')
    
    # Create video from projected images (default: enabled, use --no_video to disable)
    if not args.no_video:
        print('Creating video from projected images...')
        projected_pattern = os.path.join(args.output_dir, 'frame_*_projected.png')
        projected_files = glob.glob(projected_pattern)
        
        # Sort by frame number (extract number from filename)
        def get_frame_number(filename):
            basename = os.path.basename(filename)
            # Extract number from 'frame_XXXXX_projected.png'
            try:
                # Split by '_' gives ['frame', 'XXXXX', 'projected.png']
                parts = basename.split('_')
                if len(parts) >= 2:
                    return int(parts[1])
                return 0
            except (IndexError, ValueError):
                return 0
        
        projected_files.sort(key=get_frame_number)
        
        print(f'Found {len(projected_files)} projected images to include in video')
        
        if not projected_files:
            print('Warning: No projected images found to create video.')
        else:
            # Load first image to get dimensions
            first_img = cv2.imread(projected_files[0])
            if first_img is None:
                print('Warning: Failed to load first projected image.')
            else:
                height, width = first_img.shape[:2]
                
                # Create video writer
                video_path = os.path.join(args.output_dir, 'projected_bbox_video.mp4')
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                out = cv2.VideoWriter(video_path, fourcc, args.fps, (width, height))
                
                if not out.isOpened():
                    print(f'Warning: Failed to open video writer for {video_path}.')
                else:
                    # Write all frames
                    for projected_file in tqdm(projected_files, desc="Writing video frames"):
                        frame = cv2.imread(projected_file)
                        if frame is not None:
                            # Resize if dimensions don't match (shouldn't happen, but safety check)
                            if frame.shape[:2] != (height, width):
                                frame = cv2.resize(frame, (width, height))
                            out.write(frame)
                    
                    out.release()
                    print(f'Video saved to {video_path} with {len(projected_files)} frames at {args.fps} fps')


if __name__ == '__main__':
    main()

