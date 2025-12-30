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
from tracker.utils import compute_homography, compute_affine, filter_keypoints_by_bbox, project_bbox_corners
from tracker.yolo_tracker import YOLOTracker, xywh_to_xyxy
from tracker.keyframes import Keyframe, try_match_to_keyframe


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
        
        # First attempt: Try matching to first frame
        first_frame_keyframe = keyframes[0]
        transform_to_keyframe, inlier_mask_temp, matches_temp, num_inliers_temp = try_match_to_keyframe(
            current_keypoints,
            current_descriptors,
            first_frame_keyframe,
            feature_extractor,
            sift_ratio_threshold=args.sift_ratio_threshold,
            use_affine=args.use_affine,
            homography_ransac_threshold=args.homography_ransac_threshold,
            homography_confidence=args.homography_confidence,
            homography_max_iters=args.homography_max_iters,
            min_inliers=args.min_inliers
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
                    sift_ratio_threshold=args.sift_ratio_threshold,
                    use_affine=args.use_affine,
                    homography_ransac_threshold=args.homography_ransac_threshold,
                    homography_confidence=args.homography_confidence,
                    homography_max_iters=args.homography_max_iters,
                    min_inliers=args.min_inliers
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
        
        # Log projection results
        print(f'Frame {frame_idx}: matched to keyframe {used_keyframe_idx}, '
              f'inliers={num_inliers}, outliers={num_outliers}, '
              f'projected bbox={projected_bbox}')
    
    print(f'Done! Processed {len(frames_to_process)} frames.')
    print(f'Results saved to {args.output_dir}')


if __name__ == '__main__':
    main()

