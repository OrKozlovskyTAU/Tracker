"""Main script to run SIFT tracker on a folder of images."""

import argparse
import glob
import os
import sys
from typing import Iterator, Tuple

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm

# Add repo root to path for imports
_script_dir = os.path.dirname(os.path.abspath(__file__))
_repo_root = os.path.dirname(_script_dir)
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)

from tracker import Tracker


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description='SIFT tracker inference on directory of images'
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
        help='Output directory for all results (default: output)'
    )
    parser.add_argument(
        '--min_features_threshold',
        type=int,
        default=30,
        help='Minimum number of features before creating new keyframe (default: 30). Used only if --keyframe_interval is not set.'
    )
    parser.add_argument(
        '--keyframe_interval',
        type=int,
        default=None,
        help='Create keyframes at regular intervals (every Nth frame). If set, overrides threshold-based keyframe creation. (default: None)'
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
        help='SIFT contrast threshold - lower values detect more features (default: 0.04, try 0.02 for more)'
    )
    parser.add_argument(
        '--sift_edge_threshold',
        type=float,
        default=10.0,
        help='SIFT edge threshold - higher values allow more edge-like features (default: 10.0, try 15.0 for more)'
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
        '--use_affine',
        action='store_true',
        help='Use affine transformation instead of full homography (default: False, uses homography)'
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
        '--min_inliers',
        type=int,
        default=30,
        help='Minimum number of inliers required for successful match (default: 30)'
    )
    parser.add_argument(
        '--max_frames',
        type=int,
        default=None,
        help='Maximum number of frames to process (None = all, default: None)'
    )
    return parser.parse_args()


def get_image_files(input_dir: str, max_frames: int = None) -> list:
    """Get list of image files from directory.
    
    Args:
        input_dir: Directory containing input images
        max_frames: Maximum number of frames to process (None = all)
        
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
    
    # Limit number of frames if specified
    if max_frames is not None:
        image_files = image_files[:max_frames]
    
    return image_files


def load_frame_generator(image_files: list) -> Iterator[Tuple[int, np.ndarray]]:
    """Generator that loads frames one at a time.
    
    Args:
        image_files: List of image file paths
        
    Yields:
        Tuple of (frame_index, frame_array) where frame is [H, W, 3], uint8
    """
    first_shape = None
    
    for frame_idx, img_path in enumerate(image_files):
        img = Image.open(img_path).convert('RGB')
        img_array = np.array(img, dtype=np.uint8)
        
        # Resize to match first frame if needed
        if first_shape is None:
            first_shape = img_array.shape[:2]
        elif img_array.shape[:2] != first_shape:
            img_array = cv2.resize(img_array, (first_shape[1], first_shape[0]))
        
        yield frame_idx, img_array


def main():
    """Main function."""
    args = parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    print(f'Output directory: {args.output_dir}')
    
    # Get image files
    print('Finding image files...')
    image_files = get_image_files(args.input_dir, args.max_frames)
    num_frames = len(image_files)
    print(f'Found {num_frames} images in {args.input_dir}')
    
    # Initialize tracker
    print(f'Initializing tracker (min_features_threshold={args.min_features_threshold})...')
    print(f'SIFT parameters: nfeatures={args.sift_nfeatures}, contrast_threshold={args.sift_contrast_threshold}, '
          f'edge_threshold={args.sift_edge_threshold}, sigma={args.sift_sigma}')
    tracker = Tracker(
        min_features_threshold=args.min_features_threshold,
        sift_nfeatures=args.sift_nfeatures,
        sift_contrast_threshold=args.sift_contrast_threshold,
        sift_edge_threshold=args.sift_edge_threshold,
        sift_sigma=args.sift_sigma,
        sift_ratio_threshold=args.sift_ratio_threshold,
        use_affine=args.use_affine,
        homography_ransac_threshold=args.homography_ransac_threshold,
        homography_confidence=args.homography_confidence,
        homography_max_iters=args.homography_max_iters,
        min_inliers=args.min_inliers,
        keyframe_interval=args.keyframe_interval
    )
    
    # Initialize with first frame
    print('Initializing tracker with first frame...')
    frame_gen = load_frame_generator(image_files)
    frame_idx, first_frame = next(frame_gen)
    
    # Path for detection image (used by tracker.initialize)
    detection_image_path = os.path.join(args.output_dir, 'detections.jpg')
    if not tracker.initialize(first_frame, detection_image_path):
        print("Initialization failed. Exiting.")
        return
    
    height, width = first_frame.shape[:2]
    print(f'Frame size: {width}x{height}')
    
    # Process remaining frames frame-by-frame
    print('Processing frames...')
    for frame_idx, frame in tqdm(frame_gen, total=num_frames - 1, desc="Tracking frames"):
        tracker.process_frame(frame, frame_idx)  # frame_idx is already correct (1, 2, 3, ...)
    
    print(f'Created {len(tracker.keyframes)} keyframes')
    print(f'Computed {len(tracker.homographies)} homographies')
    
    print('Done!')


if __name__ == '__main__':
    main()
