"""Script for projecting bbox from first frame to subsequent frames using SIFT feature matching."""

import argparse
import glob
import os
import sys
from typing import List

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
from tracker.utils import project_bbox_corners
from tracker.visualization import visualize_bbox_projection, save_video, draw_bbox, create_sidebyside_with_info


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
        default=1,
        help='Keyframe interval - create a new keyframe every Nth frame (default: 1)'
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
        default=0.02,
        help='SIFT contrast threshold - lower values detect more features (default: 0.02)'
    )
    parser.add_argument(
        '--sift_edge_threshold',
        type=float,
        default=15.0,
        help='SIFT edge threshold - higher values allow more edge-like features (default: 15.0)'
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
        default=10.0,
        help='RANSAC reprojection threshold for homography computation (default: 10.0)'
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
        default=20000,
        help='Maximum number of RANSAC iterations for homography computation (default: 20000)'
    )
    parser.add_argument(
        '--use_affine',
        action='store_true',
        help='Use affine transformation instead of full homography (default: True, uses affine)'
    )
    parser.add_argument(
        '--use_homography',
        action='store_false',
        dest='use_affine',
        help='Use full homography transformation instead of affine (overrides --use_affine)'
    )
    parser.add_argument(
        '--min_inliers',
        type=int,
        default=70,
        help='Minimum number of inliers required for successful match (default: 70)'
    )
    parser.add_argument(
        '--fps',
        type=float,
        default=10.0,
        help='Frames per second for output video (default: 10.0)'
    )
    parser.add_argument(
        '--save_projection',
        action='store_true',
        help='Save bbox projection images with info panel (default: False)'
    )
    parser.add_argument(
        '--save_sidebyside',
        action='store_true',
        help='Save side-by-side visualization images with info panel (default: False)'
    )
    parser.add_argument(
        '--save_video',
        action='store_true',
        default=True,
        help='Save video from projection frames (default: True)'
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
    
    # Set default for use_affine to True (default behavior)
    # --use_homography sets it to False, --use_affine sets it to True
    # If neither is provided, default to True
    if '--use_homography' not in sys.argv and '--use_affine' not in sys.argv:
        args.use_affine = True
    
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
    
    # Initialize tracker with all parameters
    print(f'Initializing tracker with model: {args.yolo_model}')
    print(f'SIFT parameters: nfeatures={args.sift_nfeatures}, contrast_threshold={args.sift_contrast_threshold},')
    print(f'  edge_threshold={args.sift_edge_threshold}, sigma={args.sift_sigma},')
    print(f'  ratio_threshold={args.sift_ratio_threshold}')
    transform_type = 'affine' if args.use_affine else 'homography'
    print(f'Using {transform_type} transformation with parameters:')
    print(f'  ransac_threshold={args.homography_ransac_threshold},')
    print(f'  confidence={args.homography_confidence},')
    print(f'  max_iters={args.homography_max_iters}')
    
    tracker = Tracker(
        yolo_model_path=args.yolo_model,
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
        keyframe_interval=args.n_frames  # Use n_frames for keyframe interval
    )
    
    # Initialize with first frame
    print('Processing first frame...')
    first_frame = load_image(image_files[0])
    print(f'First frame size: {first_frame.shape[1]}x{first_frame.shape[0]}')
    
    detection_image_path = os.path.join(args.output_dir, 'detections.jpg')
    if not tracker.initialize(first_frame, detection_image_path):
        print('Initialization failed. Exiting.')
        return
    
    first_bbox = tracker.bboxes[0]
    print(f'Selected first detected objec')
    print(f'Initialized tracker with first frame (frame 0)')
    
    # Process all frames
    print(f'Processing all {num_frames} frames...')
    
    for frame_idx in tqdm(range(1, num_frames), desc="Processing frames"):
        # Load current frame
        current_frame = load_image(image_files[frame_idx])
        
        # Process frame using tracker - it handles YOLO tracking, SIFT matching, and homography computation
        first_to_current = tracker.track_frame(current_frame, frame_idx)
        if first_to_current is None:
            print(f'Warning: Failed to process frame {frame_idx}. Skipping.')
            continue
        
        # Project bbox from first frame to current frame
        projected_bbox = project_bbox_corners(first_bbox, first_to_current)
        
    print(f'Done! Processed {num_frames} frames.')
    print(f'Created {len(tracker.keyframes)} keyframes')
    
    # Load all frames for visualization
    print('Loading all frames...')
    all_frames = []
    for frame_idx in range(num_frames):
        frame = load_image(image_files[frame_idx])
        all_frames.append(frame)
    all_frames = np.array(all_frames, dtype=np.uint8)
    
    # Create visualization using visualization module
    # Get frame_stats from tracker (ensure it's properly sized)
    frame_stats = tracker.frame_stats
    # Pad frame_stats if needed to match num_frames
    while len(frame_stats) < num_frames:
        # Use last stats or create default
        if len(frame_stats) > 0:
            frame_stats.append(frame_stats[-1].copy())
            frame_stats[-1]['frame_idx'] = len(frame_stats) - 1
        else:
            frame_stats.append({
                'frame_idx': len(frame_stats),
                'keyframe_idx': 0,
                'num_inliers': 0,
                'num_outliers': 0,
                'matches': [],
                'inlier_mask': np.array([], dtype=bool),
                'keyframe_keypoints': [],
                'current_keypoints': []
            })
    
    # Save bbox projection images with info panel if requested
    if args.save_projection or args.save_video:
        print('Creating bbox projection visualization with info panel...')
        video_frames = visualize_bbox_projection(
            all_frames,
            first_bbox,
            tracker.homographies,
            bbox_color=(0, 255, 255),  # Cyan in BGR
            line_thickness=2,
            frame_stats=frame_stats
        )
        
        if args.save_projection:
            print('Saving individual projection frame visualizations...')
            frames_subdir = os.path.join(args.output_dir, 'projection_frames')
            os.makedirs(frames_subdir, exist_ok=True)
        
            for frame_idx in tqdm(range(num_frames), desc="Saving projection frames"):
                vis_frame = video_frames[frame_idx]
                frame_filename = os.path.join(frames_subdir, f'frame_{frame_idx:05d}_projection.png')
                
                # Convert RGB to BGR for saving with OpenCV
                vis_frame_bgr = cv2.cvtColor(vis_frame, cv2.COLOR_RGB2BGR)
                cv2.imwrite(frame_filename, vis_frame_bgr)
            
            print(f'Saved {num_frames} projection frame visualizations to {frames_subdir}')

        if args.save_video:
            print('Creating video from projection frames...')
            video_path = os.path.join(args.output_dir, 'bbox_projection.mp4')
            save_video(video_frames, video_path, args.fps)
            print(f'Video saved to {video_path}')

    # Save side-by-side visualization images with info panel if requested
    if args.save_sidebyside:
        print('Creating side-by-side visualization with info panel...')
        sidebyside_frames = create_sidebyside_with_info(
            all_frames,
            tracker.keyframes,
            frame_stats,
            first_bbox,
            tracker.homographies,
            bbox_color=(0, 255, 255),  # Cyan in BGR
            line_thickness=2
        )
        
        print('Saving individual side-by-side frame visualizations...')
        sidebyside_subdir = os.path.join(args.output_dir, 'sidebyside_frames')
        os.makedirs(sidebyside_subdir, exist_ok=True)
        
        for frame_idx in tqdm(range(num_frames), desc="Saving side-by-side frames"):
            vis_frame = sidebyside_frames[frame_idx]
            frame_filename = os.path.join(sidebyside_subdir, f'frame_{frame_idx:05d}_sidebyside.png')
            
            # Convert RGB to BGR for saving with OpenCV
            vis_frame_bgr = cv2.cvtColor(vis_frame, cv2.COLOR_RGB2BGR)
            cv2.imwrite(frame_filename, vis_frame_bgr)
        
        print(f'Saved {num_frames} side-by-side frame visualizations to {sidebyside_subdir}')

if __name__ == '__main__':
    main()

