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

from tracker import Tracker, plot_rainbow_tracks, save_tracks_video
from tracker.visualization import visualize_single_frame, visualize_bbox_projection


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
        '--fps',
        type=float,
        default=10.0,
        help='Output video FPS (default: 10)'
    )
    parser.add_argument(
        '--point_size',
        type=float,
        default=0.01,
        help='Point size as ratio of minimum image dimension (default: 0.015)'
    )
    parser.add_argument(
        '--linewidth',
        type=float,
        default=1.0,
        help='Line width for trails (default: 1.5)'
    )
    parser.add_argument(
        '--tail_length',
        type=int,
        default=None,
        help='Maximum number of previous frames to show in trail (None = all, default: None)'
    )
    parser.add_argument(
        '--max_frames',
        type=int,
        default=None,
        help='Maximum number of frames to process (None = all, default: None)'
    )
    parser.add_argument(
        '--show_single_frame_vis',
        action='store_true',
        help='Show single frame visualization during processing (requires DISPLAY)'
    )
    parser.add_argument(
        '--save_single_frame_vis',
        action='store_true',
        help='Save single frame visualizations to output directory'
    )
    parser.add_argument(
        '--save_tracks_vis',
        action='store_true',
        help='Save rainbow tracks visualization video to output directory'
    )
    parser.add_argument(
        '--save_bbox_projection_vis',
        action='store_true',
        help='Save bounding box projection visualization video (projects first frame bbox to all frames using homographies)'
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
    
    # Check if DISPLAY is available for showing frames
    display_available = bool(os.environ.get('DISPLAY', '').strip())
    show_frames = args.show_single_frame_vis and display_available
    if args.show_single_frame_vis and not display_available:
        print('Warning: --show_single_frame_vis specified but DISPLAY not available. Skipping display.')
    
    # Create subdirectory for saving single frame visualizations
    if args.save_single_frame_vis:
        frames_subdir = os.path.join(args.output_dir, 'frames')
        os.makedirs(frames_subdir, exist_ok=True)
        print(f'Saving single frame visualizations to {frames_subdir}...')
    
    # Visualize and save frame 0 (initialization frame)
    if show_frames or args.save_single_frame_vis:
        state = tracker.get_current_state()
        vis_frame = visualize_single_frame(
            first_frame,
            state['tracks'],
            state['valid_features'],
            state['frame_idx'],
            state['keyframe_idx'],
            state['num_keypoints'],
            point_size=args.point_size
        )
        
        # Show frame if DISPLAY is available
        if show_frames:
            vis_frame_bgr = cv2.cvtColor(vis_frame, cv2.COLOR_RGB2BGR)
            cv2.imshow('Tracking', vis_frame_bgr)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                return
        
        # Save frame 0
        if args.save_single_frame_vis:
            frame_filename = os.path.join(frames_subdir, f'frame_{state["frame_idx"]:05d}.png')
            vis_frame_bgr = cv2.cvtColor(vis_frame, cv2.COLOR_RGB2BGR)
            cv2.imwrite(frame_filename, vis_frame_bgr)
    
    # Process remaining frames frame-by-frame
    print('Processing frames...')
    for frame_idx, frame in tqdm(frame_gen, total=num_frames - 1, desc="Tracking frames"):
        tracker.process_frame(frame, frame_idx)  # frame_idx is already correct (1, 2, 3, ...)
        
        # Show or save single frame visualization
        if show_frames or args.save_single_frame_vis:
            state = tracker.get_current_state()
            vis_frame = visualize_single_frame(
                frame,
                state['tracks'],
                state['valid_features'],
                state['frame_idx'],
                state['keyframe_idx'],
                state['num_keypoints'],
                point_size=args.point_size
            )
            
            # Show frame if DISPLAY is available
            if show_frames:
                # Convert RGB to BGR for OpenCV display
                vis_frame_bgr = cv2.cvtColor(vis_frame, cv2.COLOR_RGB2BGR)
                cv2.imshow('Tracking', vis_frame_bgr)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            
            # Save frame to subdirectory
            if args.save_single_frame_vis:
                frame_filename = os.path.join(frames_subdir, f'frame_{state["frame_idx"]:05d}.png')
                # Convert RGB to BGR for OpenCV save
                vis_frame_bgr = cv2.cvtColor(vis_frame, cv2.COLOR_RGB2BGR)
                cv2.imwrite(frame_filename, vis_frame_bgr)
    
    # Clean up display windows
    if show_frames:
        cv2.destroyAllWindows()
    
    # Collect all frames for final visualization
    print('Loading all frames for visualization...')
    frames = []
    for _, frame in load_frame_generator(image_files):
        frames.append(frame)
    frames = np.array(frames, dtype=np.uint8)
    
    # Get final results
    print('Collecting tracking results...')
    num_frames_processed = len(tracker.homographies)
    
    # Build tracks array from accumulated tracks
    max_feature_idx = max([ft[0] for ft in tracker.accumulated_tracks], default=-1)
    if max_feature_idx < 0:
        num_features = len(tracker.feature_tracks)
    else:
        num_features = max(max_feature_idx + 1, len(tracker.feature_tracks))
    
    tracks_cropped = np.zeros((num_features, num_frames_processed, 2), dtype=np.float32)
    valid_features = np.zeros((num_features, num_frames_processed), dtype=bool)
    
    # Fill from accumulated tracks
    for feature_idx, frame_idx, point in tracker.accumulated_tracks:
        if feature_idx < num_features and frame_idx < num_frames_processed:
            tracks_cropped[feature_idx, frame_idx] = point
    
    for feature_idx, frame_idx, is_valid in tracker.accumulated_validity:
        if feature_idx < num_features and frame_idx < num_frames_processed:
            valid_features[feature_idx, frame_idx] = is_valid
    
    # Transform coordinates from cropped space to original image space
    print('Transforming coordinates to original image space...')
    tracks_original = np.zeros((num_features, num_frames, 2), dtype=tracks_cropped.dtype)
    
    for frame_idx in range(min(num_frames_processed, num_frames)):
        if frame_idx < len(tracker.bbox_offsets):
            x_offset, y_offset = tracker.bbox_offsets[frame_idx]
            # Transform coordinates
            tracks_original[:, frame_idx, 0] = tracks_cropped[:, frame_idx, 0] + x_offset
            tracks_original[:, frame_idx, 1] = tracks_cropped[:, frame_idx, 1] + y_offset
            
            # Mark invalid features that are outside image bounds
            valid_coords = np.isfinite(tracks_original[:, frame_idx, 0]) & np.isfinite(tracks_original[:, frame_idx, 1])
            in_bounds = (tracks_original[:, frame_idx, 0] >= 0) & (tracks_original[:, frame_idx, 0] < width) & \
                       (tracks_original[:, frame_idx, 1] >= 0) & (tracks_original[:, frame_idx, 1] < height)
            valid_features[:, frame_idx] = valid_features[:, frame_idx] & valid_coords & in_bounds
    
    num_features = tracks_original.shape[0]
    print(f'Tracked {num_features} features across {num_frames} frames')
    print(f'Created {len(tracker.keyframes)} keyframes at indices: {tracker.keyframes}')
    
    # Debug: Check how many valid features we have
    num_valid_per_frame = valid_features.sum(axis=0)
    print(f'Valid features per frame: min={num_valid_per_frame.min()}, max={num_valid_per_frame.max()}, mean={num_valid_per_frame.mean():.1f}')
    print(f'Total valid features: {valid_features.sum()} out of {valid_features.size}')
    
    # Debug: Check track coordinate ranges
    valid_mask = valid_features.any(axis=1)  # Features that are valid in at least one frame
    if valid_mask.sum() > 0:
        valid_tracks = tracks_original[valid_mask]
        print(f'Track coordinate ranges: x=[{valid_tracks[:, :, 0].min():.1f}, {valid_tracks[:, :, 0].max():.1f}], '
              f'y=[{valid_tracks[:, :, 1].min():.1f}, {valid_tracks[:, :, 1].max():.1f}]')
    else:
        print('WARNING: No valid features found! Tracks may not be visible.')
    
    # Visualize tracks with bounding boxes (if requested)
    if args.save_tracks_vis:
        print('Visualizing rainbow tracks with bounding boxes...')
        
        # Compute frame info for info panel
        frame_indices = np.arange(num_frames)
        
        # Compute keyframe index for each frame (most recent keyframe <= frame_idx)
        keyframe_indices = np.zeros(num_frames, dtype=int)
        if tracker.keyframes:
            for frame_idx in range(num_frames):
                # Find the most recent keyframe that is <= frame_idx
                # Since keyframes are sorted, we can iterate backwards
                for kf_idx in reversed(tracker.keyframes):
                    if kf_idx <= frame_idx:
                        keyframe_indices[frame_idx] = kf_idx
                        break
        
        # Compute number of keypoints per frame
        num_keypoints_per_frame = valid_features.sum(axis=0)
        
        video_frames = plot_rainbow_tracks(
            frames,
            tracks_original,
            valid_features,
            point_size=args.point_size,
            linewidth=args.linewidth,
            tail_length=args.tail_length,
            bboxes=tracker.bboxes,
            frame_indices=frame_indices,
            keyframe_indices=keyframe_indices,
            num_keypoints_per_frame=num_keypoints_per_frame
        )
        
        # Save video
        video_output_path = os.path.join(args.output_dir, 'tracks.mp4')
        print(f'Saving video to {video_output_path}...')
        save_tracks_video(video_frames, video_output_path, args.fps)
    
    # Create bbox projection visualization if requested
    if args.save_bbox_projection_vis:
        print('Creating bounding box projection visualization...')
        
        # Check that we have the required data
        if len(tracker.bboxes) == 0:
            print('Warning: No bounding boxes available. Skipping bbox projection visualization.')
        elif len(tracker.homographies) == 0:
            print('Warning: No homographies available. Skipping bbox projection visualization.')
        else:
            # Get first frame's bbox
            first_bbox = tracker.bboxes[0]
            
            # Validate bbox
            if first_bbox is None or len(first_bbox) < 4:
                print('Warning: Invalid first frame bbox. Skipping bbox projection visualization.')
            else:
                # Ensure homographies list matches number of frames
                # Pad with identity matrices if needed, or truncate if too many
                num_frames_processed = len(tracker.homographies)
                valid_homographies = []
                
                for i in range(num_frames):
                    if i < num_frames_processed:
                        h = tracker.homographies[i]
                        if h is None or not isinstance(h, np.ndarray) or h.shape != (3, 3):
                            # Use identity as fallback
                            print(f'Warning: Invalid homography at frame {i}, using identity matrix.')
                            valid_homographies.append(np.eye(3, dtype=np.float32))
                        else:
                            valid_homographies.append(h.astype(np.float32))
                    else:
                        # No homography for this frame, use identity
                        valid_homographies.append(np.eye(3, dtype=np.float32))
                
                # Create visualization
                bbox_projection_frames = visualize_bbox_projection(
                    frames,
                    first_bbox,
                    valid_homographies,
                    tracker.bbox_offsets if hasattr(tracker, 'bbox_offsets') and len(tracker.bbox_offsets) > 0 else None
                )
                
                # Save video
                bbox_projection_path = os.path.join(args.output_dir, 'bbox_projection.mp4')
                print(f'Saving bbox projection video to {bbox_projection_path}...')
                save_tracks_video(bbox_projection_frames, bbox_projection_path, args.fps)
                print(f'Created bbox projection video with {len(bbox_projection_frames)} frames')
    
    # Create video from single frame visualizations if they were saved
    if args.save_single_frame_vis:
        print('Creating video from single frame visualizations...')
        frames_subdir = os.path.join(args.output_dir, 'frames')
        
        # Find all frame image files
        frame_files = glob.glob(os.path.join(frames_subdir, 'frame_*.png'))
        if frame_files:
            # Sort by frame number (extract number from filename)
            def get_frame_number(filename):
                basename = os.path.basename(filename)
                # Extract number from 'frame_XXXXX.png'
                try:
                    return int(basename.split('_')[1].split('.')[0])
                except (IndexError, ValueError):
                    return 0
            
            frame_files.sort(key=get_frame_number)
            
            # Load all frames
            vis_frames = []
            for frame_file in frame_files:
                img = cv2.imread(frame_file)
                if img is not None:
                    # Convert BGR to RGB for consistency
                    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    vis_frames.append(img_rgb)
            
            if vis_frames:
                vis_frames_array = np.array(vis_frames, dtype=np.uint8)
                
                # Save video
                single_frame_video_path = os.path.join(args.output_dir, 'frames.mp4')
                print(f'Saving single frame visualization video to {single_frame_video_path}...')
                save_tracks_video(vis_frames_array, single_frame_video_path, args.fps)
                print(f'Created video with {len(vis_frames)} frames')
            else:
                print('Warning: No valid frame images found to create video')
        else:
            print('Warning: No frame image files found in frames directory')
    
    print('Done!')


if __name__ == '__main__':
    main()
