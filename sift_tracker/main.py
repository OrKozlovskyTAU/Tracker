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

from sift_tracker import SIFTTracker, plot_rainbow_tracks, save_tracks_video
from sift_tracker.visualization import visualize_single_frame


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
        '--output_path',
        type=str,
        default='sift_tracks_output.mp4',
        help='Output video file path (default: sift_tracks_output.mp4)'
    )
    parser.add_argument(
        '--min_features_threshold',
        type=int,
        default=50,
        help='Minimum number of features before creating new keyframe (default: 50)'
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
        default=0.015,
        help='Point size as ratio of minimum image dimension (default: 0.015)'
    )
    parser.add_argument(
        '--linewidth',
        type=float,
        default=1.5,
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
        '--show_single_frame',
        action='store_true',
        help='Show single frame visualization during processing (requires display)'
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
    
    # Get image files
    print('Finding image files...')
    image_files = get_image_files(args.input_dir, args.max_frames)
    num_frames = len(image_files)
    print(f'Found {num_frames} images in {args.input_dir}')
    
    # Initialize tracker
    print(f'Initializing tracker (min_features_threshold={args.min_features_threshold})...')
    tracker = SIFTTracker(min_features_threshold=args.min_features_threshold)
    
    # Initialize with first frame
    print('Initializing tracker with first frame...')
    frame_gen = load_frame_generator(image_files)
    frame_idx, first_frame = next(frame_gen)
    
    if not tracker.initialize(first_frame, args.output_path):
        print("Initialization failed. Exiting.")
        return
    
    height, width = first_frame.shape[:2]
    print(f'Frame size: {width}x{height}')
    
    # Process remaining frames frame-by-frame
    print('Processing frames...')
    for frame_idx, frame in tqdm(frame_gen, total=num_frames - 1, desc="Tracking frames"):
        tracker.process_frame(frame, frame_idx + 1)  # +1 because first frame is index 0
        
        # Optionally show single frame visualization
        if args.show_single_frame:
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
            # Convert RGB to BGR for OpenCV display
            vis_frame_bgr = cv2.cvtColor(vis_frame, cv2.COLOR_RGB2BGR)
            cv2.imshow('Tracking', vis_frame_bgr)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    
    if args.show_single_frame:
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
    
    # Visualize tracks with bounding boxes
    print('Visualizing rainbow tracks with bounding boxes...')
    
    video_frames = plot_rainbow_tracks(
        frames,
        tracks_original,
        valid_features,
        point_size=args.point_size,
        linewidth=args.linewidth,
        tail_length=args.tail_length,
        bboxes=tracker.bboxes
    )
    
    # Save video
    print(f'Saving video to {args.output_path}...')
    save_tracks_video(video_frames, args.output_path, args.fps)
    
    print('Done!')


if __name__ == '__main__':
    main()
