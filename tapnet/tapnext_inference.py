# Copyright 2025 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""TAPNext inference script for processing a directory of images."""

import argparse
import glob
import os
import time
from typing import Optional, Tuple

import cv2
import numpy as np
# Import real PyTorch torch before any tapnet imports to avoid shadowing
import sys
import importlib.util

# Add the repo root to sys.path so we can import tapnet
# Get the directory containing this script, go up to tapnet/, then up to repo root
_script_dir = os.path.dirname(os.path.abspath(__file__))
_repo_root = os.path.dirname(_script_dir)  # Go from tapnet/tapnext_inference.py -> tapnet/ -> repo root
if _repo_root not in sys.path:
  sys.path.insert(0, _repo_root)

# Save and remove local torch if it exists and is the wrong one
_local_torch = None
if 'torch' in sys.modules:
  _existing_torch = sys.modules['torch']
  if not hasattr(_existing_torch, 'autograd'):
    # This is the local tapnet.torch, save it and remove from sys.modules
    _local_torch = sys.modules.pop('torch')

# Find the real PyTorch torch in conda environment's site-packages
_original_path = sys.path[:]
# Prioritize conda environment site-packages and remove tapnet from path
conda_site_packages = [p for p in sys.path if 'Anaconda3' in p or 'conda' in p or 'envs' in p]
other_paths = [p for p in sys.path if p not in conda_site_packages and 'tapnet' not in p]
sys.path = conda_site_packages + other_paths

try:
  import torch
  # Verify we got the real torch
  if not hasattr(torch, 'autograd'):
    raise ImportError("Failed to import real PyTorch")
finally:
  # Restore original path and ensure repo root is included
  sys.path = _original_path
  if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)

# Restore the local torch module with its proper name if we saved it
if _local_torch is not None:
  sys.modules['tapnet.torch'] = _local_torch

from PIL import Image

from tapnet.tapnext.tapnext_torch import TAPNext
from tapnet.tapnext.tapnext_torch_utils import restore_model_from_jax_checkpoint
from tapnet.utils.viz_utils import plot_tracks_tails_simple


def parse_args():
  """Parse command-line arguments."""
  parser = argparse.ArgumentParser(
      description='TAPNext inference on directory of images'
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
      default='output.mp4',
      help='Output video file path (default: output.mp4)'
  )
  parser.add_argument(
      '--checkpoint_path',
      type=str,
      default='/home/dcor/orkozlovsky/repos/tapnet/checkpoints/bootstapnext_ckpt.npz',
      help='Path to checkpoint (default: tapnet/checkpoints/bootstapnext_ckpt.npz)'
  )
  parser.add_argument(
      '--num_points',
      type=int,
      default=10,
      help='Number of random query points (default: 10, used when --grid is not specified)'
  )
  parser.add_argument(
      '--grid',
      type=str,
      default=None,
      help='Grid pattern as "H,W" (e.g., "5,5" for 5x5 grid = 25 points). If specified, overrides --num_points'
  )
  parser.add_argument(
      '--image_size',
      type=str,
      default='256,256',
      help='Model input size as "H,W" (default: 256,256)'
  )
  parser.add_argument(
      '--fps',
      type=float,
      default=10.0,
      help='Output video FPS (default: 10)'
  )
  parser.add_argument(
      '--save_frames',
      action='store_true',
      help='Also save individual annotated frames'
  )
  return parser.parse_args()


def load_images_from_directory(
    input_dir: str, image_size: Tuple[int, int]
) -> np.ndarray:
  """Load images from directory and preprocess.

  Args:
    input_dir: Directory containing input images
    image_size: Target image size (height, width)

  Returns:
    frames: [num_frames, height, width, 3], np.uint8, [0, 255]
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

  print(f'Loading {len(image_files)} images from {input_dir}...')

  frames = []
  for img_path in image_files:
    img = Image.open(img_path).convert('RGB')
    img = img.resize((image_size[1], image_size[0]), Image.Resampling.LANCZOS)
    img_array = np.array(img, dtype=np.uint8)
    frames.append(img_array)

  return np.array(frames, dtype=np.uint8)


def preprocess_frames(frames: np.ndarray) -> torch.Tensor:
  """Preprocess frames to model inputs.

  Args:
    frames: [num_frames, height, width, 3], [0, 255], np.uint8

  Returns:
    frames: [1, num_frames, height, width, 3], [-1, 1], torch.float32
  """
  frames = frames.astype(np.float32)
  frames = frames / 255.0 * 2.0 - 1.0
  frames = torch.from_numpy(frames)
  frames = frames.unsqueeze(0)  # Add batch dimension
  return frames


def generate_query_points(
    num_points: Optional[int],
    grid: Optional[Tuple[int, int]],
    image_size: Tuple[int, int],
) -> np.ndarray:
  """Generate query points on first frame.

  Args:
    num_points: Number of random points (used if grid is None)
    grid: Grid pattern as (grid_h, grid_w) (overrides num_points if specified)
    image_size: Image size (height, width)

  Returns:
    query_points: [num_points, 3] where each point is [t, y, x] (t=0 for first frame)
  """
  height, width = image_size

  if grid is not None:
    # Grid-based sampling
    grid_h, grid_w = grid
    y_coords = np.linspace(0, height - 1, grid_h, dtype=np.float32)
    x_coords = np.linspace(0, width - 1, grid_w, dtype=np.float32)
    yy, xx = np.meshgrid(y_coords, x_coords, indexing='ij')
    points_y = yy.flatten()
    points_x = xx.flatten()
    num_points = grid_h * grid_w
    print(f'Generating {num_points} query points in {grid_h}x{grid_w} grid')
  else:
    # Random sampling
    points_y = np.random.randint(0, height, size=num_points).astype(np.float32)
    points_x = np.random.randint(0, width, size=num_points).astype(np.float32)
    print(f'Generating {num_points} random query points')

  # Format: [t, y, x] where t=0 for first frame
  query_points = np.stack(
      [np.zeros(num_points), points_y, points_x], axis=-1
  ).astype(np.float32)

  return query_points


def run_inference(
    model: TAPNext,
    video: torch.Tensor,
    query_points: torch.Tensor,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, float]:
  """Run online inference on video.

  Args:
    model: TAPNext model
    video: [1, num_frames, height, width, 3], [-1, 1], torch.float32
    query_points: [1, num_points, 3], torch.float32
    device: Device to run inference on

  Returns:
    tracks: [num_points, num_frames, 2] (coordinates from model)
    visibles: [num_points, num_frames] (bool)
    processing_fps: Processing FPS
  """
  model.eval()
  num_frames = video.shape[1]
  num_points = query_points.shape[1]

  video = video.to(device)
  query_points = query_points.to(device)

  tracks = []
  visibles = []

  start_time = time.time()

  with torch.no_grad():
    # First frame: initialize state
    pred_tracks, track_logits, visible_logits, tracking_state = model(
        video=video[:, :1], query_points=query_points
    )
    # visible_logits > 0 means visible
    pred_visible = visible_logits > 0

    tracks_list = [pred_tracks.cpu()]  # [b, t, num_points, 2] where t=1
    visibles_list = [pred_visible.cpu()]  # [b, t, num_points, 1] where t=1

    # Subsequent frames: use state
    for frame_idx in range(1, num_frames):
      (
          curr_tracks,
          curr_track_logits,
          curr_visible_logits,
          tracking_state,
      ) = model(video=video[:, frame_idx : frame_idx + 1], state=tracking_state)
      curr_visible = curr_visible_logits > 0

      tracks_list.append(curr_tracks.cpu())  # [b, t, num_points, 2] where t=1
      visibles_list.append(curr_visible.cpu())  # [b, t, num_points, 1] where t=1

  elapsed_time = time.time() - start_time
  processing_fps = num_frames / elapsed_time if elapsed_time > 0 else 0.0

  # Concatenate all frames: [b, num_frames, num_points, 2]
  tracks_tensor = torch.cat(tracks_list, dim=1)
  visibles_tensor = torch.cat(visibles_list, dim=1)

  # Transpose to [b, num_points, num_frames, 2] and squeeze batch dimension
  tracks = tracks_tensor.transpose(1, 2)[0].numpy()  # [num_points, num_frames, 2]
  visibles = visibles_tensor.transpose(1, 2)[0].squeeze(-1).numpy()  # [num_points, num_frames]

  return tracks, visibles, processing_fps


def visualize_tracks(
    frames: np.ndarray,
    tracks: np.ndarray,
    visibles: np.ndarray,
    processing_fps: float,
) -> np.ndarray:
  """Visualize tracks on frames with FPS overlay using rainbow tracks.

  Args:
    frames: [num_frames, height, width, 3], np.uint8, [0, 255]
    tracks: [num_points, num_frames, 2] (coordinates from model, in [y, x] format)
    visibles: [num_points, num_frames] (bool, True means visible)
    processing_fps: Processing FPS to display

  Returns:
    video: [num_frames, height, width, 3], np.uint8, [0, 255]
  """
  # Convert tracks to [x, y] format for plot_tracks_tails_simple
  # Model outputs are in [y, x] format, so swap to [x, y]
  point_tracks = tracks[..., ::-1]  # Swap to [x, y] format

  # Convert visibles to occluded format (1 = occluded, 0 = visible)
  # plot_tracks_tails_simple expects occluded where 1 means occluded
  occluded = (1 - visibles.astype(np.float32)).astype(np.float32)

  # Use plot_tracks_tails_simple for rainbow track visualization
  # point_size is a ratio of the minimum image dimension (default: 0.015 = 1.5%)
  video = plot_tracks_tails_simple(
      frames, point_tracks, occluded, point_size=0.015, linewidth=1.5
  )

  return video


def save_video(
    video: np.ndarray, output_path: str, fps: float
) -> None:
  """Save video using cv2.VideoWriter.

  Args:
    video: [num_frames, height, width, 3], np.uint8, [0, 255]
    output_path: Output video file path
    fps: Output video FPS
  """
  num_frames, height, width = video.shape[:3]

  # Determine codec based on file extension
  if output_path.endswith('.mp4'):
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
  elif output_path.endswith('.avi'):
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
  else:
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')

  out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

  for t in range(num_frames):
    # Convert RGB to BGR for OpenCV
    frame_bgr = cv2.cvtColor(video[t], cv2.COLOR_RGB2BGR)
    out.write(frame_bgr)

  out.release()
  print(f'Saved video to {output_path}')


def save_frames(
    video: np.ndarray, output_dir: str
) -> None:
  """Save individual annotated frames.

  Args:
    video: [num_frames, height, width, 3], np.uint8, [0, 255]
    output_dir: Output directory for frames
  """
  os.makedirs(output_dir, exist_ok=True)

  for t in range(video.shape[0]):
    frame_path = os.path.join(output_dir, f'frame_{t:05d}.png')
    frame_rgb = video[t]
    frame_img = Image.fromarray(frame_rgb)
    frame_img.save(frame_path)

  print(f'Saved {video.shape[0]} frames to {output_dir}')


def main():
  """Main function."""
  args = parse_args()

  # Parse image size
  image_size = tuple(map(int, args.image_size.split(',')))
  if len(image_size) != 2:
    raise ValueError(f'Invalid image_size: {args.image_size}. Expected "H,W"')

  # Parse grid if specified
  grid = None
  if args.grid:
    grid = tuple(map(int, args.grid.split(',')))
    if len(grid) != 2:
      raise ValueError(f'Invalid grid: {args.grid}. Expected "H,W"')

  # Load images
  print('Loading images...')
  frames = load_images_from_directory(args.input_dir, image_size)
  num_frames, height, width = frames.shape[:3]
  print(f'Loaded {num_frames} frames of size {width}x{height}')

  # Preprocess frames
  print('Preprocessing frames...')
  video_tensor = preprocess_frames(frames)

  # Generate query points
  query_points_np = generate_query_points(
      args.num_points if grid is None else None, grid, (height, width)
  )
  query_points_tensor = torch.from_numpy(query_points_np).unsqueeze(0)  # [1, num_points, 3]

  # Initialize model
  print('Initializing model...')
  device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
  print(f'Using device: {device}')

  model = TAPNext(image_size=(height, width))
  print(f'Loading checkpoint from {args.checkpoint_path}...')
  model = restore_model_from_jax_checkpoint(model, args.checkpoint_path)
  model = model.to(device)
  model.eval()

  # Run inference
  print('Running inference...')
  tracks, visibles, processing_fps = run_inference(
      model, video_tensor, query_points_tensor, device
  )
  print(f'Processing FPS: {processing_fps:.2f}')

  # Visualize
  print('Visualizing tracks...')
  video = visualize_tracks(frames, tracks, visibles, processing_fps)

  # Save video
  print(f'Saving video to {args.output_path}...')
  save_video(video, args.output_path, args.fps)

  # Save frames if requested
  if args.save_frames:
    frames_dir = args.output_path.rsplit('.', 1)[0] + '_frames'
    save_frames(video, frames_dir)

  print('Done!')


if __name__ == '__main__':
  main()

