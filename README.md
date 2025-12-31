# Tracker - Bounding Box Projection

This project tracks objects across video frames using SIFT feature matching and YOLO object detection, projecting bounding boxes from the first frame to subsequent frames.

## Installation

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Usage

Run the bounding box projection script:

```bash
python tracker/bbox_projection.py --input_dir <path_to_images> [OPTIONS]
```

### Basic Example

```bash
python tracker/bbox_projection.py --input_dir ./images --output_dir ./output
```

## Parameters

### Required Parameters

- **`--input_dir`**: Directory containing input images (jpg, jpeg, png, bmp, tiff formats)

### Optional Parameters

#### Output Configuration

- **`--output_dir`** (default: `output`): Output directory for result images and videos
- **`--fps`** (default: `10.0`): Frames per second for output video
- **`--save_projection`**: Save individual bbox projection frame visualizations with info panel
- **`--save_sidebyside`**: Save side-by-side visualization images with info panel (shows keyframe vs current frame with feature matches)
- **`--save_video`** (default: `True`): Save video from projection frames

#### Frame Processing

- **`--n_frames`** (default: `1`): Keyframe interval - create a new keyframe every Nth frame. All frames are processed, but keyframes are created at this interval for more robust tracking.

#### YOLO Model

- **`--yolo_model`** (default: `yolo11n.pt`): Path to YOLO model file. The model will be automatically downloaded if not found locally.

#### SIFT Feature Detection Parameters

- **`--sift_nfeatures`** (default: `0`): Maximum number of SIFT features to retain. `0` = unlimited. Lower values reduce computation but may miss important features.
- **`--sift_contrast_threshold`** (default: `0.02`): Threshold to filter out weak features in low-contrast regions. **Lower values detect more features** (more sensitive). Increase if too many weak features are detected.
- **`--sift_edge_threshold`** (default: `15.0`): Threshold to filter out edge-like features. **Higher values allow more edge-like features**. Decrease if too many edge features are detected.
- **`--sift_sigma`** (default: `1.6`): Gaussian sigma for the initial octave. Controls the amount of smoothing in the first octave. Typically kept at default.

#### Feature Matching Parameters

- **`--sift_ratio_threshold`** (default: `0.75`): Ratio threshold for Lowe's ratio test in feature matching. Lower values (e.g., 0.6) are more strict and produce fewer but higher-quality matches. Higher values (e.g., 0.85) produce more matches but may include more false matches.

#### Homography/Affine Transformation Parameters

- **`--use_affine`** (default: `True`): Use affine transformation instead of full homography. Affine preserves parallel lines and is faster but less flexible. Use when objects don't have significant perspective changes. Use `--use_homography` to override and use full homography.
- **`--homography_ransac_threshold`** (default: `10.0`): RANSAC reprojection threshold in pixels. Maximum allowed distance for a point to be considered an inlier. **Lower values are stricter** (fewer inliers but higher quality). Increase if too many valid matches are rejected.
- **`--homography_confidence`** (default: `0.99`): Confidence level for RANSAC homography computation (0.0 to 1.0). Higher values require more iterations but produce more reliable results.
- **`--homography_max_iters`** (default: `20000`): Maximum number of RANSAC iterations. More iterations improve robustness but increase computation time.

#### Tracking Quality Parameters

- **`--min_inliers`** (default: `70`): Minimum number of inliers required for successful match. If fewer inliers are found, tracking fails and the previous homography is reused. Increase for stricter tracking quality, decrease to allow tracking with fewer features.

## Output Files

The script generates the following outputs in the specified `--output_dir`:

- **`bbox_projection.mp4`**: Video showing bounding box projection across all frames (if `--save_video` is enabled)
- **`detections.jpg`**: First frame with detected objects (if multiple objects detected, used for manual selection)
- **`projection_frames/`**: Individual frame visualizations with projected bbox and info panel (if `--save_projection` is enabled)
- **`sidebyside_frames/`**: Side-by-side visualizations showing keyframe vs current frame with feature matches (if `--save_sidebyside` is enabled)

## Tips for Parameter Tuning

- **Too few matches**: Decrease `--sift_contrast_threshold`, increase `--sift_nfeatures`, or increase `--sift_ratio_threshold`
- **Too many false matches**: Increase `--sift_ratio_threshold` or `--homography_ransac_threshold`
- **Tracking fails frequently**: Decrease `--min_inliers` or increase `--homography_ransac_threshold`
- **Fast processing**: Use `--use_affine`, decrease `--sift_nfeatures`, decrease `--homography_max_iters`.

