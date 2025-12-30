"""SIFT-based point tracker implementation with YOLO integration."""

import cv2
import numpy as np
from typing import Dict, List, Optional, Tuple

from tracker.sift_features import SIFTFeatureExtractor
from tracker.utils import compute_homography, compute_affine, filter_keypoints_by_bbox, project_bbox_corners
from tracker.yolo_tracker import YOLOTracker
from tracker.keyframes import Keyframe, try_match_to_keyframe


class Tracker:
    """SIFT-based point tracker with keyframe management, YOLO integration, and homography computation."""
    
    def __init__(
        self,
        min_features_threshold: int = 50,
        yolo_model_path: str = "yolo11n.pt",
        sift_nfeatures: int = 0,
        sift_contrast_threshold: float = 0.04,
        sift_edge_threshold: float = 10.0,
        sift_sigma: float = 1.6,
        sift_ratio_threshold: float = 0.75,
        use_affine: bool = False,
        homography_ransac_threshold: float = 5.0,
        homography_confidence: float = 0.99,
        homography_max_iters: int = 2000,
        min_inliers: int = 30,
        keyframe_interval: Optional[int] = None
    ):
        """Initialize SIFT tracker with YOLO integration.
        
        Args:
            min_features_threshold: Minimum number of features required before creating new keyframe
            yolo_model_path: Path to YOLO model file
            sift_nfeatures: Maximum number of SIFT features to retain (0 = unlimited, default: 0)
            sift_contrast_threshold: SIFT contrast threshold - lower values detect more features (default: 0.04)
            sift_edge_threshold: SIFT edge threshold - higher values allow more edge-like features (default: 10.0)
            sift_sigma: SIFT Gaussian sigma for initial octave (default: 1.6)
            sift_ratio_threshold: Ratio threshold for Lowe's ratio test in feature matching (default: 0.75)
            use_affine: If True, use affine transformation; if False, use homography (default: False)
            homography_ransac_threshold: RANSAC reprojection threshold (default: 5.0)
            homography_confidence: Confidence level for RANSAC (default: 0.99)
            homography_max_iters: Maximum number of RANSAC iterations (default: 2000)
            min_inliers: Minimum number of inliers required for successful match (default: 30)
            keyframe_interval: If set, create keyframes at regular intervals (every Nth frame).
                               If None, use threshold-based keyframe creation (default: None)
        """
        self.min_features_threshold = min_features_threshold
        self.sift_ratio_threshold = sift_ratio_threshold
        self.use_affine = use_affine
        self.homography_ransac_threshold = homography_ransac_threshold
        self.homography_confidence = homography_confidence
        self.homography_max_iters = homography_max_iters
        self.min_inliers = min_inliers
        self.keyframe_interval = keyframe_interval
        
        # Initialize feature extractor with configurable parameters
        self.feature_extractor = SIFTFeatureExtractor(
            nfeatures=sift_nfeatures,
            contrast_threshold=sift_contrast_threshold,
            edge_threshold=sift_edge_threshold,
            sigma=sift_sigma
        )
        
        # Initialize YOLO tracker
        self.yolo_tracker = YOLOTracker(yolo_model_path)
        
        # Reference frame (first frame)
        self.reference_frame = None
        self.reference_keypoints = None
        self.reference_descriptors = None
        
        # Current keyframe
        self.current_keyframe_idx = 0
        self.current_keyframe = None
        self.current_keyframe_keypoints = None
        self.current_keyframe_descriptors = None
        
        # Tracking state - use Keyframe objects
        self.keyframes: List[Keyframe] = []
        self.homographies: List[np.ndarray] = []  # Homographies from each frame to reference
        
        # Store keyframe-to-reference homographies for retrieval
        self.keyframe_to_ref_homographies: Dict[int, np.ndarray] = {}
        
        # YOLO tracking state
        self.current_bbox: Optional[np.ndarray] = None
        self.current_track_id: Optional[int] = None
        self.bboxes: List[np.ndarray] = []
        
        # Current frame index for state access
        self.current_frame_idx = 0
    
    def initialize(self, first_frame: np.ndarray, output_path: str = "output.mp4") -> bool:
        """Initialize tracker with object selection from first frame.
        
        Args:
            first_frame: First frame [H, W, 3], RGB format
            output_path: Path for saving detection image if needed
            
        Returns:
            True if initialization successful, False otherwise
        """
        # Run YOLO detection on first frame
        results = self.yolo_tracker.model.predict(first_frame, verbose=False)
        result = results[0]
        
        if result.boxes is None or len(result.boxes) == 0:
            return False
        
        # Automatically select first detected object if only one, otherwise use interactive selection
        boxes_xywh = result.boxes.xywh.cpu().numpy()
        if len(boxes_xywh) == 1:
            # Only one object detected, automatically select it
            from tracker.yolo_tracker import xywh_to_xyxy
            initial_bbox = xywh_to_xyxy(boxes_xywh[0])
            selected_box_idx = 0
        else:
            # Multiple objects, use interactive selection
            selection = self.yolo_tracker.select_object_interactive(first_frame, output_path)
            if selection is None:
                return False
            selected_box_idx, initial_bbox = selection
        
        self.current_bbox = initial_bbox.copy()
        self.bboxes.append(initial_bbox.copy())
        
        # Initialize reference with full frame (bbox filtering happens in initialize_reference)
        self.initialize_reference(first_frame, initial_bbox)
        self.current_frame_idx = 0
        
        return True
    
    def initialize_reference(self, frame: np.ndarray, bbox: np.ndarray) -> None:
        """Initialize reference frame with SIFT features filtered by bbox.
        
        Args:
            frame: First frame as numpy array [H, W, 3], RGB format
            bbox: Bounding box in xyxy format [x1, y1, x2, y2]
        """
        # Detect SIFT features from full frame
        all_keypoints, all_descriptors = self.feature_extractor.detect_and_compute(frame)
        
        if all_descriptors is None or len(all_keypoints) == 0:
            raise ValueError("No SIFT features detected in reference frame")
        
        # Filter keypoints by bbox
        keypoints, descriptors = filter_keypoints_by_bbox(all_keypoints, all_descriptors, bbox)
        
        if descriptors is None or len(keypoints) == 0:
            raise ValueError("No SIFT features found inside bbox in reference frame")
        
        # Convert to grayscale if needed for storage
        if len(frame.shape) == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        else:
            gray = frame.copy()
        
        self.reference_frame = gray.copy()
        self.reference_keypoints = keypoints
        self.reference_descriptors = descriptors
        
        # Create first keyframe using Keyframe dataclass
        identity_homography = np.eye(3, dtype=np.float32)
        first_keyframe = Keyframe(
            frame_idx=0,
            keypoints=keypoints,
            descriptors=descriptors,
            bbox=bbox.copy(),
            homography_to_first=identity_homography,
            projected_bbox=bbox.copy()
        )
        
        self.keyframes = [first_keyframe]
        self.current_keyframe_idx = 0
        
        # Initialize homography (identity for reference frame)
        identity_homography = np.eye(3, dtype=np.float32)
        self.homographies = [identity_homography]
        self.keyframe_to_ref_homographies[0] = identity_homography
    
    def process_frame(self, frame: np.ndarray, frame_idx: int) -> bool:
        """Process a single frame: YOLO tracking → full-frame SIFT tracking with keyframe matching.
        
        Args:
            frame: Frame to process [H, W, 3], RGB format
            frame_idx: Index of the current frame
            
        Returns:
            True if processing successful, False otherwise
        """
        self.current_frame_idx = frame_idx
        
        # Track object with YOLO
        self.current_bbox, self.current_track_id = self.yolo_tracker.track_frame(
            frame, frame_idx, self.current_bbox, self.current_track_id
        )
        
        if self.current_bbox is None:
            # Object lost, use previous bbox if available
            if len(self.bboxes) > 0:
                self.current_bbox = self.bboxes[-1].copy()
            else:
                return False
        
        self.bboxes.append(self.current_bbox.copy())
        
        # Extract SIFT features from full frame
        all_keypoints, all_descriptors = self.feature_extractor.detect_and_compute(frame)
        
        if all_descriptors is None or len(all_keypoints) == 0:
            # If tracking fails, use previous homography
            if len(self.homographies) > 0:
                self.homographies.append(self.homographies[-1].copy())
            else:
                self.homographies.append(np.eye(3, dtype=np.float32))
            return True
        
        # Filter keypoints by bbox
        current_keypoints, current_descriptors = filter_keypoints_by_bbox(
            all_keypoints, all_descriptors, self.current_bbox
        )
        
        if current_descriptors is None or len(current_keypoints) == 0:
            # If tracking fails, use previous homography
            if len(self.homographies) > 0:
                self.homographies.append(self.homographies[-1].copy())
            else:
                self.homographies.append(np.eye(3, dtype=np.float32))
            return True
        
        # Try matching to keyframes using try_match_to_keyframe
        transform = None
        used_keyframe_idx = 0
        num_inliers = 0
        
        # First attempt: Try matching to first frame
        first_keyframe = self.keyframes[0]
        transform_to_keyframe, _, _, num_inliers_first = try_match_to_keyframe(
            current_keypoints,
            current_descriptors,
            first_keyframe,
            self.feature_extractor,
            sift_ratio_threshold=self.sift_ratio_threshold,
            use_affine=self.use_affine,
            homography_ransac_threshold=self.homography_ransac_threshold,
            homography_confidence=self.homography_confidence,
            homography_max_iters=self.homography_max_iters,
            min_inliers=self.min_inliers
        )
        
        if transform_to_keyframe is not None and num_inliers_first >= self.min_inliers:
            # Success with first frame
            transform = transform_to_keyframe
            used_keyframe_idx = 0
            num_inliers = num_inliers_first
        else:
            # Fallback: Try keyframes in reverse order (most recent first)
            success = False
            for keyframe in reversed(self.keyframes[1:]):  # Skip first frame (already tried)
                transform_to_keyframe, _, _, num_inliers_kf = try_match_to_keyframe(
                    current_keypoints,
                    current_descriptors,
                    keyframe,
                    self.feature_extractor,
                    sift_ratio_threshold=self.sift_ratio_threshold,
                    use_affine=self.use_affine,
                    homography_ransac_threshold=self.homography_ransac_threshold,
                    homography_confidence=self.homography_confidence,
                    homography_max_iters=self.homography_max_iters,
                    min_inliers=self.min_inliers
                )
                
                if transform_to_keyframe is not None and num_inliers_kf >= self.min_inliers:
                    # Success with this keyframe - chain homography to first frame
                    # transform_to_keyframe maps keyframe_points -> current_points (H_keyframe_to_current)
                    # keyframe.homography_to_first maps keyframe_points -> first_points (H_keyframe_to_first)
                    # To get H_first_to_current: 
                    #   H_first_to_current = H_keyframe_to_current @ inv(H_keyframe_to_first)
                    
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
                    used_keyframe_idx = keyframe.frame_idx
                    num_inliers = num_inliers_kf
                    success = True
                    break
            
            if not success:
                # If tracking fails, use previous homography
                if len(self.homographies) > 0:
                    self.homographies.append(self.homographies[-1].copy())
                else:
                    self.homographies.append(np.eye(3, dtype=np.float32))
                return True
        
        # Project bbox from first frame to current frame
        first_bbox = self.bboxes[0]
        projected_bbox = project_bbox_corners(first_bbox, transform)
        
        # Check if we need to create a new keyframe
        should_create_keyframe = False
        if self.keyframe_interval is not None:
            # Interval-based: create keyframe at regular intervals
            if frame_idx % self.keyframe_interval == 0 and frame_idx > 0:
                should_create_keyframe = True
        else:
            # Threshold-based: create keyframe when inliers drop below threshold
            if num_inliers < self.min_features_threshold and len(self.keyframes) > 0:
                should_create_keyframe = True
        
        if should_create_keyframe:
            # Create new keyframe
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
                bbox=self.current_bbox.copy(),
                homography_to_first=current_to_first,
                projected_bbox=projected_bbox.copy()
            )
            self.keyframes.append(new_keyframe)
            self.current_keyframe_idx = frame_idx
        
        # Compute homography from current frame to reference (first frame)
        # transform is H_first_to_current, so H_current_to_first = inv(transform)
        if transform.shape == (2, 3):
            transform_3x3 = np.vstack([transform, [0, 0, 1]])
        else:
            transform_3x3 = transform.copy()
        
        current_to_first = np.linalg.inv(transform_3x3)
        self.homographies.append(current_to_first)
        
        return True
    
    def update_keyframe(self, frame: np.ndarray, frame_idx: int, bbox: Optional[np.ndarray] = None) -> None:
        """Update current keyframe when feature count drops below threshold.
        
        Args:
            frame: New frame to use as keyframe [H, W, 3], RGB format
            frame_idx: Index of the new frame
            bbox: Optional bounding box in xyxy format. If None, uses current_bbox
        """
        # Use provided bbox or current bbox
        if bbox is None:
            if self.current_bbox is None:
                raise ValueError("No bbox provided and current_bbox is None")
            bbox = self.current_bbox
        
        # Detect SIFT features from full frame
        all_keypoints, all_descriptors = self.feature_extractor.detect_and_compute(frame)
        
        if all_descriptors is None or len(all_keypoints) == 0:
            # If no features found, keep current keyframe
            return
        
        # Filter keypoints by bbox
        keypoints, descriptors = filter_keypoints_by_bbox(all_keypoints, all_descriptors, bbox)
        
        if descriptors is None or len(keypoints) == 0:
            # If no features found inside bbox, keep current keyframe
            return
        
        # Convert to grayscale if needed for storage
        if len(frame.shape) == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        else:
            gray = frame.copy()
        
        # Get homography from current frame to first frame
        # Use stored homography if available, otherwise use identity
        current_to_first = np.eye(3, dtype=np.float32)
        if len(self.homographies) > frame_idx:
            current_to_first = self.homographies[frame_idx]
        
        # Project bbox from first frame
        first_bbox = self.bboxes[0] if len(self.bboxes) > 0 else bbox
        # Use inverse of current_to_first to project from first to current
        first_to_current = np.linalg.inv(current_to_first)
        projected_bbox = project_bbox_corners(first_bbox, first_to_current)
        
        # Create new keyframe
        new_keyframe = Keyframe(
            frame_idx=frame_idx,
            keypoints=keypoints,
            descriptors=descriptors,
            bbox=bbox.copy(),
            homography_to_first=current_to_first,
            projected_bbox=projected_bbox
        )
        
        self.keyframes.append(new_keyframe)
        self.current_keyframe_idx = frame_idx
        
        # Update legacy attributes for backward compatibility
        self.current_keyframe = gray.copy()
        self.current_keyframe_keypoints = keypoints
        self.current_keyframe_descriptors = descriptors
    
    def track_frame(self, frame: np.ndarray, frame_idx: int, bbox: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
        """Track features from current keyframe to new frame using full-frame logic.
        
        Args:
            frame: New frame to track [H, W, 3], RGB format
            frame_idx: Index of the new frame
            bbox: Optional bounding box in xyxy format. If None, uses current_bbox
            
        Returns:
            Homography matrix [3, 3] from new frame to keyframe, or None if tracking fails
        """
        # Use provided bbox or current bbox
        if bbox is None:
            if self.current_bbox is None:
                return None
            bbox = self.current_bbox
        
        # Extract SIFT features from full frame
        all_keypoints, all_descriptors = self.feature_extractor.detect_and_compute(frame)
        
        if all_descriptors is None or len(all_keypoints) == 0:
            return None
        
        # Filter keypoints by bbox
        keypoints, descriptors = filter_keypoints_by_bbox(all_keypoints, all_descriptors, bbox)
        
        if descriptors is None or len(keypoints) == 0:
            return None
        
        # Get current keyframe (use most recent if available)
        if len(self.keyframes) == 0:
            return None
        
        current_keyframe = self.keyframes[self.current_keyframe_idx] if self.current_keyframe_idx < len(self.keyframes) else self.keyframes[-1]
        
        # Match features between current keyframe and new frame
        matches = self.feature_extractor.match_features(
            current_keyframe.descriptors,
            descriptors,
            ratio_threshold=self.sift_ratio_threshold
        )
        
        min_matches = 3 if self.use_affine else 4
        if len(matches) < min_matches:
            return None
        
        # Extract matched points
        src_points = np.float32([
            current_keyframe.keypoints[m.queryIdx].pt 
            for m in matches
        ]).reshape(-1, 2)
        
        dst_points = np.float32([
            keypoints[m.trainIdx].pt 
            for m in matches
        ]).reshape(-1, 2)
        
        # Compute transformation from keyframe to current frame
        if self.use_affine:
            transform_keyframe, mask = compute_affine(
                src_points,
                dst_points,
                ransac_threshold=self.homography_ransac_threshold,
                confidence=self.homography_confidence,
                max_iters=self.homography_max_iters
            )
        else:
            transform_keyframe, mask = compute_homography(
                src_points,
                dst_points,
                ransac_threshold=self.homography_ransac_threshold,
                confidence=self.homography_confidence,
                max_iters=self.homography_max_iters
            )
        
        if transform_keyframe is None:
            return None
        
        # Convert affine 2x3 to 3x3 if needed
        if transform_keyframe.shape == (2, 3):
            homography_keyframe = np.vstack([transform_keyframe, [0, 0, 1]])
        else:
            homography_keyframe = transform_keyframe
        
        # Check if we need to create a new keyframe
        inlier_mask = (mask.ravel() == 1) if len(mask) > 0 else np.zeros(len(matches), dtype=bool)
        num_valid_features = int(inlier_mask.sum())
        
        if num_valid_features < self.min_features_threshold:
            self.update_keyframe(frame, frame_idx, bbox)
            # Return identity homography since we're using new frame as keyframe
            return np.eye(3, dtype=np.float32)
        
        return homography_keyframe