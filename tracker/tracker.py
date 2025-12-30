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
        self.feature_tracks: List[List[Tuple[float, float]]] = []  # Track for each feature
        self.feature_validity: List[List[bool]] = []  # Validity mask for each feature
        self.keyframe_start_frames: List[int] = []  # Frame index where each track segment starts (for resetting)
        # Accumulated tracks across all keyframes: (feature_idx, frame_idx, point)
        # Feature indices are local to each keyframe, so we use a global counter
        self.next_global_feature_idx = 0
        self.accumulated_tracks: List[Tuple[int, int, Tuple[float, float]]] = []
        self.accumulated_validity: List[Tuple[int, int, bool]] = []
        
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
        
        # Initialize feature tracks
        num_features = len(keypoints)
        self.feature_tracks = [[(kp.pt[0], kp.pt[1])] for kp in keypoints]
        self.feature_validity = [[True] for _ in range(num_features)]
        self.keyframe_start_frames = [0] * num_features  # All tracks start at frame 0
        # Store the offset for mapping local feature indices to global
        self._current_keyframe_offset = self.next_global_feature_idx
        # Initialize accumulated tracks with first frame using global feature indices
        self.accumulated_tracks = [(self.next_global_feature_idx + i, 0, (kp.pt[0], kp.pt[1])) for i, kp in enumerate(keypoints)]
        self.accumulated_validity = [(self.next_global_feature_idx + i, 0, True) for i in range(num_features)]
        self.next_global_feature_idx += num_features
        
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
        
        # Update feature tracks for visualization
        # Only update tracks when matching to first frame (reference frame)
        # For other keyframes, tracks are more complex to map, so we skip for now
        if used_keyframe_idx == 0 and len(self.feature_tracks) > 0:
            # Match current keypoints to first keyframe keypoints to update tracks
            first_keyframe = self.keyframes[0]
            matches = self.feature_extractor.match_features(
                first_keyframe.descriptors,
                current_descriptors,
                ratio_threshold=self.sift_ratio_threshold
            )
            
            # Update tracks for matched features
            keyframe_offset = getattr(self, '_current_keyframe_offset', 0)
            for match in matches:
                if match.queryIdx < len(self.feature_tracks):
                    # Update track with current frame position
                    kp = current_keypoints[match.trainIdx]
                    self.feature_tracks[match.queryIdx].append((kp.pt[0], kp.pt[1]))
                    self.feature_validity[match.queryIdx].append(True)
                    # Update accumulated tracks
                    global_feature_idx = keyframe_offset + match.queryIdx
                    self.accumulated_tracks.append((global_feature_idx, frame_idx, (kp.pt[0], kp.pt[1])))
                    self.accumulated_validity.append((global_feature_idx, frame_idx, True))
        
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
            
            # Reset feature tracks for new keyframe
            num_features = len(current_keypoints)
            self.feature_tracks = [[(kp.pt[0], kp.pt[1])] for kp in current_keypoints]
            self.feature_validity = [[True] for _ in range(num_features)]
            self.keyframe_start_frames = [frame_idx] * num_features
            self._current_keyframe_offset = self.next_global_feature_idx
            # Add new keyframe points to accumulated tracks
            for i, kp in enumerate(current_keypoints):
                global_feature_idx = self.next_global_feature_idx + i
                self.accumulated_tracks.append((global_feature_idx, frame_idx, (kp.pt[0], kp.pt[1])))
                self.accumulated_validity.append((global_feature_idx, frame_idx, True))
            self.next_global_feature_idx += num_features
        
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
        
        # Reset tracks and validity for new keyframe - start fresh tracking
        # But preserve accumulated tracks from previous keyframe
        num_features = len(keypoints)
        self.feature_tracks = [[(kp.pt[0], kp.pt[1])] for kp in keypoints]
        self.feature_validity = [[True] for _ in range(num_features)]
        self.keyframe_start_frames = [frame_idx] * num_features  # All new tracks start at this keyframe
        # Store the offset for mapping local feature indices to global
        self._current_keyframe_offset = self.next_global_feature_idx
        # Add new keyframe points to accumulated tracks with global feature indices
        for i, kp in enumerate(keypoints):
            global_feature_idx = self.next_global_feature_idx + i
            self.accumulated_tracks.append((global_feature_idx, frame_idx, (kp.pt[0], kp.pt[1])))
            self.accumulated_validity.append((global_feature_idx, frame_idx, True))
        self.next_global_feature_idx += num_features
    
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
        
        # Update feature tracks
        # Update tracks for features that were matched
        inlier_mask = (mask.ravel() == 1) if len(mask) > 0 else np.zeros(len(matches), dtype=bool)
        inlier_matches = [matches[i] for i in range(len(matches)) if inlier_mask[i]]
        
        # Map local keyframe feature indices to global feature indices
        keyframe_offset = getattr(self, '_current_keyframe_offset', 0)
        
        for match in inlier_matches:
            keyframe_idx = match.queryIdx
            new_frame_kp = keypoints[match.trainIdx]
            
            # Update track if within bounds
            if keyframe_idx < len(self.feature_tracks):
                self.feature_tracks[keyframe_idx].append((new_frame_kp.pt[0], new_frame_kp.pt[1]))
                self.feature_validity[keyframe_idx].append(True)
                # Also accumulate in global tracks
                global_feature_idx = keyframe_offset + keyframe_idx
                self.accumulated_tracks.append((global_feature_idx, frame_idx, (new_frame_kp.pt[0], new_frame_kp.pt[1])))
                self.accumulated_validity.append((global_feature_idx, frame_idx, True))
        
        # Check if we need to create a new keyframe
        num_valid_features = int(inlier_mask.sum())
        
        if num_valid_features < self.min_features_threshold:
            self.update_keyframe(frame, frame_idx, bbox)
            # Return identity homography since we're using new frame as keyframe
            return np.eye(3, dtype=np.float32)
        
        return homography_keyframe
    
    def get_current_state(self) -> Dict:
        """Get current tracking state for visualization.
        
        Returns:
            Dictionary with current state information:
            - frame_idx: Current frame index
            - keyframe_idx: Current keyframe index
            - num_keypoints: Number of valid tracked keypoints in current frame
            - tracks: Current frame tracks [num_features, 2]
            - valid_features: Current frame validity mask [num_features]
        """
        frame_idx = self.current_frame_idx
        
        # Get current keyframe's global feature index range
        keyframe_offset = getattr(self, '_current_keyframe_offset', 0)
        num_features = len(self.feature_tracks)
        
        if num_features == 0:
            return {
                'frame_idx': frame_idx,
                'keyframe_idx': self.current_keyframe_idx,
                'num_keypoints': 0,
                'tracks': np.zeros((0, 2), dtype=np.float32),
                'valid_features': np.zeros(0, dtype=bool)
            }
        
        # Extract tracks for current frame from accumulated_tracks
        # This preserves all tracking history across keyframes
        tracks = np.zeros((num_features, 2), dtype=np.float32)
        valid_features = np.zeros(num_features, dtype=bool)
        
        # Build a dictionary from accumulated_tracks for fast lookup
        # Key: (global_feature_idx, frame_idx), Value: (point, is_valid)
        track_dict = {}
        for global_feature_idx, f_idx, point in self.accumulated_tracks:
            track_dict[(global_feature_idx, f_idx)] = point
        
        validity_dict = {}
        for global_feature_idx, f_idx, is_valid in self.accumulated_validity:
            validity_dict[(global_feature_idx, f_idx)] = is_valid
        
        # Extract tracks for current keyframe's features at current frame
        for local_idx in range(num_features):
            global_feature_idx = keyframe_offset + local_idx
            key = (global_feature_idx, frame_idx)
            
            if key in track_dict:
                tracks[local_idx] = track_dict[key]
                valid_features[local_idx] = validity_dict.get(key, False)
            else:
                # Track not found for this frame, mark as invalid
                valid_features[local_idx] = False
        
        # Coordinates are already in full-frame space (no offset transformation needed)
        
        num_keypoints = valid_features.sum()
        
        return {
            'frame_idx': frame_idx,
            'keyframe_idx': self.current_keyframe_idx,
            'num_keypoints': num_keypoints,
            'tracks': tracks,
            'valid_features': valid_features
        }
    
    def track_sequence(self, frames: np.ndarray) -> Dict[str, np.ndarray]:
        """Track features across entire video sequence (legacy method for backward compatibility).
        
        Args:
            frames: Video frames [num_frames, H, W, 3] or [num_frames, H, W]
            
        Returns:
            Dictionary containing:
                - tracks: [num_features, num_frames, 2] feature point tracks (x, y)
                - homographies: [num_frames, 3, 3] homography matrices to reference frame
                - keyframes: List of keyframe indices
                - valid_features: [num_features, num_frames] boolean validity mask
        """
        if len(frames) == 0:
            raise ValueError("Empty frame sequence")
        
        # Initialize with first frame (without YOLO for backward compatibility)
        # Need to detect bbox first
        results = self.yolo_tracker.model.predict(frames[0], verbose=False)
        result = results[0]
        
        if result.boxes is None or len(result.boxes) == 0:
            raise ValueError("No objects detected in first frame")
        
        # Automatically select first detected object
        from tracker.yolo_tracker import xywh_to_xyxy
        boxes_xywh = result.boxes.xywh.cpu().numpy()
        first_bbox = xywh_to_xyxy(boxes_xywh[0])
        self.current_bbox = first_bbox.copy()
        self.bboxes.append(first_bbox.copy())
        
        self.initialize_reference(frames[0], first_bbox)
        
        # Track remaining frames
        keyframe_to_ref_homographies = {0: np.eye(3, dtype=np.float32)}
        
        for frame_idx in range(1, len(frames)):
            # Track bbox with YOLO first
            self.current_bbox, self.current_track_id = self.yolo_tracker.track_frame(
                frames[frame_idx], frame_idx, self.current_bbox, self.current_track_id
            )
            
            if self.current_bbox is None:
                if len(self.bboxes) > 0:
                    self.current_bbox = self.bboxes[-1].copy()
                else:
                    self.current_bbox = self.bboxes[0].copy()
            
            self.bboxes.append(self.current_bbox.copy())
            
            # Track frame with full-frame logic
            homography_to_keyframe = self.track_frame(frames[frame_idx], frame_idx, self.current_bbox)
            
            if homography_to_keyframe is None:
                # If tracking fails, use previous homography
                if len(self.homographies) > 0:
                    self.homographies.append(self.homographies[-1].copy())
                else:
                    self.homographies.append(np.eye(3, dtype=np.float32))
                continue
            
            # If we created a new keyframe, compute its homography to reference
            # Check if this frame is a keyframe (by checking if any keyframe has this frame_idx)
            is_keyframe = any(kf.frame_idx == frame_idx for kf in self.keyframes) and frame_idx != 0
            if is_keyframe:
                # Match features between new keyframe and reference
                matches = self.feature_extractor.match_features(
                    self.reference_descriptors,
                    self.current_keyframe_descriptors
                )
                
                if len(matches) >= 4:
                    ref_points = np.float32([
                        self.reference_keypoints[m.queryIdx].pt 
                        for m in matches
                    ]).reshape(-1, 2)
                    
                    kf_points = np.float32([
                        self.current_keyframe_keypoints[m.trainIdx].pt 
                        for m in matches
                    ]).reshape(-1, 2)
                    
                    keyframe_to_ref, _ = compute_homography(kf_points, ref_points)
                    if keyframe_to_ref is None:
                        keyframe_to_ref = np.eye(3, dtype=np.float32)
                else:
                    # Chain from previous keyframe
                    prev_keyframe_idx = self.keyframes[-2] if len(self.keyframes) >= 2 else 0
                    prev_to_ref = keyframe_to_ref_homographies.get(prev_keyframe_idx, np.eye(3))
                    # Approximate: assume small change
                    keyframe_to_ref = prev_to_ref.copy()
                
                keyframe_to_ref_homographies[frame_idx] = keyframe_to_ref
            
            # Get homography from current keyframe to reference
            # Use the keyframe's stored homography_to_first if available
            current_keyframe = self.keyframes[self.current_keyframe_idx] if self.current_keyframe_idx < len(self.keyframes) else self.keyframes[-1]
            if isinstance(current_keyframe, Keyframe):
                # Invert homography_to_first to get first_to_keyframe, then invert again for keyframe_to_first
                keyframe_to_first = current_keyframe.homography_to_first
                keyframe_to_ref = keyframe_to_first  # This is already keyframe -> first (reference)
            elif self.current_keyframe_idx in keyframe_to_ref_homographies:
                keyframe_to_ref = keyframe_to_ref_homographies[self.current_keyframe_idx]
            else:
                # Fallback: use identity
                keyframe_to_ref = np.eye(3, dtype=np.float32)
            
            # Compute homography from current frame to reference
            # H_frame_to_ref = H_keyframe_to_ref @ H_frame_to_keyframe
            homography_to_ref = keyframe_to_ref @ homography_to_keyframe
            self.homographies.append(homography_to_ref)
        
        # Format output
        # Use accumulated tracks which preserve all tracking history across keyframes
        # Find the maximum feature index to determine array size
        max_feature_idx = max([ft[0] for ft in self.accumulated_tracks], default=-1)
        if max_feature_idx < 0:
            # Fallback to current feature_tracks if no accumulated tracks
            num_features = len(self.feature_tracks)
        else:
            # Use the maximum feature index + 1, but also consider current feature count
            num_features = max(max_feature_idx + 1, len(self.feature_tracks))
        
        num_frames = len(frames)
        
        tracks = np.zeros((num_features, num_frames, 2), dtype=np.float32)
        valid_features = np.zeros((num_features, num_frames), dtype=bool)
        
        # Fill tracks from accumulated tracks (preserves all history across keyframes)
        for feature_idx, frame_idx, point in self.accumulated_tracks:
            if feature_idx < num_features and frame_idx < num_frames:
                tracks[feature_idx, frame_idx] = point
        
        for feature_idx, frame_idx, is_valid in self.accumulated_validity:
            if feature_idx < num_features and frame_idx < num_frames:
                valid_features[feature_idx, frame_idx] = is_valid
        
        # Extract keyframe indices for backward compatibility
        keyframe_indices = [kf.frame_idx if isinstance(kf, Keyframe) else kf for kf in self.keyframes]
        
        return {
            'tracks': tracks,
            'homographies': np.array(self.homographies),
            'keyframes': keyframe_indices,
            'valid_features': valid_features
        }


