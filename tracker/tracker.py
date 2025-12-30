"""SIFT-based point tracker implementation with YOLO integration."""

import cv2
import numpy as np
from typing import Dict, List, Optional, Tuple

from tracker.sift_features import SIFTFeatureExtractor
from tracker.utils import compute_homography
from tracker.yolo_tracker import YOLOTracker


class Tracker:
    """SIFT-based point tracker with keyframe management, YOLO integration, and homography computation."""
    
    def __init__(
        self,
        min_features_threshold: int = 50,
        yolo_model_path: str = "yolo11n.pt",
        sift_nfeatures: int = 0,
        sift_contrast_threshold: float = 0.04,
        sift_edge_threshold: float = 10.0,
        sift_sigma: float = 1.6
    ):
        """Initialize SIFT tracker with YOLO integration.
        
        Args:
            min_features_threshold: Minimum number of features required before creating new keyframe
            yolo_model_path: Path to YOLO model file
            sift_nfeatures: Maximum number of SIFT features to retain (0 = unlimited, default: 0)
            sift_contrast_threshold: SIFT contrast threshold - lower values detect more features (default: 0.04)
            sift_edge_threshold: SIFT edge threshold - higher values allow more edge-like features (default: 10.0)
            sift_sigma: SIFT Gaussian sigma for initial octave (default: 1.6)
        """
        self.min_features_threshold = min_features_threshold
        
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
        
        # Tracking state
        self.keyframes: List[int] = []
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
        self.bbox_offsets: List[Tuple[int, int]] = []  # (x_offset, y_offset) for each frame
        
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
        # Object selection using YOLO
        selection = self.yolo_tracker.select_object_interactive(first_frame, output_path)
        
        if selection is None:
            return False
        
        selected_box_idx, initial_bbox = selection
        self.current_bbox = initial_bbox.copy()
        self.bboxes.append(initial_bbox.copy())
        
        # Crop first frame to bounding box
        cropped_frame, offset = self._crop_frame_to_bbox(first_frame, initial_bbox)
        self.bbox_offsets.append(offset)
        
        # Initialize reference with cropped frame
        self.initialize_reference(cropped_frame)
        self.current_frame_idx = 0
        
        return True
    
    def _crop_frame_to_bbox(
        self,
        frame: np.ndarray,
        bbox: np.ndarray,
        padding: int = 10
    ) -> Tuple[np.ndarray, Tuple[int, int]]:
        """Crop frame to bounding box with optional padding.
        
        Args:
            frame: Frame to crop [H, W, 3] or [H, W]
            bbox: Bounding box in xyxy format [x1, y1, x2, y2]
            padding: Padding in pixels to add around bounding box
            
        Returns:
            Tuple of (cropped_frame, (x_offset, y_offset))
        """
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = bbox.astype(int)
        
        # Add padding
        x1 = max(0, x1 - padding)
        y1 = max(0, y1 - padding)
        x2 = min(w, x2 + padding)
        y2 = min(h, y2 + padding)
        
        # Crop
        if len(frame.shape) == 3:
            cropped = frame[y1:y2, x1:x2]
        else:
            cropped = frame[y1:y2, x1:x2]
        
        return cropped, (x1, y1)
    
    def initialize_reference(self, frame: np.ndarray) -> None:
        """Initialize reference frame with SIFT features.
        
        Args:
            frame: First frame as numpy array [H, W, 3] or [H, W] (RGB or grayscale)
        """
        # Detect SIFT features
        keypoints, descriptors = self.feature_extractor.detect_and_compute(frame)
        
        if descriptors is None or len(keypoints) == 0:
            raise ValueError("No SIFT features detected in reference frame")
        
        # Convert to grayscale if needed for storage
        if len(frame.shape) == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        else:
            gray = frame.copy()
        
        self.reference_frame = gray.copy()
        self.reference_keypoints = keypoints
        self.reference_descriptors = descriptors
        
        # Initialize current keyframe as reference
        self.current_keyframe = gray.copy()
        self.current_keyframe_keypoints = keypoints
        self.current_keyframe_descriptors = descriptors
        self.current_keyframe_idx = 0
        self.keyframes = [0]
        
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
        """Process a single frame: YOLO tracking → crop → SIFT tracking.
        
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
        
        # Crop frame to bounding box
        cropped_frame, offset = self._crop_frame_to_bbox(frame, self.current_bbox)
        self.bbox_offsets.append(offset)
        
        # Check if cropped frame is valid
        if cropped_frame.size == 0 or cropped_frame.shape[0] < 10 or cropped_frame.shape[1] < 10:
            # Invalid crop, skip SIFT tracking but keep state
            return False
        
        # Track with SIFT (returns homography in cropped coordinates)
        homography_to_keyframe_cropped = self.track_frame(cropped_frame, frame_idx)
        
        if homography_to_keyframe_cropped is None:
            # If tracking fails, use previous homography
            if len(self.homographies) > 0:
                self.homographies.append(self.homographies[-1].copy())
            else:
                self.homographies.append(np.eye(3, dtype=np.float32))
            return True
        
        # Transform homography from cropped coordinates to full frame coordinates
        # Get offsets for current frame and keyframe
        x_offset_curr, y_offset_curr = offset
        if self.current_keyframe_idx < len(self.bbox_offsets):
            x_offset_kf, y_offset_kf = self.bbox_offsets[self.current_keyframe_idx]
        else:
            x_offset_kf, y_offset_kf = 0, 0
        
        # Create translation matrices
        # T_curr: translates from cropped to full frame for current frame
        T_curr = np.array([[1, 0, x_offset_curr],
                          [0, 1, y_offset_curr],
                          [0, 0, 1]], dtype=np.float32)
        T_curr_inv = np.array([[1, 0, -x_offset_curr],
                              [0, 1, -y_offset_curr],
                              [0, 0, 1]], dtype=np.float32)
        
        # T_kf: translates from cropped to full frame for keyframe
        T_kf = np.array([[1, 0, x_offset_kf],
                        [0, 1, y_offset_kf],
                        [0, 0, 1]], dtype=np.float32)
        
        # Transform homography: H_full = T_kf @ H_cropped @ T_curr_inv
        homography_to_keyframe = T_kf @ homography_to_keyframe_cropped @ T_curr_inv
        
        # Compute homography to reference frame
        # If we created a new keyframe, compute its homography to reference
        if frame_idx in self.keyframes and frame_idx != 0:
            # Match features between new keyframe and reference
            matches = self.feature_extractor.match_features(
                self.reference_descriptors,
                self.current_keyframe_descriptors
            )
            
            if len(matches) >= 4:
                # Transform keypoints from cropped to full frame coordinates
                ref_points_cropped = np.float32([
                    self.reference_keypoints[m.queryIdx].pt 
                    for m in matches
                ]).reshape(-1, 2)
                
                kf_points_cropped = np.float32([
                    self.current_keyframe_keypoints[m.trainIdx].pt 
                    for m in matches
                ]).reshape(-1, 2)
                
                # Get offsets for reference frame (frame 0) and current keyframe
                if len(self.bbox_offsets) > 0:
                    x_offset_ref, y_offset_ref = self.bbox_offsets[0]
                else:
                    x_offset_ref, y_offset_ref = 0, 0
                
                # For a new keyframe created at frame_idx, use the current frame's offset
                # (not the old keyframe's offset that was computed earlier)
                if frame_idx < len(self.bbox_offsets):
                    x_offset_kf_new, y_offset_kf_new = self.bbox_offsets[frame_idx]
                else:
                    x_offset_kf_new, y_offset_kf_new = x_offset_kf, y_offset_kf
                
                # Transform to full frame coordinates
                ref_points = ref_points_cropped + np.array([x_offset_ref, y_offset_ref])
                kf_points = kf_points_cropped + np.array([x_offset_kf_new, y_offset_kf_new])
                
                keyframe_to_ref, _ = compute_homography(kf_points, ref_points)
                
                if keyframe_to_ref is None:
                    keyframe_to_ref = np.eye(3, dtype=np.float32)
                else:
                    # Store the keyframe-to-reference homography
                    self.keyframe_to_ref_homographies[frame_idx] = keyframe_to_ref.copy()
            else:
                # Chain from previous keyframe (approximate)
                prev_keyframe_idx = self.keyframes[-2] if len(self.keyframes) >= 2 else 0
                
                # Use previous keyframe's stored homography if available, otherwise use frame homography
                if prev_keyframe_idx in self.keyframe_to_ref_homographies:
                    keyframe_to_ref = self.keyframe_to_ref_homographies[prev_keyframe_idx].copy()
                elif prev_keyframe_idx < len(self.homographies):
                    keyframe_to_ref = self.homographies[prev_keyframe_idx].copy()
                else:
                    keyframe_to_ref = np.eye(3, dtype=np.float32)
                
                # Store for this keyframe too
                self.keyframe_to_ref_homographies[frame_idx] = keyframe_to_ref.copy()
        else:
            # Get homography from current keyframe to reference
            # For first keyframe, it's identity
            if self.current_keyframe_idx == 0:
                keyframe_to_ref = np.eye(3, dtype=np.float32)
            else:
                # Retrieve stored keyframe-to-reference homography
                if self.current_keyframe_idx in self.keyframe_to_ref_homographies:
                    keyframe_to_ref = self.keyframe_to_ref_homographies[self.current_keyframe_idx].copy()
                else:
                    # Fallback: use identity
                    keyframe_to_ref = np.eye(3, dtype=np.float32)
        
        # Compute homography from current frame to reference
        # H_frame_to_ref = H_keyframe_to_ref @ H_frame_to_keyframe
        homography_to_ref = keyframe_to_ref @ homography_to_keyframe
        self.homographies.append(homography_to_ref)
        
        return True
    
    def update_keyframe(self, frame: np.ndarray, frame_idx: int) -> None:
        """Update current keyframe when feature count drops below threshold.
        
        Args:
            frame: New frame to use as keyframe
            frame_idx: Index of the new frame
        """
        # Detect SIFT features in new keyframe
        keypoints, descriptors = self.feature_extractor.detect_and_compute(frame)
        
        if descriptors is None or len(keypoints) == 0:
            # If no features found, keep current keyframe
            return
        
        # Convert to grayscale if needed
        if len(frame.shape) == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        else:
            gray = frame.copy()
        
        # Update keyframe
        self.current_keyframe = gray.copy()
        self.current_keyframe_keypoints = keypoints
        self.current_keyframe_descriptors = descriptors
        self.current_keyframe_idx = frame_idx
        self.keyframes.append(frame_idx)
        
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
    
    def track_frame(self, frame: np.ndarray, frame_idx: int) -> Optional[np.ndarray]:
        """Track features from current keyframe to new frame.
        
        Args:
            frame: New frame to track [H, W, 3] or [H, W]
            frame_idx: Index of the new frame
            
        Returns:
            Homography matrix [3, 3] from new frame to keyframe, or None if tracking fails
        """
        # Detect SIFT features in new frame
        keypoints, descriptors = self.feature_extractor.detect_and_compute(frame)
        
        if descriptors is None or len(keypoints) == 0:
            return None
        
        # Match features between current keyframe and new frame
        matches = self.feature_extractor.match_features(
            self.current_keyframe_descriptors,
            descriptors
        )
        
        if len(matches) < 4:
            return None
        
        # Extract matched points
        src_points = np.float32([
            self.current_keyframe_keypoints[m.queryIdx].pt 
            for m in matches
        ]).reshape(-1, 2)
        
        dst_points = np.float32([
            keypoints[m.trainIdx].pt 
            for m in matches
        ]).reshape(-1, 2)
        
        # Compute homography from new frame to keyframe
        homography_keyframe, mask = compute_homography(dst_points, src_points)
        
        if homography_keyframe is None:
            return None
        
        # Update feature tracks
        # Transform all keyframe features to new frame using inverse homography
        inv_homography = np.linalg.inv(homography_keyframe)
        
        # Update tracks for features that were matched
        inlier_matches = [matches[i] for i in range(len(matches)) if mask[i]]
        
        # Create mapping from keyframe feature index to new frame position
        matched_keyframe_indices = set()
        # Map local keyframe feature indices to global feature indices
        keyframe_offset = getattr(self, '_current_keyframe_offset', 0)
        
        for match in inlier_matches:
            keyframe_idx = match.queryIdx
            new_frame_kp = keypoints[match.trainIdx]
            matched_keyframe_indices.add(keyframe_idx)
            
            # Update track
            if keyframe_idx < len(self.feature_tracks):
                self.feature_tracks[keyframe_idx].append((new_frame_kp.pt[0], new_frame_kp.pt[1]))
                self.feature_validity[keyframe_idx].append(True)
                # Also accumulate in global tracks (use keyframe_offset to map local to global)
                global_feature_idx = keyframe_offset + keyframe_idx
                self.accumulated_tracks.append((global_feature_idx, frame_idx, (new_frame_kp.pt[0], new_frame_kp.pt[1])))
                self.accumulated_validity.append((global_feature_idx, frame_idx, True))
        
        
        # Check if we need to create a new keyframe
        num_valid_features = sum(mask)
        
        if num_valid_features < self.min_features_threshold:
            self.update_keyframe(frame, frame_idx)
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
        
        # Transform coordinates from cropped space to original space
        # bbox_offsets is indexed sequentially (0, 1, 2, ...) but frame_idx might not match
        # Use the last available offset if frame_idx is out of bounds
        if len(self.bbox_offsets) > 0:
            if frame_idx < len(self.bbox_offsets):
                x_offset, y_offset = self.bbox_offsets[frame_idx]
                offset_index = frame_idx
            else:
                # Use the last available offset (most recent frame's offset)
                x_offset, y_offset = self.bbox_offsets[-1]
            tracks[:, 0] += x_offset
            tracks[:, 1] += y_offset
        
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
        self.initialize_reference(frames[0])
        
        # Track remaining frames
        keyframe_to_ref_homographies = {0: np.eye(3, dtype=np.float32)}
        
        for frame_idx in range(1, len(frames)):
            # Track frame
            homography_to_keyframe = self.track_frame(frames[frame_idx], frame_idx)
            
            if homography_to_keyframe is None:
                # If tracking fails, use previous homography
                if len(self.homographies) > 0:
                    self.homographies.append(self.homographies[-1].copy())
                else:
                    self.homographies.append(np.eye(3, dtype=np.float32))
                continue
            
            # If we created a new keyframe, compute its homography to reference
            if frame_idx in self.keyframes and frame_idx != 0:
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
            
            # Get homography from current keyframe to reference (now guaranteed to exist)
            if self.current_keyframe_idx not in keyframe_to_ref_homographies:
                # This should not happen, but handle gracefully
                # Use identity as fallback
                keyframe_to_ref = np.eye(3, dtype=np.float32)
            else:
                keyframe_to_ref = keyframe_to_ref_homographies[self.current_keyframe_idx]
            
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
        
        return {
            'tracks': tracks,
            'homographies': np.array(self.homographies),
            'keyframes': self.keyframes,
            'valid_features': valid_features
        }


