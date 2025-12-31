"""SIFT-based point tracker implementation with YOLO integration."""

import numpy as np
from typing import Dict, List, Optional

from tracker.sift_features import SIFTFeatureExtractor
from tracker.utils import filter_keypoints_by_bbox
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
        
        # Tracking state - use Keyframe objects
        self.keyframes: List[Keyframe] = []
        self.homographies: List[np.ndarray] = []  # Homographies from each frame to reference
        
        # YOLO tracking state
        self.current_bbox: Optional[np.ndarray] = None
        self.current_track_id: Optional[int] = None
        self.bboxes: List[np.ndarray] = []
        
        # Per-frame statistics for visualization
        self.frame_stats: List[Dict] = []
    
    def initialize(self, first_frame: np.ndarray, output_path: str = "output.mp4") -> bool:
        """Initialize tracker with object selection from first frame.
        
        Args:
            first_frame: First frame [H, W, 3], RGB format
            output_path: Path for saving detection image if needed
            
        Returns:
            True if initialization successful, False otherwise
        """
        # Run YOLO detection on first frame
        result = self.yolo_tracker.model.predict(first_frame, verbose=False)[0]
        
        if result.boxes is None or len(result.boxes) == 0:
            return False
        
        # Automatically select first detected object if only one, otherwise use interactive selection
        boxes_xywh = result.boxes.xywh.cpu().numpy()
        if len(boxes_xywh) == 1:
            # Only one object detected, automatically select it
            from tracker.yolo_tracker import xywh_to_xyxy
            initial_bbox = xywh_to_xyxy(boxes_xywh[0])
        else:
            # Multiple objects, use interactive selection
            selection = self.yolo_tracker.select_object_interactive(first_frame, output_path)
            if selection is None:
                return False
            _, initial_bbox = selection
        
        self.current_bbox = initial_bbox.copy()
        self.bboxes.append(initial_bbox.copy())
        
        self.initialize_reference(first_frame, initial_bbox)
        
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
              
                
        # Create first keyframe using Keyframe dataclass
        identity_homography = np.eye(3, dtype=np.float32)
        self.keyframes.append(Keyframe(
                frame_idx=0,
                keypoints=keypoints,
                descriptors=descriptors,
                bbox=bbox.copy(),
                homography_from_first=identity_homography,
            ))
        self.homographies.append(identity_homography)
        # Initialize frame stats for first frame
        self.frame_stats.append({
            'frame_idx': 0,
            'keyframe_idx': 0,
            'status': 'success',
            'num_inliers': len(keypoints),  # All keypoints are valid for first frame
            'num_outliers': 0,
            'matches': [],
            'inlier_mask': np.ones(len(keypoints), dtype=bool),
            'keyframe_keypoints': keypoints,
            'current_keypoints': keypoints
        })
    
    def track_frame(self, frame: np.ndarray, frame_idx: int) -> Optional[np.ndarray]:
        """Process a single frame: YOLO tracking → full-frame SIFT tracking with keyframe matching.
        
        Args:
            frame: Frame to process [H, W, 3], RGB format
            frame_idx: Index of the current frame
            
        Returns:
            Homography matrix [3, 3] from current frame to first frame, or None if tracking fails
        """
        
        # Track object with YOLO
        self.current_bbox, self.current_track_id = self.yolo_tracker.track_frame(
            frame, frame_idx, self.current_bbox, self.current_track_id
        )
        
        if self.current_bbox is None:
            # Object lost, use previous bbox if available
            if len(self.bboxes) > 0:
                self.current_bbox = self.bboxes[-1].copy()
            else:
                return None
        
        self.bboxes.append(self.current_bbox.copy())
        
        # Extract SIFT features from full frame
        all_keypoints, all_descriptors = self.feature_extractor.detect_and_compute(frame)
        
        # If tracking fails, use previous homography
        if all_descriptors is None or len(all_keypoints) == 0:
            first_to_current = self.homographies[-1].copy() if len(self.homographies) > 0 else np.eye(3, dtype=np.float32)
                
            # Store stats with default values for failed frame
            prev_keyframe_idx = self.frame_stats[-1]['keyframe_idx'] if len(self.frame_stats) > 0 else 0
            self.frame_stats.append({
                'frame_idx': frame_idx,
                'keyframe_idx': prev_keyframe_idx,
                'status': 'failed',
            })
            return first_to_current
        
        # Filter keypoints by bbox
        current_keypoints, current_descriptors = filter_keypoints_by_bbox(
            all_keypoints, all_descriptors, self.current_bbox
        )
        
        # If tracking fails, use previous homography
        if current_descriptors is None or len(current_keypoints) == 0:
            first_to_current = self.homographies[-1].copy() if len(self.homographies) > 0 else np.eye(3, dtype=np.float32)
            # Store stats with default values for failed frame
            prev_keyframe_idx = self.frame_stats[-1]['keyframe_idx'] if len(self.frame_stats) > 0 else 0
            self.homographies.append(first_to_current)
            self.frame_stats.append({
                'frame_idx': frame_idx,
                'keyframe_idx': prev_keyframe_idx,
                'status': 'failed',
            })
            return first_to_current
                
        # First attempt: Try matching to first frame
        keyframe = self.keyframes[0]
        first_to_current, inlier_mask_kf, matches_kf, num_inliers_kf = try_match_to_keyframe(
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
        # #region agent log
        import json
        log_path = '/home/dcor/orkozlovsky/repos/Tracker/.cursor/debug.log'
        with open(log_path, 'a') as f:
            first_to_current_shape = None
            if first_to_current is not None and hasattr(first_to_current, 'shape'):
                first_to_current_shape = list(first_to_current.shape)
            f.write(json.dumps({
                'sessionId': 'debug-session',
                'runId': 'run1',
                'hypothesisId': 'E',
                'location': 'tracker.py:221',
                'message': 'After matching to first frame',
                'data': {
                    'frame_idx': frame_idx,
                    'first_to_current_shape': first_to_current_shape,
                    'first_to_current_is_none': first_to_current is None,
                    'num_inliers': num_inliers_kf,
                    'direction_interpretation': 'first_to_current (from first frame to current frame)'
                },
                'timestamp': int(__import__('time').time() * 1000)
            }) + '\n')
        # #endregion
        
        success = first_to_current is not None and num_inliers_kf >= self.min_inliers
        if success and first_to_current.shape == (2, 3):
            first_to_current = np.vstack([first_to_current, [0, 0, 1]])
            
        # Fallback: Try keyframes in reverse order (most recent first)
        keyframe_iter = iter(reversed(self.keyframes[1:]))
        while not success and (keyframe := next(keyframe_iter, None)) is not None:
            keyframe_to_current, inlier_mask_kf, matches_kf, num_inliers_kf = try_match_to_keyframe(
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
            
            success = keyframe_to_current is not None and num_inliers_kf >= self.min_inliers
            if success:
                if keyframe_to_current.shape == (2, 3):
                    keyframe_to_current = np.vstack([keyframe_to_current, [0, 0, 1]])
                    
                first_to_current = keyframe_to_current @ keyframe.homography_from_first
        
        if success:
            # #region agent log
            import json
            log_path = '/home/dcor/orkozlovsky/repos/Tracker/.cursor/debug.log'
            with open(log_path, 'a') as f:
                homography_shape = None
                if hasattr(first_to_current, 'shape'):
                    homography_shape = list(first_to_current.shape)
                f.write(json.dumps({
                    'sessionId': 'debug-session',
                    'runId': 'run1',
                    'hypothesisId': 'C',
                    'location': 'tracker.py:262',
                    'message': 'Storing homography - direction check',
                    'data': {
                        'frame_idx': frame_idx,
                        'homography_shape': homography_shape,
                        'homography_direction': 'first_to_current',
                        'keyframe_idx': keyframe.frame_idx
                    },
                    'timestamp': int(__import__('time').time() * 1000)
                }) + '\n')
            # #endregion
            self.homographies.append(first_to_current)
            self.frame_stats.append({
                'frame_idx': frame_idx,
                'keyframe_idx': keyframe.frame_idx,
                'status': 'success',
                'num_inliers': num_inliers_kf,
                'num_outliers': len(current_keypoints) - num_inliers_kf,  
                'matches': matches_kf,
                'inlier_mask': inlier_mask_kf,
                'keyframe_keypoints': keyframe.keypoints,  # Keypoints from the matched keyframe
                'current_keypoints': current_keypoints  # Keypoints from current frame
            })
        else:
            # If tracking fails, use previous homography
            first_to_current = self.homographies[-1].copy() if len(self.homographies) > 0 else np.eye(3, dtype=np.float32)
            prev_keyframe_idx = self.frame_stats[-1]['keyframe_idx'] if len(self.frame_stats) > 0 else 0
            self.homographies.append(first_to_current)
            self.frame_stats.append({
                'frame_idx': frame_idx,
                'keyframe_idx': prev_keyframe_idx,
                'status': 'failed',
            })

        # Check if we need to create a new keyframe
        should_create_keyframe = (self.keyframe_interval is not None and frame_idx % self.keyframe_interval == 0)
        
        if should_create_keyframe:
            self.keyframes.append(Keyframe(
                frame_idx=frame_idx,
                keypoints=current_keypoints,
                descriptors=current_descriptors,
                bbox=self.current_bbox.copy(),
                homography_from_first=first_to_current,
            ))
        
        return first_to_current

        
