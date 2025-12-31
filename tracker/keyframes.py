"""Keyframe management and matching functionality."""

from dataclasses import dataclass
from typing import List, Tuple, Optional

import numpy as np

from tracker.sift_features import SIFTFeatureExtractor
from tracker.utils import compute_homography, compute_affine


@dataclass
class Keyframe:
    """Data structure to store keyframe information."""
    frame_idx: int
    keypoints: List
    descriptors: np.ndarray
    bbox: np.ndarray
    homography_from_first: np.ndarray  # Homography from first frame to this keyframe


def try_match_to_keyframe(
    current_keypoints: List,
    current_descriptors: np.ndarray,
    keyframe: Keyframe,
    feature_extractor: SIFTFeatureExtractor,
    sift_ratio_threshold: float = 0.75,
    use_affine: bool = False,
    homography_ransac_threshold: float = 5.0,
    homography_confidence: float = 0.99,
    homography_max_iters: int = 2000,
    min_inliers: int = 30
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[List], int]:
    """Try to match current frame to a keyframe.
    
    Args:
        current_keypoints: Keypoints from current frame
        current_descriptors: Descriptors from current frame
        keyframe: Keyframe to match against
        feature_extractor: SIFT feature extractor
        sift_ratio_threshold: Ratio threshold for Lowe's ratio test in feature matching
        use_affine: If True, use affine transformation; if False, use homography
        homography_ransac_threshold: RANSAC reprojection threshold
        homography_confidence: Confidence level for RANSAC
        homography_max_iters: Maximum number of RANSAC iterations
        min_inliers: Minimum number of inliers required for successful match
        
    Returns:
        Tuple of (transform, inlier_mask, matches, num_inliers)
        Returns (None, None, None, 0) if matching fails
    """
    # Match features between current frame and keyframe
    matches = feature_extractor.match_features(
        keyframe.descriptors,
        current_descriptors,
        ratio_threshold=sift_ratio_threshold
    )
    
    # Check minimum number of matches required
    min_matches = 3 if use_affine else 4
    if len(matches) < min_matches:
        return None, None, None, 0
    
    # Extract matched points
    keyframe_points = np.float32([
        keyframe.keypoints[m.queryIdx].pt 
        for m in matches
    ]).reshape(-1, 2)
    
    current_points = np.float32([
        current_keypoints[m.trainIdx].pt 
        for m in matches
    ]).reshape(-1, 2)
    
    # Compute transformation from keyframe to current frame
    # Note: We compute H_keyframe_to_current (not H_current_to_keyframe) 
    # because we need to chain it properly and then invert for projection
    # #region agent log
    import json
    log_path = '/home/dcor/orkozlovsky/repos/Tracker/.cursor/debug.log'
    with open(log_path, 'a') as f:
        f.write(json.dumps({
            'sessionId': 'debug-session',
            'runId': 'run1',
            'hypothesisId': 'D',
            'location': 'keyframes.py:75',
            'message': 'Computing homography - direction check',
            'data': {
                'src': 'keyframe_points',
                'dst': 'current_points',
                'direction': 'keyframe_to_current',
                'num_keyframe_points': len(keyframe_points),
                'num_current_points': len(current_points)
            },
            'timestamp': int(__import__('time').time() * 1000)
        }) + '\n')
    # #endregion
    if use_affine:
        transform, mask = compute_affine(
            keyframe_points,
            current_points,
            ransac_threshold=homography_ransac_threshold,
            confidence=homography_confidence,
            max_iters=homography_max_iters
        )
    else:
        transform, mask = compute_homography(
            keyframe_points,
            current_points,
            ransac_threshold=homography_ransac_threshold,
            confidence=homography_confidence,
            max_iters=homography_max_iters
        )
    # #region agent log
    with open(log_path, 'a') as f:
        transform_shape = None
        if transform is not None and hasattr(transform, 'shape'):
            transform_shape = list(transform.shape)
        f.write(json.dumps({
            'sessionId': 'debug-session',
            'runId': 'run1',
            'hypothesisId': 'D',
            'location': 'keyframes.py:95',
            'message': 'After computing homography',
            'data': {
                'transform_shape': transform_shape,
                'transform_is_none': transform is None
            },
            'timestamp': int(__import__('time').time() * 1000)
        }) + '\n')
    # #endregion
    
    if transform is None:
        return None, None, None, 0
    
    # Convert mask to boolean array (1 = inlier, 0 = outlier)
    inlier_mask = (mask.ravel() == 1) if len(mask) > 0 else np.zeros(len(matches), dtype=bool)
    num_inliers = int(inlier_mask.sum())
    
    # Check if inliers meet threshold
    if num_inliers < min_inliers:
        return None, None, None, 0
    
    return transform, inlier_mask, matches, num_inliers

