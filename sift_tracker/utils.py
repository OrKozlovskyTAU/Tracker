"""Utility functions for geometric operations."""

import cv2
import numpy as np
from typing import Optional, Tuple


def compute_homography(
    src_points: np.ndarray,
    dst_points: np.ndarray,
    ransac_threshold: float = 5.0
) -> Tuple[Optional[np.ndarray], np.ndarray]:
    """Compute homography between two sets of points using RANSAC.
    
    Args:
        src_points: Source points [N, 2] (x, y)
        dst_points: Destination points [N, 2] (x, y)
        ransac_threshold: RANSAC reprojection threshold
        
    Returns:
        Tuple of (homography matrix [3, 3] or None, inlier mask [N])
    """
    if len(src_points) < 4:
        return None, np.array([])
    
    # Compute homography using RANSAC
    homography, mask = cv2.findHomography(
        src_points,
        dst_points,
        method=cv2.RANSAC,
        ransacReprojThreshold=ransac_threshold,
        confidence=0.99,
        maxIters=2000
    )
    
    return homography, mask

