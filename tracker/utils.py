"""Utility functions for geometric operations."""

import cv2
import numpy as np
from typing import Optional, Tuple


def compute_homography(
    src_points: np.ndarray,
    dst_points: np.ndarray,
    ransac_threshold: float = 5.0,
    confidence: float = 0.99,
    max_iters: int = 2000
) -> Tuple[Optional[np.ndarray], np.ndarray]:
    """Compute homography between two sets of points using RANSAC.
    
    Args:
        src_points: Source points [N, 2] (x, y)
        dst_points: Destination points [N, 2] (x, y)
        ransac_threshold: RANSAC reprojection threshold (default: 5.0)
        confidence: Confidence level for RANSAC (default: 0.99)
        max_iters: Maximum number of RANSAC iterations (default: 2000)
        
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
        confidence=confidence,
        maxIters=max_iters
    )
    
    return homography, mask


def compute_affine(
    src_points: np.ndarray,
    dst_points: np.ndarray,
    ransac_threshold: float = 5.0,
    confidence: float = 0.99,
    max_iters: int = 2000
) -> Tuple[Optional[np.ndarray], np.ndarray]:
    """Compute affine transformation between two sets of points using RANSAC.
    
    Args:
        src_points: Source points [N, 2] (x, y)
        dst_points: Destination points [N, 2] (x, y)
        ransac_threshold: RANSAC reprojection threshold (default: 5.0)
        confidence: Confidence level for RANSAC (default: 0.99)
        max_iters: Maximum number of RANSAC iterations (default: 2000)
        
    Returns:
        Tuple of (affine matrix [2, 3] or None, inlier mask [N])
        The affine matrix can be converted to 3x3 by appending [0, 0, 1] as last row
    """
    if len(src_points) < 3:
        return None, np.array([])
    
    # Compute affine transformation using RANSAC
    affine, mask = cv2.estimateAffine2D(
        src_points,
        dst_points,
        method=cv2.RANSAC,
        ransacReprojThreshold=ransac_threshold,
        confidence=confidence,
        maxIters=max_iters
    )
    
    return affine, mask

