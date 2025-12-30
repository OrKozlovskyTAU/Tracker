"""Utility functions for geometric operations."""

import cv2
import numpy as np
from typing import Optional, Tuple, List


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


def filter_keypoints_by_bbox(keypoints: List, descriptors: np.ndarray, bbox: np.ndarray) -> Tuple[List, np.ndarray]:
    """Filter keypoints and descriptors to only those inside the bbox.
    
    Args:
        keypoints: List of cv2.KeyPoint objects
        descriptors: Descriptor array [N, 128]
        bbox: Bounding box in xyxy format [x1, y1, x2, y2]
        
    Returns:
        Tuple of (filtered_keypoints, filtered_descriptors)
    """
    x1, y1, x2, y2 = bbox
    
    filtered_keypoints = []
    filtered_indices = []
    
    for i, kp in enumerate(keypoints):
        x, y = kp.pt
        if x1 <= x <= x2 and y1 <= y <= y2:
            filtered_keypoints.append(kp)
            filtered_indices.append(i)
    
    if len(filtered_indices) == 0:
        return [], None
    
    filtered_descriptors = descriptors[filtered_indices]
    
    return filtered_keypoints, filtered_descriptors


def project_bbox_corners(bbox: np.ndarray, transform: np.ndarray) -> np.ndarray:
    """Project bbox corners from first frame to current frame using transformation.
    
    Args:
        bbox: Bounding box in xyxy format [x1, y1, x2, y2]
        transform: Transformation matrix [3, 3] (homography) or [2, 3] (affine)
        
    Returns:
        Projected corners as [4, 2] array (x, y coordinates)
    """
    x1, y1, x2, y2 = bbox
    
    # Define 4 corners of the bbox
    corners = np.array([
        [x1, y1, 1],  # top-left
        [x2, y1, 1],  # top-right
        [x2, y2, 1],  # bottom-right
        [x1, y2, 1]   # bottom-left
    ], dtype=np.float32)
    
    # Handle both homography (3x3) and affine (2x3) transformations
    if transform.shape == (2, 3):
        # Affine transformation: convert to 3x3 by appending [0, 0, 1]
        transform_3x3 = np.vstack([transform, [0, 0, 1]])
    elif transform.shape == (3, 3):
        # Homography transformation
        transform_3x3 = transform
    else:
        raise ValueError(f"Unsupported transformation matrix shape: {transform.shape}")
    
    # Transform corners using transformation matrix
    projected_corners = (transform_3x3 @ corners.T).T
    
    # Convert from homogeneous coordinates
    projected_corners = projected_corners[:, :2] / projected_corners[:, 2:3]
    
    return projected_corners.astype(np.float32)

