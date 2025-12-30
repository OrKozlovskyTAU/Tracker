"""SIFT feature extraction and matching module."""

import cv2
import numpy as np
from typing import List, Optional, Tuple


class SIFTFeatureExtractor:
    """SIFT feature extractor and matcher."""
    
    def __init__(
        self,
        nfeatures: int = 0,
        contrast_threshold: float = 0.04,
        edge_threshold: float = 10.0,
        sigma: float = 1.6
    ):
        """Initialize SIFT detector and FLANN matcher.
        
        Args:
            nfeatures: Maximum number of features to retain (0 = unlimited, default: 0)
            contrast_threshold: Threshold to filter out weak features in low-contrast regions.
                               Lower values detect more features (default: 0.04)
            edge_threshold: Threshold to filter out edge-like features.
                           Higher values allow more edge-like features (default: 10.0)
            sigma: Gaussian sigma for the initial octave (default: 1.6)
        """
        self.sift = cv2.SIFT_create(
            nfeatures=nfeatures,
            contrastThreshold=contrast_threshold,
            edgeThreshold=edge_threshold,
            sigma=sigma
        )
        
        # Matcher for feature matching
        FLANN_INDEX_KDTREE = 1
        index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
        search_params = dict(checks=50)
        self.flann = cv2.FlannBasedMatcher(index_params, search_params)
    
    def detect_and_compute(self, image: np.ndarray) -> Tuple[List[cv2.KeyPoint], Optional[np.ndarray]]:
        """Detect SIFT keypoints and compute descriptors.
        
        Args:
            image: Input image [H, W] (grayscale) or [H, W, 3] (RGB/BGR)
            
        Returns:
            Tuple of (keypoints list, descriptors array [N, 128] or None)
        """
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image.copy()
        
        # Detect SIFT features
        keypoints, descriptors = self.sift.detectAndCompute(gray, None)
        
        return keypoints, descriptors
    
    def match_features(
        self,
        descriptors1: np.ndarray,
        descriptors2: np.ndarray,
        ratio_threshold: float = 0.75
    ) -> List[cv2.DMatch]:
        """Match features between two descriptor sets using Lowe's ratio test.
        
        Args:
            descriptors1: Descriptors from first image [N1, 128]
            descriptors2: Descriptors from second image [N2, 128]
            ratio_threshold: Ratio threshold for Lowe's test
            
        Returns:
            List of good matches
        """
        if descriptors1 is None or descriptors2 is None:
            return []
        
        # Use BFMatcher for small descriptor sets, FLANN for larger ones
        if len(descriptors1) < 100:
            matcher = cv2.BFMatcher()
            matches = matcher.knnMatch(descriptors1, descriptors2, k=2)
        else:
            matches = self.flann.knnMatch(descriptors1, descriptors2, k=2)
        
        # Apply Lowe's ratio test
        good_matches = []
        for match_pair in matches:
            if len(match_pair) == 2:
                m, n = match_pair
                if m.distance < ratio_threshold * n.distance:
                    good_matches.append(m)
        
        return good_matches

