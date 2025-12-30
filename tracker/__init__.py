"""SIFT-based point tracker module."""

from tracker.tracker import Tracker
from tracker.visualization import plot_rainbow_tracks, save_tracks_video, visualize_single_frame, draw_bbox, create_sidebyside_visualization
from tracker.sift_features import SIFTFeatureExtractor
from tracker.utils import compute_homography, filter_keypoints_by_bbox, project_bbox_corners
from tracker.keyframes import Keyframe, try_match_to_keyframe

__all__ = [
    'Tracker',
    'plot_rainbow_tracks',
    'save_tracks_video',
    'visualize_single_frame',
    'draw_bbox',
    'create_sidebyside_visualization',
    'SIFTFeatureExtractor',
    'compute_homography',
    'filter_keypoints_by_bbox',
    'project_bbox_corners',
    'Keyframe',
    'try_match_to_keyframe'
]


