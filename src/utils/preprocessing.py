"""
Preprocessing Utilities Module
Landmark normalization and feature engineering for static signs.
Prepares raw MediaPipe landmarks for Random Forest classifier.
"""

import numpy as np
import logging
from typing import Tuple, Optional


logger = logging.getLogger(__name__)


def normalize_landmarks_relative_to_wrist(
    landmarks: np.ndarray,
    wrist_index: int = 0
) -> np.ndarray:
    """
    Normalize hand landmarks relative to wrist position.
    Makes recognition scale and translation invariant.
    
    This method:
    1. Uses wrist (index 0) as reference point
    2. Subtracts wrist coords from all landmarks
    3. Normalizes by hand size (max distance from wrist)
    
    Args:
        landmarks (np.ndarray): Shape (21, 3) for 21 hand landmarks (x, y, z)
        wrist_index (int): Index of wrist landmark (usually 0)
        
    Returns:
        np.ndarray: Normalized landmarks with same shape, relative to wrist
    """
    if landmarks is None or landmarks.size == 0:
        return None
    
    # Get wrist position (reference point)
    wrist = landmarks[wrist_index]
    
    # Subtract wrist from all landmarks (center at wrist)
    centered = landmarks - wrist
    
    # Calculate hand size (max distance from wrist)
    distances = np.sqrt(np.sum(centered[:, :2] ** 2, axis=1))  # xy only
    max_distance = np.max(distances) + 1e-6  # Avoid division by zero
    
    # Scale by hand size
    normalized = centered / max_distance
    
    return normalized


def normalize_landmarks_minmax(
    landmarks: np.ndarray
) -> np.ndarray:
    """
    Normalize landmarks using min-max normalization.
    Scales each coordinate to [0, 1] range.
    
    Args:
        landmarks (np.ndarray): Shape (21, 3) raw landmarks
        
    Returns:
        np.ndarray: Min-max normalized landmarks
    """
    if landmarks is None or landmarks.size == 0:
        return None
    
    min_vals = np.min(landmarks, axis=0)
    max_vals = np.max(landmarks, axis=0)
    
    # Avoid division by zero
    range_vals = max_vals - min_vals
    range_vals[range_vals == 0] = 1
    
    normalized = (landmarks - min_vals) / range_vals
    
    return normalized


def normalize_landmarks_zscore(
    landmarks: np.ndarray
) -> np.ndarray:
    """
    Normalize landmarks using z-score normalization.
    Standardizes to mean=0, std=1.
    
    Args:
        landmarks (np.ndarray): Shape (21, 3) raw landmarks
        
    Returns:
        np.ndarray: Z-score normalized landmarks
    """
    if landmarks is None or landmarks.size == 0:
        return None
    
    mean = np.mean(landmarks, axis=0)
    std = np.std(landmarks, axis=0)
    
    # Avoid division by zero
    std[std == 0] = 1
    
    normalized = (landmarks - mean) / std
    
    return normalized


def flatten_landmarks(
    landmarks_left: Optional[np.ndarray],
    landmarks_right: Optional[np.ndarray],
    include_visibility: bool = False
) -> np.ndarray:
    """
    Flatten and combine hand landmarks into single feature vector.
    
    Handles missing hands (None landmarks) gracefully by padding with zeros.
    
    Args:
        landmarks_left (np.ndarray): Left hand landmarks, shape (21, 3)
        landmarks_right (np.ndarray): Right hand landmarks, shape (21, 3)
        include_visibility (bool): Include z-coordinate (visibility) or xy only
        
    Returns:
        np.ndarray: Flattened feature vector
            - If both hands detected: 126 features (21*3*2) or 84 features (21*2*2)
            - If one hand missing: padded with zeros
            - If both missing: zeros
    """
    features_left = np.zeros((21, 3 if include_visibility else 2))
    features_right = np.zeros((21, 3 if include_visibility else 2))
    
    # Use only xy coordinates (drop z) if not including visibility
    if landmarks_left is not None:
        if include_visibility:
            features_left = landmarks_left
        else:
            features_left = landmarks_left[:, :2]
    
    if landmarks_right is not None:
        if include_visibility:
            features_right = landmarks_right
        else:
            features_right = landmarks_right[:, :2]
    
    # Flatten and concatenate
    feature_vector = np.concatenate([
        features_left.flatten(),
        features_right.flatten()
    ])
    
    return feature_vector


def prepare_features(
    landmarks_left: Optional[np.ndarray],
    landmarks_right: Optional[np.ndarray],
    normalize_method: str = "relative_to_wrist",
    include_visibility: bool = False
) -> Optional[np.ndarray]:
    """
    Complete preprocessing pipeline: normalize → flatten.
    
    Args:
        landmarks_left (np.ndarray): Raw left hand landmarks (21, 3)
        landmarks_right (np.ndarray): Raw right hand landmarks (21, 3)
        normalize_method (str): "relative_to_wrist", "minmax", or "zscore"
        include_visibility (bool): Include z-coordinate or xy only
        
    Returns:
        np.ndarray: Feature vector ready for model input, or None if no landmarks
    """
    # Return None if both hands are None (no detection)
    if landmarks_left is None and landmarks_right is None:
        logger.debug("No landmarks detected in frame")
        return None
    
    # Normalize each hand
    if landmarks_left is not None:
        if normalize_method == "relative_to_wrist":
            landmarks_left = normalize_landmarks_relative_to_wrist(landmarks_left)
        elif normalize_method == "minmax":
            landmarks_left = normalize_landmarks_minmax(landmarks_left)
        elif normalize_method == "zscore":
            landmarks_left = normalize_landmarks_zscore(landmarks_left)
    
    if landmarks_right is not None:
        if normalize_method == "relative_to_wrist":
            landmarks_right = normalize_landmarks_relative_to_wrist(landmarks_right)
        elif normalize_method == "minmax":
            landmarks_right = normalize_landmarks_minmax(landmarks_right)
        elif normalize_method == "zscore":
            landmarks_right = normalize_landmarks_zscore(landmarks_right)
    
    # Flatten into feature vector
    features = flatten_landmarks(
        landmarks_left,
        landmarks_right,
        include_visibility
    )
    
    return features


def validate_landmarks(landmarks: np.ndarray) -> bool:
    """
    Validate that landmarks array has expected shape and values.
    
    Args:
        landmarks (np.ndarray): Landmarks to validate
        
    Returns:
        bool: True if valid, False otherwise
    """
    if landmarks is None:
        return False
    
    if landmarks.shape != (21, 3):
        logger.warning(f"Unexpected landmarks shape: {landmarks.shape}")
        return False
    
    if np.any(np.isnan(landmarks)) or np.any(np.isinf(landmarks)):
        logger.warning("Landmarks contain NaN or inf values")
        return False
    
    return True


if __name__ == "__main__":
    # Test preprocessing functions
    logging.basicConfig(level=logging.DEBUG)
    
    # Create dummy landmarks
    landmarks_left = np.random.rand(21, 3)
    landmarks_right = np.random.rand(21, 3)
    
    # Test normalization methods
    print("Testing normalization methods...")
    norm_relative = normalize_landmarks_relative_to_wrist(landmarks_left)
    print(f"Relative-to-wrist shape: {norm_relative.shape}")
    
    norm_minmax = normalize_landmarks_minmax(landmarks_left)
    print(f"MinMax shape: {norm_minmax.shape}")
    
    norm_zscore = normalize_landmarks_zscore(landmarks_left)
    print(f"ZScore shape: {norm_zscore.shape}")
    
    # Test flattening
    print("\nTesting flattening...")
    features = flatten_landmarks(landmarks_left, landmarks_right)
    print(f"Flattened features shape: {features.shape}")  # Should be (126,) or (84,)
    
    # Test complete pipeline
    print("\nTesting complete pipeline...")
    features = prepare_features(landmarks_left, landmarks_right)
    print(f"Final features shape: {features.shape}")