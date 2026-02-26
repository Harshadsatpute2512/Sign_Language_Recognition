"""
Build Dataset Module
Walk through raw ISL dataset, extract landmarks, prepare training data.
This module processes Mendeley ISL dataset into feature vectors.
"""

import os
import numpy as np
import logging
from pathlib import Path
from typing import Tuple, List
from tqdm import tqdm

# Import preprocessing functions for landmark preparation
from src.utils.preprocessing import prepare_features


logger = logging.getLogger(__name__)


def extract_label_from_path(file_path: str) -> str:
    """
    Extract sign label from Mendeley dataset file structure.
    
    Example paths:
    - data/raw/Kids/Full Sleeves/A/image123.jpeg → label = "A"
    - data/raw/Adults/Half Sleeves/0/image456.jpeg → label = "0"
    
    Args:
        file_path (str): Path to image file
        
    Returns:
        str: Character label (A-Z, 0-9, or Hindi vowel)
    """
    # Navigate up directory tree to find label folder
    path_parts = Path(file_path).parts
    
    # Label is typically 3 levels up from filename
    # Structure: raw/[AgeGroup]/[Sleeves]/[LABEL]/image.jpeg
    if len(path_parts) >= 3:
        # Get the folder name one level above the file
        label = path_parts[-2]
        return label
    
    return "unknown"


def build_dataset_from_directory(
    raw_data_path: str,
    landmark_extractor,
    normalize_method: str = "relative_to_wrist",
    include_visibility: bool = False
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Build complete dataset by walking through raw ISL folder structure.
    
    Processes:
    - Kids / Teenagers / Adults
    - Full Sleeves / Half Sleeves
    - A-Z, 0-9, Hindi vowels
    
    Args:
        raw_data_path (str): Path to raw Mendeley ISL dataset
        landmark_extractor: HandLandmarkExtractor instance
        normalize_method (str): How to normalize landmarks
        include_visibility (bool): Include z-coordinate
        
    Returns:
        Tuple containing:
        - X (np.ndarray): Feature matrix, shape (N, 126)
        - y (np.ndarray): Labels, shape (N,)
        - failed_files (List[str]): Paths that failed to process
    """
    raw_path = Path(raw_data_path)
    
    if not raw_path.exists():
        logger.error(f"Raw dataset path not found: {raw_data_path}")
        return np.array([]), np.array([]), []
    
    X_list = []
    y_list = []
    failed_files = []
    
    # Walk through all subdirectories
    image_files = list(raw_path.rglob("*.jpeg")) + list(raw_path.rglob("*.jpg")) + list(raw_path.rglob("*.png"))
    
    logger.info(f"Found {len(image_files)} total images in dataset")
    
    # Process each image
    for idx, image_path in enumerate(tqdm(image_files, desc="Extracting landmarks")):
        try:
            # Extract landmarks
            landmarks_left, landmarks_right = landmark_extractor.extract_from_image(str(image_path))
            
            # Skip if no hands detected
            if landmarks_left is None and landmarks_right is None:
                failed_files.append((str(image_path), "No hands detected"))
                continue
            
            # Normalize and flatten (from preprocessing module)
            # This calls prepare_features - you'll import it
            features = prepare_features(
                landmarks_left,
                landmarks_right,
                normalize_method=normalize_method,
                include_visibility=include_visibility
            )
            
            if features is None:
                failed_files.append((str(image_path), "Feature preparation failed"))
                continue
            
            # Extract label from path
            label = extract_label_from_path(str(image_path))
            
            X_list.append(features)
            y_list.append(label)
            
        except Exception as e:
            failed_files.append((str(image_path), str(e)))
        
        if (idx + 1) % 1000 == 0:
            logger.info(f"Processed {idx + 1}/{len(image_files)} images. "
                        f"Valid: {len(X_list)}, Failed: {len(failed_files)}")
    
    # Convert to numpy arrays
    X = np.array(X_list) if X_list else np.array([]).reshape(0, 126)
    y = np.array(y_list) if y_list else np.array([])
    
    logger.info(f"Dataset building complete:")
    logger.info(f"  - Valid samples: {len(X)}")
    logger.info(f"  - Failed samples: {len(failed_files)}")
    logger.info(f"  - Feature shape: {X.shape}")
    logger.info(f"  - Unique labels: {len(np.unique(y))}")
    
    return X, y, failed_files


def save_dataset(
    X: np.ndarray,
    y: np.ndarray,
    output_dir: str
) -> bool:
    """
    Save extracted features and labels to disk as numpy files.
    
    Args:
        X (np.ndarray): Feature matrix
        y (np.ndarray): Labels array
        output_dir (str): Directory to save files
        
    Returns:
        bool: True if successful
    """
    try:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        features_file = output_path / "features.npy"
        labels_file = output_path / "labels.npy"
        
        np.save(features_file, X)
        np.save(labels_file, y)
        
        logger.info(f"Dataset saved:")
        logger.info(f"  - Features: {features_file}")
        logger.info(f"  - Labels: {labels_file}")
        
        return True
        
    except Exception as e:
        logger.error(f"Error saving dataset: {e}")
        return False


def load_dataset(
    features_file: str,
    labels_file: str
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load pre-extracted features and labels from disk.
    
    Args:
        features_file (str): Path to features.npy
        labels_file (str): Path to labels.npy
        
    Returns:
        Tuple[np.ndarray, np.ndarray]: (X, y)
    """
    try:
        X = np.load(features_file)
        y = np.load(labels_file)
        
        logger.info(f"Dataset loaded:")
        logger.info(f"  - Features shape: {X.shape}")
        logger.info(f"  - Labels shape: {y.shape}")
        
        return X, y
        
    except Exception as e:
        logger.error(f"Error loading dataset: {e}")
        return np.array([]), np.array([])


def get_dataset_stats(X: np.ndarray, y: np.ndarray) -> dict:
    """
    Get statistics about the dataset.
    
    Args:
        X (np.ndarray): Feature matrix
        y (np.ndarray): Labels
        
    Returns:
        dict: Dataset statistics
    """
    unique_labels, counts = np.unique(y, return_counts=True)
    
    stats = {
        'total_samples': len(X),
        'num_classes': len(unique_labels),
        'feature_dim': X.shape[1] if X.ndim > 1 else 0,
        'class_distribution': dict(zip(unique_labels, counts)),
        'imbalance_ratio': float(np.max(counts) / np.min(counts)) if len(counts) > 0 else 0
    }
    
    return stats


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # This would be run like:
    # from src.features.mediapipe_landmarks import HandLandmarkExtractor
    # extractor = HandLandmarkExtractor()
    # X, y, failed = build_dataset_from_directory("data/raw", extractor)
    # save_dataset(X, y, "data/processed")
    # stats = get_dataset_stats(X, y)
    # print(stats)
    
    logger.info("Dataset building module ready for use in training pipeline")