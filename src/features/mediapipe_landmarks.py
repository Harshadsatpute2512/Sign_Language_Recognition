"""
MediaPipe Landmarks Extraction Module
Extract hand landmarks from images using MediaPipe Holistic.
Core feature extraction for static ISL sign recognition.
"""

import cv2
import mediapipe as mp
import numpy as np
import logging
from typing import Tuple, Optional
from pathlib import Path


logger = logging.getLogger(__name__)


class HandLandmarkExtractor:
    """
    Extract hand landmarks from images using MediaPipe Hands solution.
    Provides both single-frame and batch extraction capabilities.
    """
    
    def __init__(
        self,
        num_hands: int = 2,
        confidence_threshold: float = 0.5,
        static_image_mode: bool = True
    ):
        """
        Initialize MediaPipe Hand Landmark extractor.
        
        Args:
            num_hands (int): Number of hands to detect (1 or 2)
            confidence_threshold (float): Minimum detection confidence (0-1)
            static_image_mode (bool): True for images, False for video
        """
        self.num_hands = num_hands
        self.confidence_threshold = confidence_threshold
        self.static_image_mode = static_image_mode
        
        # Initialize MediaPipe Hands
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=static_image_mode,
            max_num_hands=num_hands,
            min_detection_confidence=confidence_threshold,
            min_tracking_confidence=confidence_threshold
        )
        
        logger.info(f"MediaPipe Hands initialized. "
                   f"num_hands={num_hands}, "
                   f"confidence={confidence_threshold}")
    
    def extract_from_image(self, image_path: str) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Extract hand landmarks from a single image file.
        
        Args:
            image_path (str): Path to image file
            
        Returns:
            Tuple[np.ndarray, np.ndarray]: (landmarks_left, landmarks_right)
                - Each is shape (21, 3) for 21 hand points with (x, y, z)
                - Returns None if hand not detected
        """
        try:
            # Use PIL for better unicode path support on Windows
            from PIL import Image
            image_pil = Image.open(image_path)
            
            if image_pil is None:
                logger.warning(f"Failed to read image: {image_path}")
                return None, None
            
            # Convert PIL to BGR (OpenCV format) then to RGB
            image = cv2.cvtColor(np.array(image_pil.convert('RGB')), cv2.COLOR_RGB2BGR)
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Extract landmarks
            landmarks_left, landmarks_right = self.extract_from_frame(image_rgb)
            
            return landmarks_left, landmarks_right
            
        except Exception as e:
            logger.error(f"Error extracting landmarks from {image_path}: {e}")
            return None, None
    
    def extract_from_frame(self, frame: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Extract hand landmarks from a single frame (numpy array).
        
        Args:
            frame (np.ndarray): Image frame in RGB format, shape (H, W, 3)
            
        Returns:
            Tuple[np.ndarray, np.ndarray]: (landmarks_left, landmarks_right)
                - Each is shape (21, 3) with (x, y, z) coordinates
                - Returns None if hand not detected
        """
        try:
            # Process frame with MediaPipe
            results = self.hands.process(frame)
            
            landmarks_left = None
            landmarks_right = None
            
            if results.multi_hand_landmarks is not None:
                # Get handedness info (which hand is which)
                handedness_list = results.multi_handedness
                
                for i, hand_landmarks in enumerate(results.multi_hand_landmarks):
                    # Extract (x, y, z) for all 21 landmarks
                    landmarks = np.array([
                        [lm.x, lm.y, lm.z]
                        for lm in hand_landmarks.landmark
                    ])
                    
                    # Determine if left or right hand
                    if i < len(handedness_list):
                        handedness = handedness_list[i].classification[0].label
                        
                        if handedness == "Right":
                            landmarks_right = landmarks
                        elif handedness == "Left":
                            landmarks_left = landmarks
                    
            return landmarks_left, landmarks_right
            
        except Exception as e:
            logger.error(f"Error extracting landmarks from frame: {e}")
            return None, None
    
    def extract_batch_from_directory(
        self,
        directory_path: str,
        extensions: Tuple[str] = ('.jpg', '.jpeg', '.png')
    ) -> Tuple[np.ndarray, list, list]:
        """
        Extract landmarks from all images in a directory.
        Useful for dataset preprocessing.
        
        Args:
            directory_path (str): Path to directory containing images
            extensions (Tuple[str]): Image file extensions to process
            
        Returns:
            Tuple containing:
            - features (np.ndarray): Shape (N, 84) flattened landmarks
            - file_paths (list): List of successfully processed image paths
            - errors (list): List of failed image paths with reasons
        """
        directory = Path(directory_path)
        
        if not directory.exists():
            logger.error(f"Directory not found: {directory_path}")
            return np.array([]), [], [f"Directory not found: {directory_path}"]
        
        # Find all image files
        image_files = []
        for ext in extensions:
            image_files.extend(directory.glob(f"*{ext}"))
            image_files.extend(directory.glob(f"*{ext.upper()}"))
        
        logger.info(f"Found {len(image_files)} images in {directory_path}")
        
        features_list = []
        valid_paths = []
        errors = []
        
        # Extract landmarks from each image
        for idx, image_path in enumerate(image_files):
            try:
                landmarks_left, landmarks_right = self.extract_from_image(str(image_path))
                
                if landmarks_left is None and landmarks_right is None:
                    errors.append((str(image_path), "No hands detected"))
                    continue
                
                # Prepare features (flatten and combine both hands)
                # If one hand missing, pad with zeros
                left_flat = landmarks_left.flatten() if landmarks_left is not None else np.zeros(63)
                right_flat = landmarks_right.flatten() if landmarks_right is not None else np.zeros(63)
                
                features = np.concatenate([left_flat, right_flat])
                features_list.append(features)
                valid_paths.append(str(image_path))
                
                if (idx + 1) % 100 == 0:
                    logger.info(f"Processed {idx + 1}/{len(image_files)} images")
                
            except Exception as e:
                errors.append((str(image_path), str(e)))
        
        # Convert to numpy array
        if features_list:
            features_array = np.array(features_list)
        else:
            features_array = np.array([]).reshape(0, 126)  # 21*3*2 = 126
        
        logger.info(f"Successfully extracted {len(valid_paths)} landmarks")
        if errors:
            logger.warning(f"Failed to extract landmarks from {len(errors)} images")
        
        return features_array, valid_paths, errors
    
    def draw_landmarks_on_frame(
        self,
        frame: np.ndarray,
        landmarks_left: Optional[np.ndarray] = None,
        landmarks_right: Optional[np.ndarray] = None,
        color: Tuple[int, int, int] = (0, 255, 0),
        thickness: int = 2
    ) -> np.ndarray:
        """
        Draw hand landmarks on frame for visualization.
        
        Args:
            frame (np.ndarray): Input frame (BGR format)
            landmarks_left (np.ndarray): Left hand landmarks (21, 3)
            landmarks_right (np.ndarray): Right hand landmarks (21, 3)
            color (Tuple): BGR color for points
            thickness (int): Thickness of drawn circles
            
        Returns:
            np.ndarray: Frame with drawn landmarks
        """
        try:
            frame_h, frame_w, _ = frame.shape
            
            # Draw left hand
            if landmarks_left is not None:
                for landmark in landmarks_left:
                    x = int(landmark[0] * frame_w)
                    y = int(landmark[1] * frame_h)
                    cv2.circle(frame, (x, y), radius=3, color=color, thickness=thickness)
            
            # Draw right hand
            if landmarks_right is not None:
                for landmark in landmarks_right:
                    x = int(landmark[0] * frame_w)
                    y = int(landmark[1] * frame_h)
                    cv2.circle(frame, (x, y), radius=3, color=(255, 0, 0), thickness=thickness)
            
            return frame
            
        except Exception as e:
            logger.error(f"Error drawing landmarks: {e}")
            return frame
    
    def __del__(self):
        """Cleanup MediaPipe resources."""
        if hasattr(self, 'hands'):
            self.hands.close()


if __name__ == "__main__":
    # Test landmark extraction
    logging.basicConfig(level=logging.INFO)
    
    extractor = HandLandmarkExtractor()
    
    # Example: Extract from a single image
    # image_path = "data/raw/Kids/Full Sleeves/A/image1.jpeg"
    # landmarks_left, landmarks_right = extractor.extract_from_image(image_path)
    # print(f"Left hand shape: {landmarks_left.shape if landmarks_left is not None else None}")
    # print(f"Right hand shape: {landmarks_right.shape if landmarks_right is not None else None}")
    
    # Example: Batch extract from directory
    # features, paths, errors = extractor.extract_batch_from_directory("data/raw/Kids/Full Sleeves/A")
    # print(f"Extracted features shape: {features.shape}")
    # print(f"Successfully processed: {len(paths)} images")
    # print(f"Errors: {len(errors)} images")