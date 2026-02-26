"""
Inference Module - Single-Frame Prediction
Loads trained model and makes predictions on real-time camera frames.
Used by the web app for live sign recognition.
"""

import numpy as np
import cv2
import logging
from typing import Tuple, Optional

# from src.models.random_forest import SignLanguageRandomForest
# from src.features.mediapipe_landmarks import HandLandmarkExtractor
# from src.utils.preprocessing import prepare_features


logger = logging.getLogger(__name__)


class SignInference:
    """
    Inference engine for static sign recognition.
    Loads model once and makes fast predictions on frames.
    """
    
    def __init__(
        self,
        model_path: str,
        encoder_path: str,
        confidence_threshold: float = 0.3
    ):
        """
        Initialize inference engine.
        
        Args:
            model_path (str): Path to trained Random Forest model
            encoder_path (str): Path to label encoder
            confidence_threshold (float): Min confidence to display prediction
        """
        from src.models.random_forest import SignLanguageRandomForest
        
        self.model = SignLanguageRandomForest.load_model(model_path, encoder_path)
        self.confidence_threshold = confidence_threshold
        
        logger.info(f"Inference engine initialized")
        logger.info(f"Classes: {self.model.classes}")
    
    def predict_from_frame(
        self,
        frame: np.ndarray,
        landmark_extractor,
        normalize_method: str = "relative_to_wrist"
    ) -> Tuple[Optional[str], float]:
        """
        Predict sign from a single camera frame.
        
        Args:
            frame (np.ndarray): Video frame in BGR format (from cv2.VideoCapture)
            landmark_extractor: HandLandmarkExtractor instance
            normalize_method (str): Normalization method for landmarks
            
        Returns:
            Tuple[str, float]: (predicted_label, confidence)
                - Returns (None, 0.0) if confidence below threshold or no hands detected
        """
        try:
            from src.utils.preprocessing import prepare_features
            
            # Convert BGR to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Extract landmarks
            landmarks_left, landmarks_right = landmark_extractor.extract_from_frame(frame_rgb)
            
            # Prepare features
            features = prepare_features(
                landmarks_left,
                landmarks_right,
                normalize_method=normalize_method,
                include_visibility=False
            )
            
            # No landmarks detected
            if features is None:
                return None, 0.0
            
            # Make prediction
            label, confidence = self.model.predict(features)
            
            # Check confidence threshold
            if confidence < self.confidence_threshold:
                return None, confidence
            
            return label, confidence
            
        except Exception as e:
            logger.error(f"Error during prediction: {e}")
            return None, 0.0
    
    def predict_with_visualization(
        self,
        frame: np.ndarray,
        landmarks_left: Optional[np.ndarray],
        landmarks_right: Optional[np.ndarray],
        label: Optional[str],
        confidence: float
    ) -> np.ndarray:
        """
        Add landmarks and prediction text to frame for display.
        
        Args:
            frame (np.ndarray): Input frame
            landmarks_left (np.ndarray): Left hand landmarks
            landmarks_right (np.ndarray): Right hand landmarks
            label (str): Predicted label
            confidence (float): Prediction confidence
            
        Returns:
            np.ndarray: Frame with overlays
        """
        try:
            from src.features.mediapipe_landmarks import HandLandmarkExtractor
            extractor = HandLandmarkExtractor()
            
            # Draw landmarks
            frame = extractor.draw_landmarks_on_frame(
                frame,
                landmarks_left,
                landmarks_right,
                color=(0, 255, 0),
                thickness=2
            )
            
            # Add prediction text at bottom
            if label is not None:
                text = f"{label} ({confidence:.2f})"
                cv2.putText(
                    frame,
                    text,
                    (10, frame.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.5,
                    (0, 255, 0),
                    3
                )
            
            return frame
            
        except Exception as e:
            logger.error(f"Error adding visualization: {e}")
            return frame
    
    def get_top_k_predictions(
        self,
        features: np.ndarray,
        k: int = 5
    ) -> list:
        """
        Get top K predictions with probabilities.
        
        Args:
            features (np.ndarray): Feature vector
            k (int): Number of top predictions
            
        Returns:
            list: List of (label, probability) tuples
        """
        try:
            proba = self.model.predict_proba(features)
            
            top_indices = np.argsort(proba)[::-1][:k]
            top_predictions = [
                (self.model.classes[idx], float(proba[idx]))
                for idx in top_indices
            ]
            
            return top_predictions
            
        except Exception as e:
            logger.error(f"Error getting top predictions: {e}")
            return []


class TranscriptManager:
    """
    Manage transcript history of predictions.
    Stores and exports sign predictions as subtitles.
    """
    
    def __init__(self, max_history: int = 500):
        """
        Initialize transcript manager.
        
        Args:
            max_history (int): Maximum number of predictions to keep
        """
        self.max_history = max_history
        self.transcript = []
    
    def add_prediction(self, label: str, confidence: float, timestamp: float = None):
        """
        Add prediction to transcript.
        
        Args:
            label (str): Predicted sign label
            confidence (float): Confidence score
            timestamp (float): Timestamp of prediction
        """
        if label is None:
            return
        
        import time
        if timestamp is None:
            timestamp = time.time()
        
        entry = {
            'label': label,
            'confidence': confidence,
            'timestamp': timestamp
        }
        
        self.transcript.append(entry)
        
        # Keep only max_history entries
        if len(self.transcript) > self.max_history:
            self.transcript = self.transcript[-self.max_history:]
    
    def get_transcript(self) -> list:
        """Get full transcript."""
        return self.transcript.copy()
    
    def get_subtitle_text(self) -> str:
        """
        Get formatted subtitle text from recent predictions.
        
        Returns subtitle as space-separated letters/signs.
        """
        if not self.transcript:
            return ""
        
        # Get unique labels from last N predictions
        labels = [entry['label'] for entry in self.transcript[-20:]]
        
        # Remove consecutive duplicates (smoothing)
        filtered = []
        for label in labels:
            if not filtered or filtered[-1] != label:
                filtered.append(label)
        
        return " ".join(filtered)
    
    def export_transcript(self, format: str = "txt") -> str:
        """
        Export transcript as string.
        
        Args:
            format (str): "txt" or "csv"
            
        Returns:
            str: Formatted transcript
        """
        if format == "csv":
            lines = ["Label,Confidence,Timestamp"]
            for entry in self.transcript:
                lines.append(f"{entry['label']},{entry['confidence']:.3f},{entry['timestamp']:.2f}")
            return "\n".join(lines)
        else:  # txt
            lines = []
            for entry in self.transcript:
                lines.append(f"{entry['label']} ({entry['confidence']:.2f})")
            return "\n".join(lines)
    
    def clear_transcript(self):
        """Clear all transcript history."""
        self.transcript = []
    
    def get_stats(self) -> dict:
        """Get transcript statistics."""
        if not self.transcript:
            return {}
        
        labels = [e['label'] for e in self.transcript]
        unique_labels, counts = np.unique(labels, return_counts=True)
        
        return {
            'total_predictions': len(self.transcript),
            'unique_signs': len(unique_labels),
            'most_common_sign': unique_labels[np.argmax(counts)],
            'average_confidence': float(np.mean([e['confidence'] for e in self.transcript]))
        }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Test inference
    # inference = SignInference("models/rf_model.joblib", "models/label_encoder.joblib")
    # transcript = TranscriptManager()
    
    # Add some dummy predictions
    # for i in range(10):
    #     transcript.add_prediction("A", 0.95)
    #     transcript.add_prediction("B", 0.87)
    
    # print("Transcript:", transcript.get_subtitle_text())
    # print("Export:", transcript.export_transcript("txt"))
    # print("Stats:", transcript.get_stats())