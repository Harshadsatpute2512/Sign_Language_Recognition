"""
Random Forest Model Module
Train, evaluate, and use RandomForestClassifier for ISL sign recognition.
Handles model persistence (save/load) using joblib.
"""

import numpy as np
import logging
from typing import Tuple
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import joblib


logger = logging.getLogger(__name__)


class SignLanguageRandomForest:
    """
    Random Forest classifier for static sign language recognition.
    Handles training, evaluation, and inference.
    """
    
    def __init__(self, hyperparams: dict):
        """
        Initialize Random Forest classifier with hyperparameters.
        
        Args:
            hyperparams (dict): Hyperparameters from config
                {
                    'n_estimators': 200,
                    'max_depth': 20,
                    'min_samples_split': 5,
                    'min_samples_leaf': 2,
                    'random_state': 42,
                    'n_jobs': -1,
                    'criterion': 'gini'
                }
        """
        self.hyperparams = hyperparams
        
        # Initialize Random Forest
        self.model = RandomForestClassifier(
            n_estimators=hyperparams.get('n_estimators', 200),
            max_depth=hyperparams.get('max_depth', 20),
            min_samples_split=hyperparams.get('min_samples_split', 5),
            min_samples_leaf=hyperparams.get('min_samples_leaf', 2),
            random_state=hyperparams.get('random_state', 42),
            n_jobs=hyperparams.get('n_jobs', -1),
            criterion=hyperparams.get('criterion', 'gini')
        )
        
        # Label encoder for sign classes
        self.label_encoder = LabelEncoder()
        self.classes = None
        
        logger.info("Random Forest model initialized with hyperparameters")
    
    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        """
        Train Random Forest on landmark features.
        
        Args:
            X_train (np.ndarray): Training features, shape (N, 126)
            y_train (np.ndarray): Training labels, shape (N,) as strings
        """
        try:
            logger.info(f"Training on {len(X_train)} samples")
            
            # Encode labels (convert string class names to integers)
            y_encoded = self.label_encoder.fit_transform(y_train)
            self.classes = self.label_encoder.classes_
            
            logger.info(f"Classes: {self.classes}")
            
            # Train model
            self.model.fit(X_train, y_encoded)
            
            logger.info("Model training completed successfully")
            
        except Exception as e:
            logger.error(f"Error during training: {e}")
            raise
    
    def predict(self, X: np.ndarray) -> Tuple[str, float]:
        """
        Predict sign label for a single feature vector.
        
        Args:
            X (np.ndarray): Feature vector, shape (126,) or (N, 126) for batch
            
        Returns:
            Tuple[str, float]: (predicted_label, confidence)
                - If batch input: returns prediction for first sample only
                - confidence = probability of predicted class
        """
        try:
            # Handle single sample
            if X.ndim == 1:
                X = X.reshape(1, -1)
            
            # Get prediction
            y_pred = self.model.predict(X)[0]
            
            # Get probabilities
            y_proba = self.model.predict_proba(X)[0]
            confidence = np.max(y_proba)
            
            # Decode label
            label = self.label_encoder.inverse_transform([y_pred])[0]
            
            return label, confidence
            
        except Exception as e:
            logger.error(f"Error during prediction: {e}")
            return None, 0.0
    
    def predict_batch(self, X: np.ndarray) -> np.ndarray:
        """
        Predict labels for multiple samples.
        
        Args:
            X (np.ndarray): Feature matrix, shape (N, 126)
            
        Returns:
            np.ndarray: Predicted labels as strings, shape (N,)
        """
        try:
            y_pred_encoded = self.model.predict(X)
            y_pred = self.label_encoder.inverse_transform(y_pred_encoded)
            return y_pred
            
        except Exception as e:
            logger.error(f"Error during batch prediction: {e}")
            return np.array([])
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Get probability predictions for all classes.
        
        Args:
            X (np.ndarray): Feature vector, shape (126,)
            
        Returns:
            np.ndarray: Probabilities for each class, shape (num_classes,)
        """
        try:
            if X.ndim == 1:
                X = X.reshape(1, -1)
            
            return self.model.predict_proba(X)[0]
            
        except Exception as e:
            logger.error(f"Error getting probabilities: {e}")
            return np.array([])
    
    def evaluate(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray
    ) -> dict:
        """
        Evaluate model on test set and return metrics.
        
        Args:
            X_test (np.ndarray): Test features, shape (N, 126)
            y_test (np.ndarray): Test labels, shape (N,) as strings
            
        Returns:
            dict: Evaluation metrics
        """
        try:
            # Encode test labels
            y_test_encoded = self.label_encoder.transform(y_test)
            
            # Get predictions
            y_pred_encoded = self.model.predict(X_test)
            
            # Calculate metrics
            accuracy = accuracy_score(y_test_encoded, y_pred_encoded)
            precision = precision_score(y_test_encoded, y_pred_encoded, average='weighted', zero_division=0)
            recall = recall_score(y_test_encoded, y_pred_encoded, average='weighted', zero_division=0)
            f1 = f1_score(y_test_encoded, y_pred_encoded, average='weighted', zero_division=0)
            
            metrics = {
                'accuracy': float(accuracy),
                'precision': float(precision),
                'recall': float(recall),
                'f1': float(f1),
                'num_classes': len(self.classes),
                'num_test_samples': len(X_test)
            }
            
            logger.info(f"Evaluation metrics - Accuracy: {accuracy:.4f}, F1: {f1:.4f}")
            
            return metrics
            
        except Exception as e:
            logger.error(f"Error during evaluation: {e}")
            return {}
    
    def save_model(self, model_path: str) -> bool:
        """
        Save trained model to disk using joblib.
        
        Args:
            model_path (str): Path to save model file
            
        Returns:
            bool: True if successful, False otherwise
        """
        try:
            joblib.dump(self.model, model_path)
            logger.info(f"Model saved to {model_path}")
            return True
            
        except Exception as e:
            logger.error(f"Error saving model: {e}")
            return False
    
    def save_label_encoder(self, encoder_path: str) -> bool:
        """
        Save label encoder to disk.
        
        Args:
            encoder_path (str): Path to save encoder file
            
        Returns:
            bool: True if successful, False otherwise
        """
        try:
            joblib.dump(self.label_encoder, encoder_path)
            logger.info(f"Label encoder saved to {encoder_path}")
            return True
            
        except Exception as e:
            logger.error(f"Error saving label encoder: {e}")
            return False
    
    @classmethod
    def load_model(cls, model_path: str, encoder_path: str):
        """
        Load pre-trained model and label encoder from disk.
        
        Args:
            model_path (str): Path to model file
            encoder_path (str): Path to label encoder file
            
        Returns:
            SignLanguageRandomForest: Loaded model instance
        """
        try:
            # Create instance
            instance = cls(hyperparams={})
            
            # Load model and encoder
            instance.model = joblib.load(model_path)
            instance.label_encoder = joblib.load(encoder_path)
            instance.classes = instance.label_encoder.classes_
            
            logger.info(f"Model loaded from {model_path}")
            logger.info(f"Label encoder loaded from {encoder_path}")
            logger.info(f"Classes: {instance.classes}")
            
            return instance
            
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            raise
    
    def get_feature_importance(self, top_n: int = 20) -> list:
        """
        Get most important features for the model.
        
        Args:
            top_n (int): Number of top features to return
            
        Returns:
            list: List of (feature_index, importance_value) tuples
        """
        try:
            importances = self.model.feature_importances_
            indices = np.argsort(importances)[::-1][:top_n]
            
            top_features = [(int(idx), float(importances[idx])) for idx in indices]
            return top_features
            
        except Exception as e:
            logger.error(f"Error getting feature importance: {e}")
            return []


if __name__ == "__main__":
    # Test Random Forest model
    logging.basicConfig(level=logging.INFO)
    
    # Create dummy data
    X_train = np.random.rand(100, 126)
    y_train = np.array(['A', 'B', 'C'] * 33 + ['A'])
    
    X_test = np.random.rand(20, 126)
    y_test = np.array(['A', 'B', 'C'] * 6 + ['A', 'B'])
    
    # Train model
    rf = SignLanguageRandomForest(hyperparams={'n_estimators': 50})
    rf.fit(X_train, y_train)
    
    # Predict
    label, confidence = rf.predict(X_test[0])
    print(f"Predicted: {label}, Confidence: {confidence:.3f}")
    
    # Evaluate
    metrics = rf.evaluate(X_test, y_test)
    print(f"Metrics: {metrics}")