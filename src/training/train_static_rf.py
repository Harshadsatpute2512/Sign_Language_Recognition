"""
Training Orchestrator Script - MAIN TRAINING PIPELINE
Orchestrates the complete workflow: data loading → feature extraction → model training.
This is the single entry point for all training operations.

Usage:
    python -m src.training.train_static_rf --mode extract_only
    python -m src.training.train_static_rf --mode train
    python -m src.training.train_static_rf --mode full
"""

import argparse
import numpy as np
import logging
from pathlib import Path
from sklearn.model_selection import train_test_split

# Import custom modules
# from src.config.config_loader import ConfigLoader, get_config
# from src.utils.logging_utils import setup_logger
# from src.features.mediapipe_landmarks import HandLandmarkExtractor
# from src.data.build_dataset import (
#     build_dataset_from_directory,
#     save_dataset,
#     load_dataset,
#     get_dataset_stats
# )
# from src.models.random_forest import SignLanguageRandomForest
# from src.utils.preprocessing import prepare_features


class TrainingPipeline:
    """
    Orchestrates the complete training pipeline.
    Handles data extraction, training, and evaluation.
    """
    
    def __init__(self, config):
        """
        Initialize training pipeline.
        
        Args:
            config (ConfigLoader): Configuration instance
        """
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # Initialize components
        self.landmark_extractor = None
        self.model = None
        self.X_train = None
        self.y_train = None
        self.X_test = None
        self.y_test = None
    
    def setup_directories(self):
        """Ensure all required directories exist."""
        self.config.ensure_directories_exist()
        self.logger.info("Directories setup complete")
    
    def extract_landmarks_phase(self):
        """
        Phase 1: Extract MediaPipe landmarks from raw dataset.
        
        Steps:
        1. Initialize MediaPipe Hand Landmark Extractor
        2. Walk through raw ISL dataset
        3. Extract and normalize landmarks
        4. Save features to disk
        """
        self.logger.info("="*60)
        self.logger.info("PHASE 1: LANDMARK EXTRACTION")
        self.logger.info("="*60)
        
        try:
            # Import here to avoid import errors if modules not set up yet
            from src.features.mediapipe_landmarks import HandLandmarkExtractor
            from src.data.build_dataset import (
                build_dataset_from_directory,
                save_dataset,
                get_dataset_stats
            )
            
            # Initialize extractor
            mp_config = self.config.get_dict('mediapipe')
            self.landmark_extractor = HandLandmarkExtractor(
                num_hands=mp_config.get('num_hands', 2),
                confidence_threshold=mp_config.get('confidence_threshold', 0.5)
            )
            
            self.logger.info(f"MediaPipe Extractor initialized")
            
            # Build dataset
            raw_path = self.config.get('data.raw_path')
            self.logger.info(f"Processing dataset from: {raw_path}")
            
            X, y, failed_files = build_dataset_from_directory(
                raw_data_path=raw_path,
                landmark_extractor=self.landmark_extractor,
                normalize_method=self.config.get('features.normalization_method'),
                include_visibility=self.config.get('features.use_hand_visibility', False)
            )
            
            # Print dataset statistics
            stats = get_dataset_stats(X, y)
            self._print_dataset_stats(stats)
            
            # Save dataset
            processed_path = self.config.get('data.processed_path')
            save_dataset(X, y, processed_path)
            
            self.logger.info("Landmark extraction phase complete")
            
            if failed_files:
                self.logger.warning(f"Failed to process {len(failed_files)} images")
                # Optionally save failed files to log
            
            return X, y
            
        except Exception as e:
            self.logger.error(f"Error in landmark extraction phase: {e}")
            raise
    
    def load_dataset_phase(self):
        """
        Phase 2: Load pre-extracted dataset from disk.
        
        Used if landmarks have already been extracted.
        """
        self.logger.info("="*60)
        self.logger.info("PHASE 2: LOADING EXTRACTED DATASET")
        self.logger.info("="*60)
        
        try:
            from src.data.build_dataset import load_dataset, get_dataset_stats
            
            features_file = self.config.get('data.features_file')
            labels_file = self.config.get('data.labels_file')
            
            X, y = load_dataset(features_file, labels_file)
            
            if len(X) == 0:
                raise ValueError("No dataset loaded. Run extraction phase first.")
            
            stats = get_dataset_stats(X, y)
            self._print_dataset_stats(stats)
            
            return X, y
            
        except Exception as e:
            self.logger.error(f"Error loading dataset: {e}")
            raise
    
    def split_dataset(self, X: np.ndarray, y: np.ndarray):
        """
        Phase 3: Split dataset into train/test sets.
        
        Args:
            X (np.ndarray): Features
            y (np.ndarray): Labels
        """
        self.logger.info("="*60)
        self.logger.info("PHASE 3: DATASET SPLITTING")
        self.logger.info("="*60)
        
        try:
            training_config = self.config.get_dict('training')
            test_size = training_config.get('test_size', 0.2)
            random_state = training_config.get('random_state', 42)
            
            # Split into train and test
            X_train, X_test, y_train, y_test = train_test_split(
                X, y,
                test_size=test_size,
                random_state=random_state,
                stratify=y  # Maintain class distribution
            )
            
            self.X_train = X_train
            self.X_test = X_test
            self.y_train = y_train
            self.y_test = y_test
            
            self.logger.info(f"Train set: {len(X_train)} samples")
            self.logger.info(f"Test set: {len(X_test)} samples")
            
        except Exception as e:
            self.logger.error(f"Error splitting dataset: {e}")
            raise
    
    def train_model_phase(self):
        """
        Phase 4: Train Random Forest model.
        
        Uses train set to fit the model.
        """
        self.logger.info("="*60)
        self.logger.info("PHASE 4: MODEL TRAINING")
        self.logger.info("="*60)
        
        try:
            from src.models.random_forest import SignLanguageRandomForest
            
            # Get hyperparameters
            rf_config = self.config.get_dict('random_forest')
            
            # Create and train model
            self.model = SignLanguageRandomForest(hyperparams=rf_config)
            self.model.fit(self.X_train, self.y_train)
            
            self.logger.info("Model training complete")
            
        except Exception as e:
            self.logger.error(f"Error training model: {e}")
            raise
    
    def evaluate_model_phase(self):
        """
        Phase 5: Evaluate model on test set.
        
        Returns metrics and feature importance.
        """
        self.logger.info("="*60)
        self.logger.info("PHASE 5: MODEL EVALUATION")
        self.logger.info("="*60)
        
        try:
            metrics = self.model.evaluate(self.X_test, self.y_test)
            
            self.logger.info("\nEvaluation Metrics:")
            for key, value in metrics.items():
                self.logger.info(f"  {key}: {value}")
            
            # Feature importance
            top_features = self.model.get_feature_importance(top_n=10)
            self.logger.info(f"\nTop 10 Important Features:")
            for idx, (feat_idx, importance) in enumerate(top_features, 1):
                self.logger.info(f"  {idx}. Feature {feat_idx}: {importance:.4f}")
            
            return metrics
            
        except Exception as e:
            self.logger.error(f"Error evaluating model: {e}")
            raise
    
    def save_model_phase(self):
        """
        Phase 6: Save trained model and label encoder to disk.
        """
        self.logger.info("="*60)
        self.logger.info("PHASE 6: SAVING MODEL")
        self.logger.info("="*60)
        
        try:
            model_path = self.config.get('models.rf_model_path')
            encoder_path = self.config.get('models.label_encoder_path')
            
            # Create models directory
            Path(model_path).parent.mkdir(parents=True, exist_ok=True)
            
            self.model.save_model(model_path)
            self.model.save_label_encoder(encoder_path)
            
            self.logger.info("Model and encoder saved successfully")
            
        except Exception as e:
            self.logger.error(f"Error saving model: {e}")
            raise
    
    def run_full_pipeline(self):
        """
        Run complete pipeline: extract → split → train → evaluate → save.
        """
        self.logger.info("\n" + "="*60)
        self.logger.info("STARTING FULL TRAINING PIPELINE")
        self.logger.info("="*60 + "\n")
        
        try:
            # Phase 1: Setup
            self.setup_directories()
            
            # Phase 2: Extract landmarks
            X, y = self.extract_landmarks_phase()
            
            # Phase 3: Split dataset
            self.split_dataset(X, y)
            
            # Phase 4: Train model
            self.train_model_phase()
            
            # Phase 5: Evaluate
            self.evaluate_model_phase()
            
            # Phase 6: Save
            self.save_model_phase()
            
            self.logger.info("\n" + "="*60)
            self.logger.info("TRAINING PIPELINE COMPLETE!")
            self.logger.info("="*60)
            
        except Exception as e:
            self.logger.error(f"Pipeline failed: {e}")
            raise
    
    def run_extract_only(self):
        """Extract landmarks only (don't train)."""
        self.setup_directories()
        self.extract_landmarks_phase()
    
    def run_train_only(self):
        """Train on already-extracted dataset."""
        self.setup_directories()
        X, y = self.load_dataset_phase()
        self.split_dataset(X, y)
        self.train_model_phase()
        self.evaluate_model_phase()
        self.save_model_phase()
    
    @staticmethod
    def _print_dataset_stats(stats: dict):
        """Pretty-print dataset statistics."""
        print("\n" + "="*60)
        print("DATASET STATISTICS")
        print("="*60)
        print(f"Total samples: {stats['total_samples']}")
        print(f"Number of classes: {stats['num_classes']}")
        print(f"Feature dimension: {stats['feature_dim']}")
        print(f"Class imbalance ratio: {stats['imbalance_ratio']:.2f}")
        print("\nClass distribution:")
        for label, count in sorted(stats['class_distribution'].items()):
            print(f"  {label}: {count} samples")
        print("="*60 + "\n")


def main():
    """
    Main entry point for training pipeline.
    """
    parser = argparse.ArgumentParser(
        description="ISL Static Sign Recognition Training Pipeline"
    )
    parser.add_argument(
        '--mode',
        choices=['extract_only', 'train', 'full'],
        default='full',
        help='Training mode: extract_only, train, or full pipeline'
    )
    parser.add_argument(
        '--config',
        default='configs/config.yaml',
        help='Path to configuration YAML file'
    )
    
    args = parser.parse_args()
    
    # Setup logging
    from src.utils.logging_utils import setup_logger
    from src.config.config_loader import ConfigLoader
    
    logging.basicConfig(level=logging.INFO)
    logger = setup_logger(
        name=__name__,
        log_file='logs/training.log',
        log_level='INFO'
    )
    
    # Load configuration
    config = ConfigLoader(args.config)
    config.print_summary()
    
    # Create pipeline
    pipeline = TrainingPipeline(config)
    
    # Run appropriate mode
    if args.mode == 'extract_only':
        logger.info("Running in EXTRACT ONLY mode")
        pipeline.run_extract_only()
    elif args.mode == 'train':
        logger.info("Running in TRAIN ONLY mode")
        pipeline.run_train_only()
    else:  # full
        logger.info("Running in FULL PIPELINE mode")
        pipeline.run_full_pipeline()


if __name__ == "__main__":
    main()