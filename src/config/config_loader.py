"""
Configuration Loader Module
Loads and manages YAML configuration file for the entire project.
Simple English, production-ready, with error handling.
"""

import os
import yaml
import logging
from typing import Dict, Any
from pathlib import Path


class ConfigLoader:
    """
    Load and manage configuration from YAML file.
    Provides a single point of access for all project settings.
    """
    
    def __init__(self, config_path: str = "configs/config.yaml"):
        """
        Initialize configuration loader.
        
        Args:
            config_path (str): Path to YAML configuration file
            
        Raises:
            FileNotFoundError: If config file does not exist
            yaml.YAMLError: If config file is malformed
        """
        self.config_path = Path(config_path)
        self.config = None
        self.logger = logging.getLogger(__name__)
        
        # Load configuration
        self._load_config()
        
    def _load_config(self) -> None:
        """
        Load YAML configuration file into memory.
        
        Raises:
            FileNotFoundError: If config file not found
            yaml.YAMLError: If YAML parsing fails
        """
        try:
            if not self.config_path.exists():
                raise FileNotFoundError(f"Config file not found: {self.config_path}")
            
            with open(self.config_path, 'r', encoding='utf-8') as f:
                self.config = yaml.safe_load(f)
            
            self.logger.info(f"Configuration loaded successfully from {self.config_path}")
            
        except FileNotFoundError as e:
            self.logger.error(f"Config file not found: {e}")
            raise
        except yaml.YAMLError as e:
            self.logger.error(f"Error parsing YAML config: {e}")
            raise
            
    def get(self, key: str, default: Any = None) -> Any:
        """
        Get configuration value by dot-notation key.
        
        Examples:
            config.get('data.raw_path')
            config.get('random_forest.n_estimators')
            config.get('non_existent_key', default=100)
        
        Args:
            key (str): Configuration key (supports nested keys with dots)
            default (Any): Default value if key not found
            
        Returns:
            Any: Configuration value or default
        """
        if self.config is None:
            return default
        
        # Split key by dots for nested access
        keys = key.split('.')
        value = self.config
        
        try:
            for k in keys:
                value = value[k]
            return value
        except (KeyError, TypeError):
            self.logger.warning(f"Config key not found: {key}, using default: {default}")
            return default
    
    def get_dict(self, section: str) -> Dict[str, Any]:
        """
        Get entire configuration section as dictionary.
        
        Args:
            section (str): Section name (e.g., 'data', 'random_forest')
            
        Returns:
            Dict[str, Any]: Configuration dictionary for that section
        """
        return self.get(section, default={})
    
    def ensure_directories_exist(self) -> None:
        """
        Create necessary directories from configuration paths.
        Ensures all paths defined in config exist before training.
        """
        directories = [
            self.get('data.raw_path'),
            self.get('data.processed_path'),
            self.get('logging.log_dir'),
        ]
        
        # Also extract directory from model paths
        rf_model = self.get('models.rf_model_path')
        if rf_model:
            directories.append(str(Path(rf_model).parent))
        
        label_encoder = self.get('models.label_encoder_path')
        if label_encoder:
            directories.append(str(Path(label_encoder).parent))
        
        for directory in directories:
            if directory and isinstance(directory, str):
                Path(directory).mkdir(parents=True, exist_ok=True)
                self.logger.info(f"Directory ready: {directory}")
    
    def print_summary(self) -> None:
        """
        Print configuration summary for debugging.
        """
        if self.config is None:
            print("No configuration loaded")
            return
        
        print("\n" + "="*60)
        print("CONFIGURATION SUMMARY")
        print("="*60)
        
        for key, value in self.config.items():
            print(f"\n[{key.upper()}]")
            if isinstance(value, dict):
                for sub_key, sub_value in value.items():
                    # Handle unicode characters safely
                    try:
                        print(f"  {sub_key}: {sub_value}")
                    except UnicodeEncodeError:
                        # Fallback for terminals that don't support unicode
                        safe_value = str(sub_value).encode('utf-8', 'ignore').decode('utf-8')
                        print(f"  {sub_key}: {safe_value}")
            else:
                print(f"  {value}")
        
        print("\n" + "="*60 + "\n")


# Global config instance (singleton pattern)
_config_instance = None


def get_config(config_path: str = "configs/config.yaml") -> ConfigLoader:
    """
    Get or create global configuration instance.
    Ensures only one config is loaded across the entire project.
    
    Args:
        config_path (str): Path to config file
        
    Returns:
        ConfigLoader: Configuration instance
    """
    global _config_instance
    if _config_instance is None:
        _config_instance = ConfigLoader(config_path)
    return _config_instance


if __name__ == "__main__":
    # Test configuration loading
    import sys
    logging.basicConfig(level=logging.INFO)
    
    try:
        config = ConfigLoader("configs/config.yaml")
        config.print_summary()
        
        # Test accessing values
        print("Sample accesses:")
        print(f"Raw data path: {config.get('data.raw_path')}")
        print(f"RF n_estimators: {config.get('random_forest.n_estimators')}")
        print(f"Non-existent key: {config.get('not.a.key', default='N/A')}")
        
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)