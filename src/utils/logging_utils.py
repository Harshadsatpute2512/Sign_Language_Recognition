"""
Logging Utilities Module
Setup centralized logging for training and inference.
Simple, clean, production-ready logging configuration.
"""

import logging
import logging.handlers
from pathlib import Path
from typing import Optional


class LoggerSetup:
    """
    Setup centralized logging for the entire project.
    Logs to both file and console with proper formatting.
    """
    
    def __init__(
        self,
        name: str,
        log_file: Optional[str] = None,
        log_level: str = "INFO"
    ):
        """
        Initialize logger with file and console handlers.
        
        Args:
            name (str): Logger name (usually __name__)
            log_file (str): Path to log file (optional)
            log_level (str): Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        """
        self.logger = logging.getLogger(name)
        self.logger.setLevel(getattr(logging, log_level.upper()))
        
        # Create formatters
        console_formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        
        # Add console handler (stdout)
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(console_formatter)
        self.logger.addHandler(console_handler)
        
        # Add file handler if log_file provided
        if log_file:
            # Ensure log directory exists
            log_path = Path(log_file)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            
            file_handler = logging.handlers.RotatingFileHandler(
                log_file,
                maxBytes=10*1024*1024,  # 10 MB
                backupCount=5
            )
            file_formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                datefmt='%Y-%m-%d %H:%M:%S'
            )
            file_handler.setFormatter(file_formatter)
            self.logger.addHandler(file_handler)
    
    def get_logger(self) -> logging.Logger:
        """Get the configured logger instance."""
        return self.logger


def setup_logger(
    name: str,
    log_file: Optional[str] = None,
    log_level: str = "INFO"
) -> logging.Logger:
    """
    Convenience function to setup and get a logger.
    
    Args:
        name (str): Logger name
        log_file (str): Path to log file
        log_level (str): Logging level
        
    Returns:
        logging.Logger: Configured logger instance
    """
    setup = LoggerSetup(name, log_file, log_level)
    return setup.get_logger()


# Example usage
if __name__ == "__main__":
    # Test logging setup
    logger = setup_logger(
        name=__name__,
        log_file="logs/test.log",
        log_level="DEBUG"
    )
    
    logger.debug("This is a debug message")
    logger.info("This is an info message")
    logger.warning("This is a warning message")
    logger.error("This is an error message")
    logger.critical("This is a critical message")