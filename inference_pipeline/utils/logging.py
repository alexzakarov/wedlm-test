"""
Logging utilities for the inference pipeline.

This module provides a centralized logging configuration for the WeDLM inference
pipeline. It supports debug and info level logging with consistent formatting
across all pipeline components.

Example:
    >>> from inference_pipeline.utils.logging import get_logger
    >>> logger = get_logger('model_loader')
    >>> logger.info('Model loading started')
    >>> logger.debug('Using cache directory: /path/to/cache')
"""

import logging
import sys
from typing import Optional

from inference_pipeline.config.settings import Config


# Configure root logger format
_LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
_LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def get_logger(name: str, level: Optional[str] = None) -> logging.Logger:
    """
    Get or create a logger with the specified name.

    This function creates a logger configured for the inference pipeline with
    consistent formatting. The logging level is determined by the DEBUG
    environment variable unless explicitly overridden.

    Args:
        name (str): The name for the logger, typically the module name.
        level (Optional[str]): Override logging level as string ('DEBUG', 'INFO',
            'WARNING', 'ERROR', 'CRITICAL'). If not provided, uses DEBUG config.

    Returns:
        logging.Logger: A configured logger instance.

    Example:
        >>> logger = get_logger('inference_pipeline.models')
        >>> logger.info('Starting inference')
        >>> logger.debug('Token count: 128')
    """
    logger = logging.getLogger(name)

    # Only add handler if this logger doesn't have one yet
    if not logger.handlers:
        # Create console handler
        handler = logging.StreamHandler(sys.stdout)

        # Create formatter
        formatter = logging.Formatter(_LOG_FORMAT, datefmt=_LOG_DATE_FORMAT)
        handler.setFormatter(formatter)

        # Add handler to logger
        logger.addHandler(handler)

    # Determine logging level
    if level is not None:
        # Use explicitly provided level
        log_level = getattr(logging, level.upper(), logging.INFO)
    elif Config.DEBUG:
        # Use DEBUG level if DEBUG config is enabled
        log_level = logging.DEBUG
    else:
        # Default to INFO level
        log_level = logging.INFO

    # Set logger level
    logger.setLevel(log_level)

    # Prevent propagation to root logger to avoid duplicate logs
    logger.propagate = False

    return logger


def configure_logging(debug: bool = False) -> None:
    """
    Configure root logger for the entire inference pipeline.

    This function sets up the root logger with appropriate handlers and
    formatting. It should be called once at application startup.

    Args:
        debug (bool): If True, set logging level to DEBUG. Otherwise, use INFO.

    Example:
        >>> configure_logging(debug=True)
        >>> logger = get_logger('app')
        >>> logger.debug('Debug logging enabled')
    """
    root_logger = logging.getLogger()

    # Remove any existing handlers
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)

    # Create console handler
    handler = logging.StreamHandler(sys.stdout)

    # Create formatter
    formatter = logging.Formatter(_LOG_FORMAT, datefmt=_LOG_DATE_FORMAT)
    handler.setFormatter(formatter)

    # Add handler to root logger
    root_logger.addHandler(handler)

    # Set logging level
    level = logging.DEBUG if debug else logging.INFO
    root_logger.setLevel(level)
