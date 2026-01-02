"""
Configuration management for the inference pipeline.

This module provides environment-based configuration settings for the WeDLM
inference pipeline, following the 12-factor app principles. Settings can be
overridden via environment variables with sensible defaults.

Example:
    >>> from inference_pipeline.config.settings import Config
    >>> Config.MODEL_ID
    'zimengxiong/WeDLM-8B-Instruct-MLX-4bit'
    >>> Config.MAX_TOKENS
    256
    >>> Config.TEMPERATURE
    0.7
"""

import os
from pathlib import Path
from typing import Optional


class Config:
    """
    Configuration class for the inference pipeline.

    All settings can be overridden via environment variables. Default values
    are provided for all configuration parameters, making the pipeline work
    out-of-the-box without requiring explicit configuration.

    Attributes:
        MODEL_ID (str): Hugging Face model identifier for the WeDLM model
        CACHE_DIR (Path): Directory for caching downloaded models and tokenizers
        MAX_TOKENS (int): Maximum number of tokens to generate in a single response
        TEMPERATURE (float): Temperature parameter for text generation (controls randomness)
        DEBUG (bool): Enable debug logging and verbose output
    """

    # Model Configuration
    MODEL_ID: str = os.getenv(
        "MODEL_ID",
        "zimengxiong/WeDLM-8B-Instruct-MLX-4bit"
    )
    """
    Hugging Face model ID for the WeDLM instruction-tuned model.
    Can be overridden with MODEL_ID environment variable.
    Default: zimengxiong/WeDLM-8B-Instruct-MLX-4bit
    """

    # Cache Configuration
    CACHE_DIR: Path = Path(
        os.getenv("HF_HOME", "~/.cache/huggingface")
    ).expanduser()
    """
    Directory where Hugging Face models and tokenizers are cached.
    Can be overridden with HF_HOME environment variable.
    Default: ~/.cache/huggingface
    """

    # Generation Parameters
    MAX_TOKENS: int = int(os.getenv("MAX_TOKENS", "256"))
    """
    Maximum number of tokens to generate in a single inference call.
    Can be overridden with MAX_TOKENS environment variable.
    Default: 256
    """

    TEMPERATURE: float = float(os.getenv("TEMPERATURE", "0.7"))
    """
    Temperature parameter for text generation (0.0 to 2.0).
    Lower values (e.g., 0.2) make output more deterministic.
    Higher values (e.g., 0.9) make output more creative and random.
    Can be overridden with TEMPERATURE environment variable.
    Default: 0.7
    """

    # Logging Configuration
    DEBUG: bool = os.getenv("DEBUG", "0").lower() in ("1", "true", "yes", "on")
    """
    Enable debug logging and verbose output.
    Can be overridden with DEBUG environment variable.
    Default: False
    """

    @classmethod
    def to_dict(cls) -> dict:
        """
        Export configuration as a dictionary.

        Returns:
            dict: Dictionary containing all configuration values
        """
        return {
            "MODEL_ID": cls.MODEL_ID,
            "CACHE_DIR": str(cls.CACHE_DIR),
            "MAX_TOKENS": cls.MAX_TOKENS,
            "TEMPERATURE": cls.TEMPERATURE,
            "DEBUG": cls.DEBUG,
        }

    @classmethod
    def validate(cls) -> Optional[str]:
        """
        Validate configuration values.

        Returns:
            Optional[str]: Error message if validation fails, None if valid
        """
        # Validate TEMPERATURE is in reasonable range
        if not (0.0 <= cls.TEMPERATURE <= 2.0):
            return f"TEMPERATURE must be between 0.0 and 2.0, got {cls.TEMPERATURE}"

        # Validate MAX_TOKENS is positive
        if cls.MAX_TOKENS <= 0:
            return f"MAX_TOKENS must be positive, got {cls.MAX_TOKENS}"

        # Validate MODEL_ID is not empty
        if not cls.MODEL_ID or not isinstance(cls.MODEL_ID, str):
            return f"MODEL_ID must be a non-empty string, got {cls.MODEL_ID}"

        return None
