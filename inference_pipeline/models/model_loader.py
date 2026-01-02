"""
Model loading utilities for the inference pipeline.

This module provides the ModelLoader class for loading and managing the WeDLM
model and tokenizer using MLX-LM framework. It handles model downloading,
caching, and initialization with proper error handling.

The ModelLoader class wraps MLX-LM's load() function and provides a unified
interface for model and tokenizer access. It leverages MLX-LM's built-in
caching mechanism to avoid re-downloading the model on subsequent runs.

Example:
    >>> from inference_pipeline.models.model_loader import ModelLoader
    >>> loader = ModelLoader()
    >>> model, tokenizer = loader.load()
    >>> # Model and tokenizer are now ready for inference
    >>> from mlx_lm import generate
    >>> response = generate(model, tokenizer, prompt="Hello", max_tokens=50)
"""

import time
from pathlib import Path
from typing import Optional, Tuple

from inference_pipeline.config.settings import Config
from inference_pipeline.utils.cache import check_disk_space, get_cache_info
from inference_pipeline.utils.logging import get_logger
from inference_pipeline.utils.platform import check_apple_silicon

logger = get_logger(__name__)


class ModelLoader:
    """
    Model loader for WeDLM using MLX-LM framework.

    This class handles loading the WeDLM-8B-Instruct-MLX-4bit model and its
    tokenizer from Hugging Face using MLX-LM. It manages caching, error
    handling, and provides performance metrics for model loading.

    The loader ensures that:
    - The model is downloaded only on first run
    - Subsequent runs use cached model for fast startup
    - Cache directory can be customized via HF_HOME environment variable
    - Progress indication is shown during model download
    - Clear error messages guide the user on failures

    Attributes:
        model_id (str): Hugging Face model identifier
        cache_dir (Path): Directory for caching models and tokenizers
        _model: Cached model instance
        _tokenizer: Cached tokenizer instance

    Example:
        >>> from inference_pipeline.models.model_loader import ModelLoader
        >>> loader = ModelLoader()
        >>> model, tokenizer = loader.load()
        >>> print(f"Model loaded in {loader.load_time:.2f}s")
    """

    def __init__(self, model_id: Optional[str] = None, cache_dir: Optional[Path] = None):
        """
        Initialize the ModelLoader.

        Args:
            model_id (Optional[str]): Hugging Face model ID. If not provided,
                uses the default from Config.MODEL_ID
            cache_dir (Optional[Path]): Cache directory for models. If not provided,
                uses Config.CACHE_DIR

        Example:
            >>> loader = ModelLoader()
            >>> loader = ModelLoader(model_id="mlx-community/custom-model")
        """
        self.model_id = model_id or Config.MODEL_ID
        self.cache_dir = cache_dir or Config.CACHE_DIR
        self._model = None
        self._tokenizer = None
        self.load_time: float = 0.0
        logger.debug(f"ModelLoader initialized with model_id={self.model_id}")
        logger.debug(f"Cache directory: {self.cache_dir}")

    def load(self) -> Tuple:
        """
        Load model and tokenizer from Hugging Face using MLX-LM.

        This method uses MLX-LM's load() function to handle model and tokenizer
        loading. MLX-LM handles:
        - Downloading from Hugging Face Hub on first run
        - Caching for fast subsequent loads
        - Automatic quantization support (4-bit in this case)
        - Memory management and device placement

        Returns:
            Tuple: A tuple of (model, tokenizer) ready for inference

        Raises:
            ImportError: If MLX or MLX-LM is not installed
            RuntimeError: If platform check fails (non-Apple Silicon)
            ValueError: If model cannot be loaded from Hugging Face
            Exception: If unexpected error occurs during loading

        Example:
            >>> loader = ModelLoader()
            >>> model, tokenizer = loader.load()
            >>> # Model is now ready for inference
        """
        # Verify platform compatibility
        logger.info("Verifying platform compatibility...")
        try:
            check_apple_silicon()
        except RuntimeError as e:
            logger.error(f"Platform check failed: {e}")
            raise

        # Check for MLX-LM installation
        logger.info("Checking MLX-LM installation...")
        try:
            from mlx_lm import load
        except ImportError as e:
            error_msg = (
                f"MLX-LM is not installed. Please install it with:\n"
                f"  pip install mlx-lm>=0.1.0\n\n"
                f"Installation details: https://github.com/ml-explore/mlx-lm\n"
                f"Original error: {e}"
            )
            logger.error(error_msg)
            raise ImportError(error_msg)

        # Check for additional required dependencies
        logger.debug("Checking for huggingface-hub dependency...")
        try:
            import huggingface_hub  # noqa: F401
        except ImportError as e:
            error_msg = (
                f"huggingface-hub is not installed. Please install it with:\n"
                f"  pip install huggingface-hub>=0.16.0\n\n"
                f"This dependency is required for downloading models from Hugging Face Hub.\n"
                f"Original error: {e}"
            )
            logger.error(error_msg)
            raise ImportError(error_msg)

        # Check if model is already loaded (cached in memory)
        if self._model is not None and self._tokenizer is not None:
            logger.debug("Model already loaded in memory, returning cached instance")
            return self._model, self._tokenizer

        # Check disk space before attempting to download
        logger.info("Checking available disk space...")
        try:
            available_gb = check_disk_space(self.cache_dir, min_space_gb=5.0)
            logger.debug(f"Available disk space: {available_gb:.2f} GB")
        except OSError as e:
            # Log warning but don't fail - user may have permission issues
            logger.warning(f"Could not verify disk space: {e}")

        # Load model and tokenizer
        logger.info(f"Loading model from Hugging Face Hub: {self.model_id}")
        logger.info(f"Cache directory: {self.cache_dir}")

        start_time = time.time()

        try:
            # Use MLX-LM's load function which handles:
            # - Downloading model from HF Hub
            # - Tokenizer loading and initialization
            # - Quantization handling (4-bit for WeDLM)
            # - Automatic device placement
            logger.debug("Starting model load with MLX-LM...")
            model, tokenizer = load(self.model_id)

            self.load_time = time.time() - start_time
            logger.info(f"Model loaded successfully in {self.load_time:.2f}s")

            # Cache loaded model and tokenizer
            self._model = model
            self._tokenizer = tokenizer

            # Log model info
            try:
                # Try to get model info if available
                logger.debug(f"Model type: {type(model)}")
                logger.debug(f"Tokenizer type: {type(tokenizer)}")
            except Exception as e:
                logger.debug(f"Could not log model details: {e}")

            return model, tokenizer

        except FileNotFoundError as e:
            error_msg = (
                f"Model not found: {self.model_id}\n"
                f"Please verify the model ID is correct and available on Hugging Face.\n"
                f"Model page: https://huggingface.co/{self.model_id}\n"
                f"Original error: {e}"
            )
            logger.error(error_msg)
            raise ValueError(error_msg)

        except Exception as e:
            # Handle network errors specifically
            error_type = type(e).__name__
            error_details = str(e).lower()

            # Check for network-related errors
            is_network_error = any(
                keyword in error_details
                for keyword in [
                    "network", "connection", "timeout", "url", "socket",
                    "unable to connect", "no such file or directory",
                    "connection reset", "broken pipe", "refused",
                    "name or service not known", "getaddrinfo"
                ]
            ) or error_type in [
                "URLError", "ConnectionError", "TimeoutError",
                "OSError", "IOError"
            ]

            if is_network_error:
                error_msg = (
                    f"Network error while downloading model: {self.model_id}\n"
                    f"Error type: {error_type}\n"
                    f"Error details: {str(e)}\n\n"
                    f"Troubleshooting steps:\n"
                    f"1. Check your internet connection\n"
                    f"2. Verify Hugging Face Hub is accessible: https://huggingface.co/\n"
                    f"3. Try again - the download may resume from the cached partial files\n"
                    f"4. Check available disk space: {self._get_disk_space_status()}\n"
                    f"5. If download continues to fail, try clearing cache:\n"
                    f"   rm -rf {self.cache_dir}/hub/\n"
                    f"6. Check your network firewall/proxy settings if behind corporate network\n"
                    f"7. Try using a different network if available\n"
                )
            else:
                error_msg = (
                    f"Failed to load model {self.model_id}\n"
                    f"Error type: {error_type}\n"
                    f"Error details: {str(e)}\n\n"
                    f"Troubleshooting steps:\n"
                    f"1. Verify internet connection for model download\n"
                    f"2. Check available disk space (~5GB required)\n"
                    f"3. Verify MLX-LM installation: pip install mlx-lm>=0.1.0\n"
                    f"4. Verify huggingface-hub installation: pip install huggingface-hub>=0.16.0\n"
                    f"5. Check Apple Silicon compatibility\n"
                    f"6. Try clearing cache: rm -rf ~/.cache/huggingface/hub/\n"
                    f"7. Ensure model exists: https://huggingface.co/{self.model_id}\n"
                )

            logger.error(error_msg)
            raise RuntimeError(error_msg)

    def _get_disk_space_status(self) -> str:
        """
        Get a human-readable disk space status message.

        Returns:
            str: A formatted string describing available disk space

        Example:
            >>> loader = ModelLoader()
            >>> status = loader._get_disk_space_status()
            >>> print(status)
        """
        try:
            cache_info = get_cache_info(self.cache_dir)
            return (
                f"Available: {cache_info['available_gb']:.2f} GB, "
                f"Total cache size: {cache_info['cache_size_gb']:.2f} GB, "
                f"Disk usage: {cache_info['usage_percent']:.1f}%"
            )
        except Exception as e:
            # If we can't get disk info, return a generic message
            logger.debug(f"Could not get disk space status: {e}")
            return "Unable to determine disk space (check permissions)"

    def get_model(self):
        """
        Get the loaded model instance.

        Returns the model if already loaded, otherwise raises an error.
        Use this after calling load() to access the model directly.

        Returns:
            The MLX model instance

        Raises:
            RuntimeError: If model has not been loaded yet

        Example:
            >>> loader = ModelLoader()
            >>> loader.load()
            >>> model = loader.get_model()
        """
        if self._model is None:
            raise RuntimeError("Model not loaded. Call load() first.")
        return self._model

    def get_tokenizer(self):
        """
        Get the loaded tokenizer instance.

        Returns the tokenizer if already loaded, otherwise raises an error.
        Use this after calling load() to access the tokenizer directly.

        Returns:
            The tokenizer instance

        Raises:
            RuntimeError: If tokenizer has not been loaded yet

        Example:
            >>> loader = ModelLoader()
            >>> loader.load()
            >>> tokenizer = loader.get_tokenizer()
        """
        if self._tokenizer is None:
            raise RuntimeError("Tokenizer not loaded. Call load() first.")
        return self._tokenizer

    def is_loaded(self) -> bool:
        """
        Check if model and tokenizer are loaded.

        Returns:
            bool: True if both model and tokenizer are loaded, False otherwise

        Example:
            >>> loader = ModelLoader()
            >>> print(loader.is_loaded())  # False
            >>> loader.load()
            >>> print(loader.is_loaded())  # True
        """
        return self._model is not None and self._tokenizer is not None

    def get_model_id(self) -> str:
        """
        Get the model ID being used.

        Returns:
            str: The Hugging Face model ID

        Example:
            >>> loader = ModelLoader()
            >>> print(loader.get_model_id())
            'zimengxiong/WeDLM-8B-Instruct-MLX-4bit'
        """
        return self.model_id

    def get_cache_dir(self) -> Path:
        """
        Get the cache directory being used.

        Returns:
            Path: The cache directory path

        Example:
            >>> loader = ModelLoader()
            >>> print(loader.get_cache_dir())
            PosixPath('/home/user/.cache/huggingface')
        """
        return self.cache_dir
