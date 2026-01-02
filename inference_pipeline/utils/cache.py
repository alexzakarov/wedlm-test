"""
Cache management utilities for the inference pipeline.

This module provides utilities for managing model and tokenizer caches with
support for HF_HOME environment variable and disk space checking. It ensures
adequate disk space is available before downloading models and provides
diagnostic information about cache usage.

Example:
    >>> from inference_pipeline.utils.cache import check_disk_space, get_cache_dir
    >>> cache_dir = get_cache_dir()
    >>> print(f"Cache directory: {cache_dir}")
    >>> available = check_disk_space()
    >>> print(f"Available disk space: {available:.2f} GB")

Functions:
    get_cache_dir(): Get the cache directory path with HF_HOME support
    check_disk_space(): Check available disk space in cache directory
    get_cache_info(): Get detailed cache usage and disk space information
    clear_old_cache(): Remove old cache entries to free up space
"""

import shutil
from pathlib import Path
from typing import Dict, Optional

from inference_pipeline.config.settings import Config
from inference_pipeline.utils.logging import get_logger

logger = get_logger(__name__)


def get_cache_dir() -> Path:
    """
    Get the cache directory path with HF_HOME environment variable support.

    This function returns the directory where Hugging Face models and tokenizers
    are cached. It respects the HF_HOME environment variable if set, otherwise
    uses the default ~/.cache/huggingface directory.

    The function ensures the cache directory exists, creating it if necessary.
    It follows the Hugging Face Hub conventions for cache management.

    Returns:
        Path: The cache directory path as a Path object

    Example:
        >>> cache_dir = get_cache_dir()
        >>> print(f"Cache directory: {cache_dir}")
        >>> print(f"Cache exists: {cache_dir.exists()}")
    """
    # Get cache dir from Config (which already respects HF_HOME)
    cache_dir = Config.CACHE_DIR

    # Ensure cache directory exists
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        logger.debug(f"Cache directory: {cache_dir}")
    except OSError as e:
        error_msg = (
            f"Failed to create cache directory: {cache_dir}\n"
            f"Error: {e}\n"
            f"Please ensure you have write permissions to the parent directory."
        )
        logger.error(error_msg)
        raise

    return cache_dir


def check_disk_space(
    cache_dir: Optional[Path] = None,
    min_space_gb: float = 5.0
) -> float:
    """
    Check available disk space in the cache directory.

    This function checks the available disk space on the volume where the cache
    directory is located. It returns the amount of free space in GB and logs
    a warning if available space is below the minimum required amount for
    downloading and caching models.

    The WeDLM-8B model requires approximately 5GB of disk space when cached.

    Args:
        cache_dir (Optional[Path]): Cache directory to check. If not provided,
            uses the default cache directory from Config. Defaults to None.
        min_space_gb (float): Minimum required disk space in GB. Used for
            warnings if available space is below this threshold. Defaults to 5.0.

    Returns:
        float: Available disk space in GB

    Example:
        >>> available = check_disk_space()
        >>> print(f"Available: {available:.2f} GB")
        >>> if available < 5.0:
        ...     print("Warning: Insufficient disk space for model download")
    """
    if cache_dir is None:
        cache_dir = get_cache_dir()

    try:
        # Get disk usage statistics for the cache directory
        stat = shutil.disk_usage(str(cache_dir))
        available_gb = stat.free / (1024 ** 3)

        logger.debug(f"Disk space check for {cache_dir}:")
        logger.debug(f"  Total: {stat.total / (1024 ** 3):.2f} GB")
        logger.debug(f"  Used: {stat.used / (1024 ** 3):.2f} GB")
        logger.debug(f"  Available: {available_gb:.2f} GB")

        # Warn if space is below minimum required
        if available_gb < min_space_gb:
            warning_msg = (
                f"Low disk space warning: Only {available_gb:.2f} GB available.\n"
                f"Minimum recommended space for WeDLM-8B model: {min_space_gb} GB\n"
                f"Cache directory: {cache_dir}\n"
                f"Please free up disk space before downloading the model."
            )
            logger.warning(warning_msg)

        return available_gb

    except OSError as e:
        error_msg = (
            f"Failed to check disk space for {cache_dir}\n"
            f"Error: {e}"
        )
        logger.error(error_msg)
        raise


def get_cache_info(cache_dir: Optional[Path] = None) -> Dict[str, float]:
    """
    Get detailed cache usage and disk space information.

    This function provides comprehensive information about the cache directory
    including total size, available space, usage percentage, and other diagnostic
    information useful for monitoring cache performance and troubleshooting.

    Args:
        cache_dir (Optional[Path]): Cache directory to analyze. If not provided,
            uses the default cache directory from Config. Defaults to None.

    Returns:
        Dict[str, float]: Dictionary containing:
            - total_gb: Total disk space in GB
            - used_gb: Used disk space in GB
            - available_gb: Available disk space in GB
            - usage_percent: Percentage of disk space used (0-100)
            - cache_size_gb: Size of cache directory contents in GB

    Example:
        >>> info = get_cache_info()
        >>> print(f"Total: {info['total_gb']:.2f} GB")
        >>> print(f"Usage: {info['usage_percent']:.1f}%")
        >>> print(f"Cache size: {info['cache_size_gb']:.2f} GB")
    """
    if cache_dir is None:
        cache_dir = get_cache_dir()

    try:
        # Get disk statistics
        stat = shutil.disk_usage(str(cache_dir))
        total_gb = stat.total / (1024 ** 3)
        used_gb = stat.used / (1024 ** 3)
        available_gb = stat.free / (1024 ** 3)
        usage_percent = (used_gb / total_gb * 100) if total_gb > 0 else 0

        # Calculate cache directory size
        cache_size_gb = 0.0
        if cache_dir.exists():
            for item in cache_dir.rglob("*"):
                if item.is_file():
                    try:
                        cache_size_gb += item.stat().st_size / (1024 ** 3)
                    except (OSError, ValueError):
                        # Skip files we can't access
                        pass

        info = {
            "total_gb": round(total_gb, 2),
            "used_gb": round(used_gb, 2),
            "available_gb": round(available_gb, 2),
            "usage_percent": round(usage_percent, 1),
            "cache_size_gb": round(cache_size_gb, 2),
        }

        logger.debug(f"Cache info: {info}")
        return info

    except OSError as e:
        error_msg = (
            f"Failed to get cache information for {cache_dir}\n"
            f"Error: {e}"
        )
        logger.error(error_msg)
        raise


def clear_old_cache(cache_dir: Optional[Path] = None, age_days: int = 30) -> int:
    """
    Remove old cache entries to free up disk space.

    This function removes cached model files older than a specified age threshold.
    It's useful for cleaning up disk space when the cache directory grows too large.

    Warning: This function permanently deletes files. Use with caution.

    Args:
        cache_dir (Optional[Path]): Cache directory to clean. If not provided,
            uses the default cache directory from Config. Defaults to None.
        age_days (int): Remove files older than this many days. Defaults to 30.

    Returns:
        int: Number of files removed

    Example:
        >>> removed = clear_old_cache(age_days=30)
        >>> print(f"Removed {removed} old cache files")
    """
    import time

    if cache_dir is None:
        cache_dir = get_cache_dir()

    try:
        current_time = time.time()
        age_threshold = age_days * 24 * 3600  # Convert days to seconds
        removed_count = 0

        if not cache_dir.exists():
            logger.debug(f"Cache directory does not exist: {cache_dir}")
            return 0

        logger.info(f"Cleaning cache directory (age threshold: {age_days} days)...")

        for item in cache_dir.rglob("*"):
            if item.is_file():
                try:
                    file_age = current_time - item.stat().st_mtime
                    if file_age > age_threshold:
                        item.unlink()
                        removed_count += 1
                        logger.debug(f"Removed old cache file: {item}")
                except (OSError, ValueError):
                    # Skip files we can't delete
                    logger.debug(f"Could not remove cache file: {item}")

        logger.info(f"Cache cleanup completed: removed {removed_count} files")
        return removed_count

    except OSError as e:
        error_msg = (
            f"Failed to clean cache directory {cache_dir}\n"
            f"Error: {e}"
        )
        logger.error(error_msg)
        raise
