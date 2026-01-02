"""
Platform detection utilities for Apple Silicon compatibility.

This module provides functions to verify that the system is running on Apple
Silicon (ARM64) architecture, which is required for MLX framework support. It
detects platform incompatibilities early and provides helpful error messages.

Example:
    >>> from inference_pipeline.utils.platform import check_apple_silicon
    >>> is_compatible = check_apple_silicon()
    >>> if is_compatible:
    ...     print("Ready to run MLX inference")

Functions:
    check_apple_silicon(): Verify Apple Silicon compatibility and raise error if incompatible
    get_platform_info(): Get detailed platform information
    is_apple_silicon(): Check if system is Apple Silicon (non-raising version)
"""

import platform
import struct
from typing import Dict

from inference_pipeline.utils.logging import get_logger

logger = get_logger(__name__)


def is_apple_silicon() -> bool:
    """
    Check if the system is running on Apple Silicon (ARM64 architecture).

    This function performs a non-raising check by examining the system's
    architecture and OS. It's useful for conditional logic that doesn't
    require early termination on incompatibility.

    Returns:
        bool: True if system is Apple Silicon, False otherwise.

    Example:
        >>> if is_apple_silicon():
        ...     print("Apple Silicon detected")
        ... else:
        ...     print("Not Apple Silicon")
    """
    # Check if system is macOS
    if platform.system() != "Darwin":
        logger.debug(f"System is {platform.system()}, not macOS (Darwin)")
        return False

    # Check machine architecture
    machine = platform.machine()
    logger.debug(f"Machine architecture: {machine}")

    # Check if architecture is ARM64 (Apple Silicon)
    if machine == "arm64":
        logger.debug("Apple Silicon (ARM64) detected")
        return True

    # Also check struct.calcsize for additional verification
    # On ARM64, pointer size should be 8 bytes
    is_64bit = struct.calcsize("P") == 8
    logger.debug(f"64-bit architecture: {is_64bit}, pointer size: {struct.calcsize('P')} bytes")

    # Log what we found
    logger.debug(f"Architecture check: {machine} on {platform.system()}")
    return False


def get_platform_info() -> Dict[str, str]:
    """
    Get detailed platform and architecture information.

    This function collects comprehensive system information useful for
    debugging platform-related issues and logging diagnostic information.

    Returns:
        Dict[str, str]: Dictionary containing platform information with keys:
            - system: Operating system name (e.g., 'Darwin', 'Linux', 'Windows')
            - machine: Hardware architecture (e.g., 'arm64', 'x86_64')
            - python_version: Python interpreter version
            - processor: Processor name
            - is_apple_silicon: Whether system is Apple Silicon

    Example:
        >>> info = get_platform_info()
        >>> print(f"OS: {info['system']}, Arch: {info['machine']}")
    """
    info = {
        "system": platform.system(),
        "machine": platform.machine(),
        "python_version": platform.python_version(),
        "processor": platform.processor() or "unknown",
        "is_apple_silicon": str(is_apple_silicon()),
    }
    logger.debug(f"Platform info: {info}")
    return info


def check_apple_silicon() -> bool:
    """
    Verify Apple Silicon compatibility and raise helpful error if incompatible.

    This function checks if the system is running on Apple Silicon (ARM64
    architecture) and raises a descriptive error if not. It's the primary
    compatibility check used during application startup.

    Returns:
        bool: True if system is Apple Silicon.

    Raises:
        RuntimeError: If system is not Apple Silicon, with helpful message
            containing detected platform information and setup instructions.

    Example:
        >>> from inference_pipeline.utils.platform import check_apple_silicon
        >>> try:
        ...     check_apple_silicon()
        ...     print("Platform check passed")
        ... except RuntimeError as e:
        ...     print(f"Platform error: {e}")
    """
    if is_apple_silicon():
        logger.info("Platform check passed: Apple Silicon detected")
        return True

    # Get platform info for error message
    info = get_platform_info()

    # Build helpful error message
    error_message = (
        f"MLX framework requires Apple Silicon (ARM64 architecture).\n"
        f"Detected system:\n"
        f"  - OS: {info['system']}\n"
        f"  - Architecture: {info['machine']}\n"
        f"  - Python: {info['python_version']}\n"
        f"  - Processor: {info['processor']}\n\n"
        f"This inference pipeline is designed to run on macOS with Apple Silicon "
        f"(M1, M2, M3, M4, M5, or newer). Please ensure you are running on compatible "
        f"hardware or use a different inference framework for your system."
    )

    logger.error(error_message)
    raise RuntimeError(error_message)
