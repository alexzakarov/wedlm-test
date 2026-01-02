"""
Inference engine for text generation using MLX-LM.

This module provides the Inference class which wraps MLX-LM's generate()
function to provide a consistent interface for text generation with parameter
handling, performance metrics, and error handling.

The Inference class handles:
- Text generation with configurable parameters
- Performance metrics collection (tokens/sec, generation time)
- Parameter validation and error handling
- Proper integration with MLX-LM framework

Example:
    >>> from inference_pipeline.models.model_loader import ModelLoader
    >>> from inference_pipeline.models.inference import Inference
    >>> loader = ModelLoader()
    >>> model, tokenizer = loader.load()
    >>> inference = Inference(model, tokenizer)
    >>> response = inference.generate("What is AI?")
    >>> print(f"Response: {response['text']}")
    >>> print(f"Tokens/sec: {response['metrics']['tokens_per_sec']:.2f}")
"""

import time
from typing import Dict, Optional, Any

import psutil

from inference_pipeline.config.settings import Config
from inference_pipeline.utils.logging import get_logger

logger = get_logger(__name__)


class Inference:
    """
    Inference engine for text generation using MLX-LM.

    This class wraps MLX-LM's generate() function to provide a unified interface
    for text generation with parameter handling, performance metrics collection,
    and comprehensive error handling.

    The Inference class manages:
    - Text generation with configurable parameters (temperature, max_tokens)
    - Performance metrics (generation time, tokens/sec)
    - Input validation and edge case handling
    - Proper tokenizer integration

    Attributes:
        model: The loaded MLX model instance
        tokenizer: The loaded tokenizer instance
        last_metrics: Dictionary containing metrics from last generation

    Example:
        >>> from inference_pipeline.models.inference import Inference
        >>> inference = Inference(model, tokenizer)
        >>> result = inference.generate("Hello world", max_tokens=100)
        >>> print(result['text'])
        >>> print(result['metrics'])
    """

    def __init__(self, model: Any, tokenizer: Any):
        """
        Initialize the Inference engine.

        Args:
            model: The loaded MLX model instance
            tokenizer: The loaded tokenizer instance

        Raises:
            ValueError: If model or tokenizer is None

        Example:
            >>> inference = Inference(model, tokenizer)
        """
        if model is None:
            raise ValueError("Model cannot be None")
        if tokenizer is None:
            raise ValueError("Tokenizer cannot be None")

        self.model = model
        self.tokenizer = tokenizer
        self.last_metrics: Dict[str, Any] = {}

        # Initialize memory tracking
        self._process = psutil.Process()
        self._memory_baseline: Optional[float] = None

        logger.debug("Inference engine initialized")
        logger.debug(f"Model type: {type(model)}")
        logger.debug(f"Tokenizer type: {type(tokenizer)}")
        logger.debug(f"Initial process memory: {self._get_process_memory_mb():.2f} MB")

    def _get_process_memory_mb(self) -> float:
        """
        Get current process memory usage in MB.

        Returns:
            float: Memory usage in MB (RSS - resident set size)

        Example:
            >>> memory_mb = self._get_process_memory_mb()
            >>> print(f"Process memory: {memory_mb:.2f} MB")
        """
        try:
            return self._process.memory_info().rss / 1024 / 1024
        except Exception as e:
            logger.warning(f"Could not get process memory: {e}")
            return 0.0

    def _get_system_memory_info(self) -> Dict[str, float]:
        """
        Get system memory information in MB.

        Returns:
            Dict[str, float]: Dictionary with keys:
                - 'available_mb': Available system memory
                - 'used_mb': Used system memory
                - 'total_mb': Total system memory

        Example:
            >>> info = self._get_system_memory_info()
            >>> print(f"Available: {info['available_mb']:.2f} MB")
        """
        try:
            memory = psutil.virtual_memory()
            return {
                'available_mb': memory.available / 1024 / 1024,
                'used_mb': memory.used / 1024 / 1024,
                'total_mb': memory.total / 1024 / 1024,
            }
        except Exception as e:
            logger.warning(f"Could not get system memory info: {e}")
            return {
                'available_mb': 0.0,
                'used_mb': 0.0,
                'total_mb': 0.0,
            }

    def generate(
        self,
        prompt: str,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = 0.95,
    ) -> Dict[str, Any]:
        """
        Generate text using the loaded model.

        This method uses MLX-LM's generate() function to produce text completions.
        It handles parameter validation, performance metric collection, and error
        handling for the generation process.

        Args:
            prompt (str): The input prompt for text generation
            max_tokens (Optional[int]): Maximum tokens to generate. If None, uses Config.MAX_TOKENS
            temperature (Optional[float]): Temperature for sampling. If None, uses Config.TEMPERATURE
            top_p (Optional[float]): Top-p (nucleus) sampling parameter. Default 0.95

        Returns:
            Dict[str, Any]: Dictionary containing:
                - 'text' (str): Generated text response
                - 'metrics' (dict): Performance metrics including:
                    - 'generation_time_sec' (float): Time spent generating
                    - 'tokens_generated' (int): Number of tokens generated
                    - 'tokens_per_sec' (float): Generation speed in tokens/second
                    - 'prompt_length' (int): Length of input prompt in tokens
                    - 'memory_used_mb' (float): Memory used during generation in MB
                    - 'memory_peak_mb' (float): Peak memory usage in MB
                    - 'memory_before_mb' (float): Process memory before generation
                    - 'memory_after_mb' (float): Process memory after generation
                    - 'system_memory_available_mb' (float): System available memory in MB
                    - 'system_memory_used_mb' (float): System used memory in MB
                    - 'system_memory_total_mb' (float): System total memory in MB

        Raises:
            ValueError: If prompt is invalid or parameters are out of range
            RuntimeError: If generation fails or MLX-LM is not available
            Exception: For unexpected errors during generation

        Example:
            >>> result = inference.generate("What is Python?", max_tokens=256)
            >>> print(result['text'])
            >>> print(f"Speed: {result['metrics']['tokens_per_sec']:.2f} tokens/sec")
        """
        # Validate and normalize inputs
        # Check type first
        if not isinstance(prompt, str):
            raise ValueError(f"Prompt must be a string, got {type(prompt).__name__}")

        # Check for empty prompt (including whitespace-only)
        if not prompt or not prompt.strip():
            raise ValueError("Prompt cannot be empty or contain only whitespace")

        # Strip leading/trailing whitespace
        prompt = prompt.strip()

        # Define maximum input length (in characters)
        # This is a safety check to prevent extremely long inputs
        MAX_INPUT_CHARS = 10000  # ~2500 tokens on average

        if len(prompt) > MAX_INPUT_CHARS:
            error_msg = (
                f"Input prompt is too long ({len(prompt)} chars). "
                f"Maximum length is {MAX_INPUT_CHARS} characters (~2500 tokens). "
                f"Please truncate your input or split it into multiple messages."
            )
            logger.warning(f"Input too long: {len(prompt)} characters")
            raise ValueError(error_msg)

        # Use config defaults if not provided
        max_tokens = max_tokens or Config.MAX_TOKENS
        temperature = temperature if temperature is not None else Config.TEMPERATURE

        # Validate parameter ranges
        if not isinstance(max_tokens, int) or max_tokens <= 0:
            raise ValueError(f"max_tokens must be positive integer, got {max_tokens}")

        if not isinstance(temperature, (int, float)) or temperature < 0.0 or temperature > 2.0:
            raise ValueError(f"temperature must be between 0.0 and 2.0, got {temperature}")

        if not isinstance(top_p, (int, float)) or top_p <= 0.0 or top_p > 1.0:
            raise ValueError(f"top_p must be between 0.0 and 1.0, got {top_p}")

        # Handle edge case: tokenization and token count validation
        logger.debug(f"Validating input prompt ({len(prompt)} characters)")

        try:
            # Tokenize prompt to check actual token length
            prompt_tokens = self.tokenizer.encode(prompt)
            prompt_length = len(prompt_tokens) if isinstance(prompt_tokens, list) else 1

            # Define a reasonable maximum for prompt tokens
            # Most models have context windows of 2048-4096 tokens
            # Reserve space for generation: context_window - max_tokens
            # This is a conservative check to avoid context overflow
            MAX_PROMPT_TOKENS = 3000  # Conservative limit

            if prompt_length > MAX_PROMPT_TOKENS:
                error_msg = (
                    f"Input prompt is too long ({prompt_length} tokens). "
                    f"Maximum supported prompt length is {MAX_PROMPT_TOKENS} tokens. "
                    f"Please provide a shorter prompt or split your input into multiple messages."
                )
                logger.warning(f"Prompt token count exceeds maximum: {prompt_length} > {MAX_PROMPT_TOKENS}")
                raise ValueError(error_msg)

            logger.debug(f"Prompt length: {prompt_length} tokens (within acceptable range)")

        except ValueError:
            # Re-raise ValueError from token count validation
            raise
        except Exception as e:
            # If tokenization fails, log warning and use character-based estimate
            logger.warning(f"Could not tokenize prompt for length check: {e}")
            # Estimate tokens from character count (rough approximation)
            estimated_tokens = len(prompt) // 4
            logger.debug(f"Using estimated token count: {estimated_tokens} tokens")
            prompt_length = 0

        # Check for MLX-LM availability
        logger.debug("Checking for mlx_lm availability...")
        try:
            from mlx_lm import generate
        except ImportError as e:
            error_msg = (
                f"MLX-LM is not installed or generate() not available. "
                f"Please install it with: pip install mlx-lm>=0.1.0\n"
                f"Original error: {e}"
            )
            logger.error(error_msg)
            raise RuntimeError(error_msg)

        # Perform text generation
        logger.info(f"Generating text with max_tokens={max_tokens}, temperature={temperature}")
        logger.debug(f"Input prompt length: {len(prompt)} characters")

        # Capture memory metrics
        memory_before = self._get_process_memory_mb()
        start_time = time.time()

        try:
            # Generate using MLX-LM
            # The generate function returns the generated text directly
            response = generate(
                model=self.model,
                tokenizer=self.tokenizer,
                prompt=prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
            )

            generation_time = time.time() - start_time

            # Capture memory metrics after generation
            memory_after = self._get_process_memory_mb()
            system_memory_after = self._get_system_memory_info()

            # Parse response and calculate metrics
            generated_text = response if isinstance(response, str) else str(response)

            # Count generated tokens (approximate from text length)
            try:
                response_tokens = self.tokenizer.encode(generated_text)
                if isinstance(response_tokens, list):
                    tokens_generated = len(response_tokens)
                else:
                    tokens_generated = len(generated_text.split())
            except Exception as e:
                # Fallback to word count if tokenization fails
                logger.debug(f"Could not tokenize response for metrics: {e}")
                tokens_generated = len(generated_text.split())

            # Calculate tokens per second
            tokens_per_sec = tokens_generated / generation_time if generation_time > 0 else 0.0

            # Calculate memory metrics
            memory_used_mb = memory_after - memory_before
            memory_peak_mb = max(memory_after, memory_before)

            # Store metrics
            metrics = {
                'generation_time_sec': generation_time,
                'tokens_generated': tokens_generated,
                'tokens_per_sec': tokens_per_sec,
                'prompt_length': prompt_length,
                'memory_used_mb': memory_used_mb,
                'memory_peak_mb': memory_peak_mb,
                'memory_before_mb': memory_before,
                'memory_after_mb': memory_after,
                'system_memory_available_mb': system_memory_after['available_mb'],
                'system_memory_used_mb': system_memory_after['used_mb'],
                'system_memory_total_mb': system_memory_after['total_mb'],
            }

            self.last_metrics = metrics

            logger.info(
                f"Generation complete: {tokens_generated} tokens in {generation_time:.2f}s "
                f"({tokens_per_sec:.2f} tokens/sec, memory used: {memory_used_mb:.2f} MB)"
            )

            return {
                'text': generated_text,
                'metrics': metrics,
            }

        except Exception as e:
            error_type = type(e).__name__
            error_msg = str(e)

            # Provide helpful error messages for common issues
            if "out of memory" in error_msg.lower():
                detailed_msg = (
                    f"Out of memory during generation. "
                    f"Try reducing max_tokens ({max_tokens} -> try 128) "
                    f"or clear system memory."
                )
            elif "timeout" in error_msg.lower():
                detailed_msg = (
                    "Generation timed out. "
                    "Try reducing max_tokens or increasing timeout if available."
                )
            else:
                detailed_msg = error_msg

            error_full = (
                f"Text generation failed.\n"
                f"Error type: {error_type}\n"
                f"Error details: {detailed_msg}"
            )

            logger.error(error_full)
            raise RuntimeError(error_full)

    def get_last_metrics(self) -> Dict[str, Any]:
        """
        Get metrics from the last generation call.

        Returns the performance metrics (generation time, tokens/sec, memory usage) from the
        most recent call to generate(). Useful for monitoring and profiling.

        Returns:
            Dict[str, Any]: Dictionary containing generation metrics:
                - 'generation_time_sec' (float): Time spent generating
                - 'tokens_generated' (int): Number of tokens generated
                - 'tokens_per_sec' (float): Generation speed in tokens/second
                - 'prompt_length' (int): Input prompt length in tokens
                - 'memory_used_mb' (float): Memory used during generation in MB
                - 'memory_peak_mb' (float): Peak memory usage in MB
                - 'memory_before_mb' (float): Process memory before generation
                - 'memory_after_mb' (float): Process memory after generation
                - 'system_memory_available_mb' (float): System available memory in MB
                - 'system_memory_used_mb' (float): System used memory in MB
                - 'system_memory_total_mb' (float): System total memory in MB

        Example:
            >>> inference.generate("Hello")
            >>> metrics = inference.get_last_metrics()
            >>> print(f"Speed: {metrics['tokens_per_sec']:.2f} tokens/sec")
            >>> print(f"Memory used: {metrics['memory_used_mb']:.2f} MB")
        """
        return self.last_metrics.copy()

    def validate_parameters(
        self,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = 0.95,
    ) -> Optional[str]:
        """
        Validate generation parameters without performing generation.

        Use this method to check if parameters are valid before calling generate().

        Args:
            max_tokens (Optional[int]): Maximum tokens to generate
            temperature (Optional[float]): Temperature for sampling
            top_p (Optional[float]): Top-p sampling parameter

        Returns:
            Optional[str]: Error message if validation fails, None if valid

        Example:
            >>> error = inference.validate_parameters(max_tokens=-1, temperature=0.5)
            >>> if error:
            ...     print(f"Invalid parameters: {error}")
        """
        # Use config defaults if not provided
        max_tokens = max_tokens or Config.MAX_TOKENS
        temperature = temperature if temperature is not None else Config.TEMPERATURE

        # Validate max_tokens
        if not isinstance(max_tokens, int) or max_tokens <= 0:
            return f"max_tokens must be positive integer, got {max_tokens}"

        # Validate temperature
        if not isinstance(temperature, (int, float)) or temperature < 0.0 or temperature > 2.0:
            return f"temperature must be between 0.0 and 2.0, got {temperature}"

        # Validate top_p
        if not isinstance(top_p, (int, float)) or top_p <= 0.0 or top_p > 1.0:
            return f"top_p must be between 0.0 and 1.0, got {top_p}"

        return None
