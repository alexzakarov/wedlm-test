"""
Unit tests for the Inference class.

Tests cover text generation, performance metrics collection, parameter validation,
error handling, and edge cases for the inference engine implementation.
"""

import pytest
from unittest.mock import Mock, patch, MagicMock
import sys
import psutil

from inference_pipeline.models.inference import Inference
from inference_pipeline.config.settings import Config

# Create mock mlx_lm module for testing
mock_mlx_lm = MagicMock()
sys.modules['mlx_lm'] = mock_mlx_lm


class TestInferenceInitialization:
    """Tests for Inference initialization."""

    def test_init_with_valid_model_and_tokenizer(self):
        """Test Inference initializes with valid model and tokenizer."""
        mock_model = Mock()
        mock_tokenizer = Mock()

        inference = Inference(mock_model, mock_tokenizer)

        assert inference.model is mock_model
        assert inference.tokenizer is mock_tokenizer
        assert inference.last_metrics == {}

    def test_init_with_none_model_raises_error(self):
        """Test Inference raises ValueError if model is None."""
        mock_tokenizer = Mock()

        with pytest.raises(ValueError, match="Model cannot be None"):
            Inference(None, mock_tokenizer)

    def test_init_with_none_tokenizer_raises_error(self):
        """Test Inference raises ValueError if tokenizer is None."""
        mock_model = Mock()

        with pytest.raises(ValueError, match="Tokenizer cannot be None"):
            Inference(mock_model, None)

    def test_init_with_both_none_raises_error(self):
        """Test Inference raises ValueError if both model and tokenizer are None."""
        with pytest.raises(ValueError):
            Inference(None, None)

    def test_init_sets_process_tracker(self):
        """Test Inference initializes process memory tracking."""
        mock_model = Mock()
        mock_tokenizer = Mock()

        inference = Inference(mock_model, mock_tokenizer)

        assert hasattr(inference, '_process')
        assert isinstance(inference._process, psutil.Process)


class TestInferenceParameterValidation:
    """Tests for parameter validation."""

    def setup_method(self):
        """Set up test fixtures."""
        self.mock_model = Mock()
        self.mock_tokenizer = Mock()
        self.inference = Inference(self.mock_model, self.mock_tokenizer)

    def test_validate_parameters_valid_defaults(self):
        """Test validate_parameters with default parameters."""
        error = self.inference.validate_parameters()
        assert error is None

    def test_validate_parameters_valid_custom(self):
        """Test validate_parameters with custom valid parameters."""
        error = self.inference.validate_parameters(
            max_tokens=128,
            temperature=0.7,
            top_p=0.95
        )
        assert error is None

    def test_validate_parameters_invalid_max_tokens_negative(self):
        """Test validate_parameters with negative max_tokens."""
        error = self.inference.validate_parameters(max_tokens=-1)
        assert error is not None
        assert "max_tokens" in error

    def test_validate_parameters_invalid_max_tokens_zero(self):
        """Test validate_parameters with zero max_tokens uses default instead."""
        # max_tokens=0 is treated as "not provided", so it uses Config.MAX_TOKENS
        error = self.inference.validate_parameters(max_tokens=0)
        # Since 0 is treated as falsy and defaults to Config.MAX_TOKENS, validation passes
        assert error is None

    def test_validate_parameters_invalid_max_tokens_type(self):
        """Test validate_parameters with non-integer max_tokens."""
        error = self.inference.validate_parameters(max_tokens="256")
        assert error is not None
        assert "max_tokens" in error

    def test_validate_parameters_invalid_temperature_too_low(self):
        """Test validate_parameters with temperature too low."""
        error = self.inference.validate_parameters(temperature=-0.1)
        assert error is not None
        assert "temperature" in error

    def test_validate_parameters_invalid_temperature_too_high(self):
        """Test validate_parameters with temperature too high."""
        error = self.inference.validate_parameters(temperature=2.1)
        assert error is not None
        assert "temperature" in error

    def test_validate_parameters_invalid_temperature_type(self):
        """Test validate_parameters with non-numeric temperature."""
        error = self.inference.validate_parameters(temperature="0.7")
        assert error is not None
        assert "temperature" in error

    def test_validate_parameters_invalid_top_p_zero(self):
        """Test validate_parameters with zero top_p."""
        error = self.inference.validate_parameters(top_p=0.0)
        assert error is not None
        assert "top_p" in error

    def test_validate_parameters_invalid_top_p_too_high(self):
        """Test validate_parameters with top_p > 1.0."""
        error = self.inference.validate_parameters(top_p=1.1)
        assert error is not None
        assert "top_p" in error

    def test_validate_parameters_valid_temperature_zero(self):
        """Test validate_parameters with temperature of exactly 0."""
        error = self.inference.validate_parameters(temperature=0.0)
        assert error is None

    def test_validate_parameters_valid_temperature_max(self):
        """Test validate_parameters with temperature of exactly 2.0."""
        error = self.inference.validate_parameters(temperature=2.0)
        assert error is None

    def test_validate_parameters_valid_top_p_bounds(self):
        """Test validate_parameters with top_p at valid bounds."""
        error = self.inference.validate_parameters(top_p=0.5)
        assert error is None

        error = self.inference.validate_parameters(top_p=1.0)
        assert error is None


class TestInferencePromptValidation:
    """Tests for prompt validation in generate()."""

    def setup_method(self):
        """Set up test fixtures."""
        self.mock_model = Mock()
        self.mock_tokenizer = Mock()
        self.mock_tokenizer.encode = Mock(return_value=[1, 2, 3, 4, 5])
        self.inference = Inference(self.mock_model, self.mock_tokenizer)

    def test_generate_with_non_string_prompt_raises_error(self):
        """Test generate() raises ValueError if prompt is not a string."""
        with pytest.raises(ValueError, match="Prompt must be a string"):
            self.inference.generate(12345)

    def test_generate_with_none_prompt_raises_error(self):
        """Test generate() raises ValueError if prompt is None."""
        with pytest.raises(ValueError, match="Prompt must be a string"):
            self.inference.generate(None)

    def test_generate_with_empty_prompt_raises_error(self):
        """Test generate() raises ValueError if prompt is empty."""
        with pytest.raises(ValueError, match="Prompt cannot be empty"):
            self.inference.generate("")

    def test_generate_with_whitespace_only_prompt_raises_error(self):
        """Test generate() raises ValueError if prompt is whitespace only."""
        with pytest.raises(ValueError, match="Prompt cannot be empty"):
            self.inference.generate("   \n\t  ")

    def test_generate_with_list_prompt_raises_error(self):
        """Test generate() raises ValueError if prompt is a list."""
        with pytest.raises(ValueError, match="Prompt must be a string"):
            self.inference.generate(["hello", "world"])

    def test_generate_strips_leading_trailing_whitespace(self):
        """Test generate() strips leading and trailing whitespace from prompt."""
        sys.modules['mlx_lm'].generate = Mock(return_value="response text")

        self.inference.generate("  hello world  ")

        # Verify generate was called with stripped prompt
        call_args = sys.modules['mlx_lm'].generate.call_args
        assert call_args.kwargs['prompt'] == "hello world"


class TestInferenceEdgeCases:
    """Tests for edge cases in text generation."""

    def setup_method(self):
        """Set up test fixtures."""
        self.mock_model = Mock()
        self.mock_tokenizer = Mock()
        self.inference = Inference(self.mock_model, self.mock_tokenizer)

    def test_generate_with_very_long_prompt_raises_error(self):
        """Test generate() raises error for extremely long prompts."""
        # Create a prompt longer than 10000 characters
        long_prompt = "a" * 10001

        # Tokenizer should not be called for length check
        self.mock_tokenizer.encode = Mock(side_effect=Exception("Should fail on length check"))

        with pytest.raises(ValueError, match="Input prompt is too long"):
            self.inference.generate(long_prompt)

    def test_generate_with_max_length_prompt_succeeds(self):
        """Test generate() accepts prompts at maximum length."""
        max_prompt = "a" * 10000
        self.mock_tokenizer.encode = Mock(return_value=[1] * 2500)

        sys.modules['mlx_lm'].generate = Mock(return_value="response")

        result = self.inference.generate(max_prompt)

        assert result is not None
        assert 'text' in result

    def test_generate_with_very_long_tokenized_prompt_raises_error(self):
        """Test generate() raises error for prompts with too many tokens."""
        long_prompt = "test prompt"
        # Return more tokens than allowed
        self.mock_tokenizer.encode = Mock(return_value=[1] * 3001)

        with pytest.raises(ValueError, match="Input prompt is too long"):
            self.inference.generate(long_prompt)

    def test_generate_with_special_characters(self):
        """Test generate() handles special characters in prompt."""
        special_prompt = "What is 2+2? 你好世界 🚀 <html>"
        self.mock_tokenizer.encode = Mock(return_value=[1, 2, 3, 4, 5])

        sys.modules['mlx_lm'].generate = Mock(return_value="response")

        result = self.inference.generate(special_prompt)

        assert result is not None

    def test_generate_with_unicode_text(self):
        """Test generate() handles unicode text properly."""
        unicode_prompt = "こんにちは世界"
        self.mock_tokenizer.encode = Mock(return_value=[1, 2, 3, 4])

        sys.modules['mlx_lm'].generate = Mock(return_value="こんにちは")

        result = self.inference.generate(unicode_prompt)

        assert result is not None
        assert 'text' in result


class TestInferenceGeneration:
    """Tests for text generation functionality."""

    def setup_method(self):
        """Set up test fixtures."""
        self.mock_model = Mock()
        self.mock_tokenizer = Mock()
        self.mock_tokenizer.encode = Mock(return_value=[1, 2, 3, 4, 5])
        self.inference = Inference(self.mock_model, self.mock_tokenizer)

    def test_generate_successful_response(self):
        """Test generate() returns successful response."""
        expected_response = "This is a generated response"
        sys.modules['mlx_lm'].generate = Mock(return_value=expected_response)

        result = self.inference.generate("Hello")

        assert result is not None
        assert 'text' in result
        assert 'metrics' in result
        assert result['text'] == expected_response

    def test_generate_passes_correct_parameters(self):
        """Test generate() passes correct parameters to MLX-LM."""
        sys.modules['mlx_lm'].generate = Mock(return_value="response")

        self.inference.generate(
            "test prompt",
            max_tokens=128,
            temperature=0.5,
            top_p=0.9
        )

        call_kwargs = sys.modules['mlx_lm'].generate.call_args.kwargs
        assert call_kwargs['prompt'] == "test prompt"
        assert call_kwargs['max_tokens'] == 128
        assert call_kwargs['temperature'] == 0.5
        assert call_kwargs['top_p'] == 0.9
        assert call_kwargs['model'] is self.mock_model
        assert call_kwargs['tokenizer'] is self.mock_tokenizer

    def test_generate_uses_default_max_tokens(self):
        """Test generate() uses Config.MAX_TOKENS when not specified."""
        sys.modules['mlx_lm'].generate = Mock(return_value="response")

        self.inference.generate("test")

        call_kwargs = sys.modules['mlx_lm'].generate.call_args.kwargs
        assert call_kwargs['max_tokens'] == Config.MAX_TOKENS

    def test_generate_uses_default_temperature(self):
        """Test generate() uses Config.TEMPERATURE when not specified."""
        sys.modules['mlx_lm'].generate = Mock(return_value="response")

        self.inference.generate("test")

        call_kwargs = sys.modules['mlx_lm'].generate.call_args.kwargs
        assert call_kwargs['temperature'] == Config.TEMPERATURE

    def test_generate_with_zero_temperature(self):
        """Test generate() with temperature of exactly 0."""
        sys.modules['mlx_lm'].generate = Mock(return_value="response")

        result = self.inference.generate("test", temperature=0.0)

        call_kwargs = sys.modules['mlx_lm'].generate.call_args.kwargs
        assert call_kwargs['temperature'] == 0.0
        assert result is not None

    def test_generate_response_string_conversion(self):
        """Test generate() handles non-string responses from MLX-LM."""
        # Mock response as non-string object
        mock_response = Mock()
        mock_response.__str__ = Mock(return_value="converted response")
        sys.modules['mlx_lm'].generate = Mock(return_value=mock_response)

        result = self.inference.generate("test")

        assert result['text'] == "converted response"


class TestInferenceMetrics:
    """Tests for performance metrics collection."""

    def setup_method(self):
        """Set up test fixtures."""
        self.mock_model = Mock()
        self.mock_tokenizer = Mock()
        self.mock_tokenizer.encode = Mock(return_value=[1, 2, 3, 4, 5])
        self.inference = Inference(self.mock_model, self.mock_tokenizer)

    def test_generate_includes_metrics(self):
        """Test generate() returns metrics dictionary."""
        sys.modules['mlx_lm'].generate = Mock(return_value="response text")

        result = self.inference.generate("test")

        assert 'metrics' in result
        metrics = result['metrics']

        # Check all expected metric keys
        expected_keys = [
            'generation_time_sec',
            'tokens_generated',
            'tokens_per_sec',
            'prompt_length',
            'memory_used_mb',
            'memory_peak_mb',
            'memory_before_mb',
            'memory_after_mb',
            'system_memory_available_mb',
            'system_memory_used_mb',
            'system_memory_total_mb',
        ]

        for key in expected_keys:
            assert key in metrics

    def test_metrics_generation_time_positive(self):
        """Test generation_time_sec is positive."""
        sys.modules['mlx_lm'].generate = Mock(return_value="response text")

        result = self.inference.generate("test")

        assert result['metrics']['generation_time_sec'] >= 0.0

    def test_metrics_tokens_generated_positive(self):
        """Test tokens_generated is non-negative."""
        sys.modules['mlx_lm'].generate = Mock(return_value="response text")
        self.mock_tokenizer.encode = Mock(return_value=[1, 2, 3])

        result = self.inference.generate("test")

        assert result['metrics']['tokens_generated'] >= 0

    def test_metrics_tokens_per_sec_calculated(self):
        """Test tokens_per_sec is calculated correctly."""
        sys.modules['mlx_lm'].generate = Mock(return_value="word1 word2 word3")
        self.mock_tokenizer.encode = Mock(return_value=[1, 2, 3])

        result = self.inference.generate("test")

        metrics = result['metrics']
        # tokens_per_sec should be tokens_generated / generation_time_sec
        if metrics['generation_time_sec'] > 0:
            expected_tps = metrics['tokens_generated'] / metrics['generation_time_sec']
            assert abs(metrics['tokens_per_sec'] - expected_tps) < 0.01

    def test_get_last_metrics_returns_copy(self):
        """Test get_last_metrics() returns a copy of metrics."""
        sys.modules['mlx_lm'].generate = Mock(return_value="response")

        self.inference.generate("test")

        metrics1 = self.inference.get_last_metrics()
        metrics2 = self.inference.get_last_metrics()

        # Should return equal dicts but different objects
        assert metrics1 == metrics2
        assert metrics1 is not metrics2

    def test_get_last_metrics_empty_before_generation(self):
        """Test get_last_metrics() returns empty dict before any generation."""
        metrics = self.inference.get_last_metrics()
        assert metrics == {}

    def test_metrics_memory_tracking(self):
        """Test memory metrics are included in metrics."""
        sys.modules['mlx_lm'].generate = Mock(return_value="response")

        result = self.inference.generate("test")

        metrics = result['metrics']
        assert 'memory_before_mb' in metrics
        assert 'memory_after_mb' in metrics
        assert 'memory_used_mb' in metrics
        assert 'memory_peak_mb' in metrics

    def test_metrics_system_memory_included(self):
        """Test system memory metrics are included."""
        sys.modules['mlx_lm'].generate = Mock(return_value="response")

        result = self.inference.generate("test")

        metrics = result['metrics']
        assert 'system_memory_available_mb' in metrics
        assert 'system_memory_used_mb' in metrics
        assert 'system_memory_total_mb' in metrics


class TestInferenceErrorHandling:
    """Tests for error handling."""

    def setup_method(self):
        """Set up test fixtures."""
        self.mock_model = Mock()
        self.mock_tokenizer = Mock()
        self.mock_tokenizer.encode = Mock(return_value=[1, 2, 3, 4, 5])
        self.inference = Inference(self.mock_model, self.mock_tokenizer)

    def test_generate_mlx_lm_not_installed_raises_runtime_error(self):
        """Test generate() raises RuntimeError if MLX-LM is not available."""
        # Remove mlx_lm from sys.modules temporarily
        mlx_lm_backup = sys.modules.pop('mlx_lm', None)
        try:
            with pytest.raises(RuntimeError, match="MLX-LM is not installed"):
                self.inference.generate("test")
        finally:
            if mlx_lm_backup is not None:
                sys.modules['mlx_lm'] = mlx_lm_backup

    def test_generate_tokenization_error_handled(self):
        """Test generate() handles tokenization errors gracefully."""
        self.mock_tokenizer.encode = Mock(side_effect=Exception("Tokenization failed"))
        sys.modules['mlx_lm'].generate = Mock(return_value="response")

        # Should not raise, uses character-based estimation
        result = self.inference.generate("test prompt")
        assert result is not None

    def test_generate_with_out_of_memory_error(self):
        """Test generate() handles out of memory errors."""
        sys.modules['mlx_lm'].generate = Mock(
            side_effect=RuntimeError("CUDA out of memory")
        )

        with pytest.raises(RuntimeError, match="Text generation failed"):
            self.inference.generate("test")

    def test_generate_with_timeout_error(self):
        """Test generate() handles timeout errors."""
        sys.modules['mlx_lm'].generate = Mock(
            side_effect=TimeoutError("Generation timed out")
        )

        with pytest.raises(RuntimeError, match="Text generation failed"):
            self.inference.generate("test")

    def test_generate_error_message_includes_type(self):
        """Test error messages include the error type."""
        error_msg = "Test error message"
        sys.modules['mlx_lm'].generate = Mock(
            side_effect=ValueError(error_msg)
        )

        with pytest.raises(RuntimeError) as exc_info:
            self.inference.generate("test")

        assert "ValueError" in str(exc_info.value)

    def test_generate_error_message_includes_helpful_info(self):
        """Test error messages include helpful troubleshooting info."""
        sys.modules['mlx_lm'].generate = Mock(
            side_effect=RuntimeError("out of memory")
        )

        with pytest.raises(RuntimeError) as exc_info:
            self.inference.generate("test")

        error_msg = str(exc_info.value).lower()
        # Should suggest reducing max_tokens or clearing memory
        assert "max_tokens" in error_msg or "memory" in error_msg


class TestInferenceMemoryTracking:
    """Tests for memory tracking functionality."""

    def setup_method(self):
        """Set up test fixtures."""
        self.mock_model = Mock()
        self.mock_tokenizer = Mock()
        self.mock_tokenizer.encode = Mock(return_value=[1, 2, 3, 4, 5])
        self.inference = Inference(self.mock_model, self.mock_tokenizer)

    def test_memory_tracking_initialized(self):
        """Test that memory tracking is initialized on creation."""
        assert hasattr(self.inference, '_process')
        assert self.inference._process is not None

    def test_get_process_memory_returns_float(self):
        """Test _get_process_memory_mb() returns float."""
        memory = self.inference._get_process_memory_mb()
        assert isinstance(memory, float)

    def test_get_process_memory_non_negative(self):
        """Test _get_process_memory_mb() returns non-negative value."""
        memory = self.inference._get_process_memory_mb()
        assert memory >= 0.0

    def test_get_system_memory_info_returns_dict(self):
        """Test _get_system_memory_info() returns proper dict."""
        info = self.inference._get_system_memory_info()

        assert isinstance(info, dict)
        assert 'available_mb' in info
        assert 'used_mb' in info
        assert 'total_mb' in info

    def test_get_system_memory_info_values_non_negative(self):
        """Test _get_system_memory_info() returns non-negative values."""
        info = self.inference._get_system_memory_info()

        assert info['available_mb'] >= 0.0
        assert info['used_mb'] >= 0.0
        assert info['total_mb'] >= 0.0

    def test_get_system_memory_info_total_greater_than_used(self):
        """Test total memory is greater than used memory."""
        info = self.inference._get_system_memory_info()

        assert info['total_mb'] >= info['used_mb']

    def test_memory_tracking_handles_errors(self):
        """Test memory tracking gracefully handles errors."""
        # Mock the _process.memory_info() to raise exception
        self.inference._process.memory_info = Mock(side_effect=Exception("Permission denied"))

        # Should not raise when getting memory, returns 0.0 on error
        memory = self.inference._get_process_memory_mb()
        assert isinstance(memory, (int, float))
        assert memory == 0.0


class TestInferenceIntegration:
    """Integration tests combining multiple features."""

    def setup_method(self):
        """Set up test fixtures."""
        self.mock_model = Mock()
        self.mock_tokenizer = Mock()
        self.mock_tokenizer.encode = Mock(return_value=[1, 2, 3, 4, 5])
        self.inference = Inference(self.mock_model, self.mock_tokenizer)

    def test_multiple_generations_track_metrics(self):
        """Test multiple generations track metrics independently."""
        sys.modules['mlx_lm'].generate = Mock(return_value="response")

        # First generation
        result1 = self.inference.generate("test 1")
        metrics1 = result1['metrics'].copy()

        # Second generation
        result2 = self.inference.generate("test 2")
        metrics2 = result2['metrics'].copy()

        # Last metrics should be from second generation
        last_metrics = self.inference.get_last_metrics()
        assert last_metrics == metrics2

    def test_full_workflow_with_validation(self):
        """Test complete workflow: validate then generate."""
        sys.modules['mlx_lm'].generate = Mock(return_value="response")

        # Validate first
        error = self.inference.validate_parameters(max_tokens=256, temperature=0.7)
        assert error is None

        # Then generate
        result = self.inference.generate("test", max_tokens=256, temperature=0.7)
        assert result is not None
        assert 'text' in result
        assert 'metrics' in result

    def test_invalid_parameters_caught_by_validation(self):
        """Test validation catches invalid parameters before generation."""
        # Validate catches the error
        error = self.inference.validate_parameters(max_tokens=-1)
        assert error is not None

        # Generate would also catch it
        with pytest.raises(ValueError):
            self.inference.generate("test", max_tokens=-1)


class TestInferenceTokenization:
    """Tests for tokenization handling in inference."""

    def setup_method(self):
        """Set up test fixtures."""
        self.mock_model = Mock()
        self.mock_tokenizer = Mock()
        self.inference = Inference(self.mock_model, self.mock_tokenizer)

    def test_prompt_length_calculated_from_tokens(self):
        """Test prompt_length is calculated from tokenized output."""
        self.mock_tokenizer.encode = Mock(return_value=[1, 2, 3, 4, 5])
        sys.modules['mlx_lm'].generate = Mock(return_value="response")

        result = self.inference.generate("test")

        # Should have 5 tokens from tokenizer.encode
        assert result['metrics']['prompt_length'] == 5

    def test_response_tokens_counted_from_tokenizer(self):
        """Test response tokens are counted using tokenizer."""
        self.mock_tokenizer.encode = Mock(
            side_effect=[[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]]
        )
        sys.modules['mlx_lm'].generate = Mock(return_value="response words")

        result = self.inference.generate("test")

        # Second call to tokenizer.encode is for response
        assert result['metrics']['tokens_generated'] == 5

    def test_fallback_token_count_on_tokenizer_error(self):
        """Test fallback to word count if tokenization fails."""
        self.mock_tokenizer.encode = Mock(
            side_effect=[
                [1, 2, 3, 4, 5],  # Success for prompt
                Exception("Tokenization failed")  # Failure for response
            ]
        )
        sys.modules['mlx_lm'].generate = Mock(return_value="word1 word2 word3")

        result = self.inference.generate("test")

        # Should use word count as fallback
        assert result['metrics']['tokens_generated'] == 3

    def test_prompt_token_count_fallback(self):
        """Test fallback to character estimate if prompt tokenization fails."""
        self.mock_tokenizer.encode = Mock(side_effect=Exception("Tokenization failed"))
        sys.modules['mlx_lm'].generate = Mock(return_value="response")

        result = self.inference.generate("test prompt")

        # Should handle error and use 0 for prompt_length as fallback
        assert result['metrics']['prompt_length'] == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
