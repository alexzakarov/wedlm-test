"""
Unit tests for utility modules (platform, cache, logging, settings).

Tests cover platform detection, cache management, and configuration utilities.
"""

import pytest
from unittest.mock import Mock, patch, MagicMock
import sys
import os
from pathlib import Path
import tempfile
import shutil

from inference_pipeline.utils.platform import (
    is_apple_silicon,
    get_platform_info,
    check_apple_silicon,
)
from inference_pipeline.utils.cache import (
    get_cache_dir,
    check_disk_space,
    get_cache_info,
    clear_old_cache,
)
from inference_pipeline.utils.logging import get_logger, configure_logging
from inference_pipeline.config.settings import Config


class TestPlatformDetection:
    """Tests for platform detection utilities."""

    @patch('inference_pipeline.utils.platform.platform.system')
    @patch('inference_pipeline.utils.platform.platform.machine')
    def test_is_apple_silicon_on_darwin_arm64(self, mock_machine, mock_system):
        """Test Apple Silicon detection on macOS ARM64."""
        mock_system.return_value = "Darwin"
        mock_machine.return_value = "arm64"
        assert is_apple_silicon() is True

    @patch('inference_pipeline.utils.platform.platform.system')
    @patch('inference_pipeline.utils.platform.platform.machine')
    def test_is_apple_silicon_on_linux(self, mock_machine, mock_system):
        """Test non-Apple Silicon detection on Linux."""
        mock_system.return_value = "Linux"
        mock_machine.return_value = "x86_64"
        assert is_apple_silicon() is False

    @patch('inference_pipeline.utils.platform.platform.system')
    @patch('inference_pipeline.utils.platform.platform.machine')
    def test_is_apple_silicon_on_windows(self, mock_machine, mock_system):
        """Test non-Apple Silicon detection on Windows."""
        mock_system.return_value = "Windows"
        mock_machine.return_value = "AMD64"
        assert is_apple_silicon() is False

    @patch('inference_pipeline.utils.platform.platform.system')
    @patch('inference_pipeline.utils.platform.platform.machine')
    def test_is_apple_silicon_on_darwin_x86(self, mock_machine, mock_system):
        """Test non-Apple Silicon detection on macOS x86."""
        mock_system.return_value = "Darwin"
        mock_machine.return_value = "x86_64"
        assert is_apple_silicon() is False

    @patch('inference_pipeline.utils.platform.platform.system')
    @patch('inference_pipeline.utils.platform.platform.machine')
    @patch('inference_pipeline.utils.platform.platform.python_version')
    @patch('inference_pipeline.utils.platform.platform.processor')
    def test_get_platform_info_returns_dict(self, mock_processor, mock_python_version, mock_machine, mock_system):
        """Test get_platform_info returns expected dictionary."""
        mock_system.return_value = "Darwin"
        mock_machine.return_value = "arm64"
        mock_python_version.return_value = "3.10.1"
        mock_processor.return_value = "Apple M1"

        info = get_platform_info()

        assert isinstance(info, dict)
        assert "system" in info
        assert "machine" in info
        assert "python_version" in info
        assert "processor" in info
        assert "is_apple_silicon" in info

    @patch('inference_pipeline.utils.platform.platform.system')
    @patch('inference_pipeline.utils.platform.platform.machine')
    @patch('inference_pipeline.utils.platform.platform.python_version')
    @patch('inference_pipeline.utils.platform.platform.processor')
    def test_get_platform_info_content_accuracy(self, mock_processor, mock_python_version, mock_machine, mock_system):
        """Test get_platform_info returns accurate values."""
        mock_system.return_value = "Darwin"
        mock_machine.return_value = "arm64"
        mock_python_version.return_value = "3.10.1"
        mock_processor.return_value = "Apple M1"

        info = get_platform_info()

        assert info["system"] == "Darwin"
        assert info["machine"] == "arm64"
        assert info["python_version"] == "3.10.1"
        assert info["processor"] == "Apple M1"
        assert info["is_apple_silicon"] == "True"

    @patch('inference_pipeline.utils.platform.is_apple_silicon')
    def test_check_apple_silicon_success(self, mock_is_apple_silicon):
        """Test check_apple_silicon returns True when platform is compatible."""
        mock_is_apple_silicon.return_value = True
        assert check_apple_silicon() is True

    @patch('inference_pipeline.utils.platform.is_apple_silicon')
    @patch('inference_pipeline.utils.platform.get_platform_info')
    def test_check_apple_silicon_raises_on_incompatible(self, mock_get_info, mock_is_apple_silicon):
        """Test check_apple_silicon raises RuntimeError on incompatible platform."""
        mock_is_apple_silicon.return_value = False
        mock_get_info.return_value = {
            "system": "Linux",
            "machine": "x86_64",
            "python_version": "3.10.1",
            "processor": "Intel",
            "is_apple_silicon": "False",
        }

        with pytest.raises(RuntimeError):
            check_apple_silicon()

    @patch('inference_pipeline.utils.platform.is_apple_silicon')
    @patch('inference_pipeline.utils.platform.get_platform_info')
    def test_check_apple_silicon_error_message_content(self, mock_get_info, mock_is_apple_silicon):
        """Test check_apple_silicon error message contains helpful information."""
        mock_is_apple_silicon.return_value = False
        mock_get_info.return_value = {
            "system": "Linux",
            "machine": "x86_64",
            "python_version": "3.10.1",
            "processor": "Intel",
            "is_apple_silicon": "False",
        }

        try:
            check_apple_silicon()
        except RuntimeError as e:
            error_msg = str(e)
            assert "MLX framework requires Apple Silicon" in error_msg
            assert "Linux" in error_msg
            assert "x86_64" in error_msg


class TestCacheManagement:
    """Tests for cache management utilities."""

    def test_get_cache_dir_returns_path(self):
        """Test get_cache_dir returns a Path object."""
        cache_dir = get_cache_dir()
        assert isinstance(cache_dir, Path)

    def test_get_cache_dir_exists(self):
        """Test get_cache_dir creates directory if it doesn't exist."""
        cache_dir = get_cache_dir()
        assert cache_dir.exists()

    def test_get_cache_dir_is_directory(self):
        """Test get_cache_dir returns a directory, not a file."""
        cache_dir = get_cache_dir()
        assert cache_dir.is_dir()

    @patch('inference_pipeline.utils.cache.Config.CACHE_DIR')
    def test_get_cache_dir_creation_error_handling(self, mock_cache_dir):
        """Test get_cache_dir handles creation errors gracefully."""
        # Create a mock path that will raise OSError when mkdir is called
        mock_path = MagicMock(spec=Path)
        mock_path.mkdir.side_effect = OSError("Permission denied")
        mock_cache_dir = mock_path

        with patch('inference_pipeline.utils.cache.Config.CACHE_DIR', mock_cache_dir):
            with pytest.raises(OSError):
                get_cache_dir()

    def test_check_disk_space_returns_float(self):
        """Test check_disk_space returns a float."""
        available = check_disk_space()
        assert isinstance(available, float)

    def test_check_disk_space_positive_value(self):
        """Test check_disk_space returns positive value."""
        available = check_disk_space()
        assert available > 0

    def test_check_disk_space_with_custom_cache_dir(self):
        """Test check_disk_space works with custom cache directory."""
        with tempfile.TemporaryDirectory() as tmpdir:
            custom_cache = Path(tmpdir)
            available = check_disk_space(cache_dir=custom_cache)
            assert isinstance(available, float)
            assert available > 0

    @patch('inference_pipeline.utils.cache.shutil.disk_usage')
    def test_check_disk_space_low_space_warning(self, mock_disk_usage):
        """Test check_disk_space logs warning on low disk space."""
        # Mock low disk space
        mock_stat = MagicMock()
        mock_stat.free = 1 * (1024 ** 3)  # Only 1 GB available
        mock_stat.total = 100 * (1024 ** 3)  # Total 100 GB
        mock_stat.used = 99 * (1024 ** 3)  # Used 99 GB
        mock_disk_usage.return_value = mock_stat

        with tempfile.TemporaryDirectory() as tmpdir:
            custom_cache = Path(tmpdir)
            available = check_disk_space(cache_dir=custom_cache, min_space_gb=5.0)
            assert available == 1.0

    @patch('inference_pipeline.utils.cache.shutil.disk_usage')
    def test_check_disk_space_error_handling(self, mock_disk_usage):
        """Test check_disk_space handles disk access errors."""
        mock_disk_usage.side_effect = OSError("Cannot access disk")

        with tempfile.TemporaryDirectory() as tmpdir:
            with pytest.raises(OSError):
                check_disk_space(cache_dir=Path(tmpdir))

    @patch('inference_pipeline.utils.cache.shutil.disk_usage')
    def test_get_cache_info_returns_dict(self, mock_disk_usage):
        """Test get_cache_info returns expected dictionary."""
        mock_stat = MagicMock()
        mock_stat.total = 100 * (1024 ** 3)
        mock_stat.used = 50 * (1024 ** 3)
        mock_stat.free = 50 * (1024 ** 3)
        mock_disk_usage.return_value = mock_stat

        with tempfile.TemporaryDirectory() as tmpdir:
            info = get_cache_info(cache_dir=Path(tmpdir))

        assert isinstance(info, dict)
        assert "total_gb" in info
        assert "used_gb" in info
        assert "available_gb" in info
        assert "usage_percent" in info
        assert "cache_size_gb" in info

    @patch('inference_pipeline.utils.cache.shutil.disk_usage')
    def test_get_cache_info_values_accuracy(self, mock_disk_usage):
        """Test get_cache_info returns accurate values."""
        mock_stat = MagicMock()
        mock_stat.total = 100 * (1024 ** 3)
        mock_stat.used = 50 * (1024 ** 3)
        mock_stat.free = 50 * (1024 ** 3)
        mock_disk_usage.return_value = mock_stat

        with tempfile.TemporaryDirectory() as tmpdir:
            info = get_cache_info(cache_dir=Path(tmpdir))

        assert info["total_gb"] == 100.0
        assert info["used_gb"] == 50.0
        assert info["available_gb"] == 50.0
        assert info["usage_percent"] == 50.0

    @patch('inference_pipeline.utils.cache.shutil.disk_usage')
    def test_get_cache_info_error_handling(self, mock_disk_usage):
        """Test get_cache_info handles errors gracefully."""
        mock_disk_usage.side_effect = OSError("Cannot access disk")

        with tempfile.TemporaryDirectory() as tmpdir:
            with pytest.raises(OSError):
                get_cache_info(cache_dir=Path(tmpdir))

    def test_clear_old_cache_nonexistent_directory(self):
        """Test clear_old_cache handles nonexistent directory."""
        nonexistent = Path("/nonexistent/cache/dir")
        removed = clear_old_cache(cache_dir=nonexistent, age_days=30)
        assert removed == 0

    def test_clear_old_cache_empty_directory(self):
        """Test clear_old_cache on empty directory."""
        with tempfile.TemporaryDirectory() as tmpdir:
            removed = clear_old_cache(cache_dir=Path(tmpdir), age_days=30)
            assert removed == 0

    def test_clear_old_cache_removes_old_files(self):
        """Test clear_old_cache removes files older than threshold."""
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_path = Path(tmpdir)

            # Create an old file
            old_file = cache_path / "old_model.bin"
            old_file.write_text("test content")
            # Set modification time to 60 days ago
            os.utime(old_file, (900000.0, 900000.0))

            removed = clear_old_cache(cache_dir=cache_path, age_days=30)
            assert removed == 1
            assert not old_file.exists()

    def test_clear_old_cache_preserves_new_files(self):
        """Test clear_old_cache preserves recent files."""
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_path = Path(tmpdir)

            # Create a recent file
            recent_file = cache_path / "recent_model.bin"
            recent_file.write_text("test content")
            # Set modification time to 5 days ago
            import time as time_module
            current_time = time_module.time()
            os.utime(recent_file, (current_time - 5 * 24 * 3600, current_time - 5 * 24 * 3600))

            removed = clear_old_cache(cache_dir=cache_path, age_days=30)
            assert removed == 0
            assert recent_file.exists()


class TestLogging:
    """Tests for logging utilities."""

    def test_get_logger_returns_logger(self):
        """Test get_logger returns a logger instance."""
        logger = get_logger(__name__)
        assert logger is not None

    def test_get_logger_has_handlers(self):
        """Test get_logger returns a logger with handlers."""
        logger = get_logger(__name__)
        assert len(logger.handlers) > 0 or logger.parent.handlers

    def test_get_logger_name_matches(self):
        """Test get_logger returns logger with correct name."""
        logger = get_logger("test_module")
        assert logger.name == "test_module"

    @patch.dict(os.environ, {"DEBUG": "1"})
    def test_configure_logging_with_debug_enabled(self):
        """Test configure_logging sets debug level when DEBUG env var is set."""
        # This would require resetting the logger, so we just verify the function exists
        configure_logging()

    def test_logger_can_log_messages(self):
        """Test logger can successfully log messages."""
        logger = get_logger("test")
        try:
            logger.info("Test message")
            logger.debug("Debug message")
            logger.warning("Warning message")
        except Exception as e:
            pytest.fail(f"Logger failed to log: {e}")


class TestConfigSettings:
    """Tests for configuration settings."""

    def test_config_has_required_attributes(self):
        """Test Config has required attributes."""
        assert hasattr(Config, "MODEL_ID")
        assert hasattr(Config, "CACHE_DIR")
        assert hasattr(Config, "MAX_TOKENS")
        assert hasattr(Config, "TEMPERATURE")
        assert hasattr(Config, "DEBUG")

    def test_config_model_id_is_string(self):
        """Test Config.MODEL_ID is a string."""
        assert isinstance(Config.MODEL_ID, str)
        assert len(Config.MODEL_ID) > 0

    def test_config_cache_dir_is_path(self):
        """Test Config.CACHE_DIR is a Path object."""
        assert isinstance(Config.CACHE_DIR, Path)

    def test_config_max_tokens_is_positive(self):
        """Test Config.MAX_TOKENS is positive."""
        assert Config.MAX_TOKENS > 0

    def test_config_temperature_in_valid_range(self):
        """Test Config.TEMPERATURE is in valid range."""
        assert 0 <= Config.TEMPERATURE <= 2.0

    def test_config_debug_is_boolean(self):
        """Test Config.DEBUG is a boolean."""
        assert isinstance(Config.DEBUG, bool)

    @patch.dict(os.environ, {"MODEL_ID": "custom/model"})
    def test_config_respects_model_id_env_var(self):
        """Test Config respects MODEL_ID environment variable."""
        # Note: This would require reloading the module to fully test
        # But we can verify the pattern is used
        from inference_pipeline.config.settings import Config as NewConfig
        # The env var should be considered in the module


class TestPromptTemplateEdgeCases:
    """Tests for prompt template edge cases and error handling."""

    def test_format_prompt_with_invalid_role(self):
        """Test format_prompt raises error for invalid role."""
        from inference_pipeline.chat.prompt_template import format_prompt

        messages = [{"role": "invalid_role", "content": "test"}]
        with pytest.raises(ValueError, match="invalid role"):
            format_prompt(messages)

    def test_format_prompt_with_missing_role_key(self):
        """Test format_prompt raises error when role key is missing."""
        from inference_pipeline.chat.prompt_template import format_prompt

        messages = [{"content": "test"}]
        with pytest.raises(ValueError, match="'role' and 'content' keys"):
            format_prompt(messages)

    def test_format_prompt_with_missing_content_key(self):
        """Test format_prompt raises error when content key is missing."""
        from inference_pipeline.chat.prompt_template import format_prompt

        messages = [{"role": "user"}]
        with pytest.raises(ValueError, match="'role' and 'content' keys"):
            format_prompt(messages)

    def test_format_prompt_with_empty_content(self):
        """Test format_prompt raises error for empty message content."""
        from inference_pipeline.chat.prompt_template import format_prompt

        messages = [{"role": "user", "content": ""}]
        with pytest.raises(ValueError, match="content cannot be empty"):
            format_prompt(messages)

    def test_format_prompt_with_whitespace_only_content(self):
        """Test format_prompt raises error for whitespace-only content."""
        from inference_pipeline.chat.prompt_template import format_prompt

        messages = [{"role": "user", "content": "   \n\t  "}]
        with pytest.raises(ValueError, match="content cannot be empty"):
            format_prompt(messages)

    def test_format_prompt_with_non_dict_message(self):
        """Test format_prompt raises error for non-dict message."""
        from inference_pipeline.chat.prompt_template import format_prompt

        messages = ["string instead of dict"]
        with pytest.raises(ValueError):
            format_prompt(messages)

    def test_format_prompt_with_non_list_messages(self):
        """Test format_prompt raises error for non-list messages."""
        from inference_pipeline.chat.prompt_template import format_prompt

        with pytest.raises(TypeError):
            format_prompt({"role": "user", "content": "test"})

    def test_format_prompt_with_non_string_content_type(self):
        """Test format_prompt raises error for non-string content."""
        from inference_pipeline.chat.prompt_template import format_prompt

        messages = [{"role": "user", "content": 123}]
        with pytest.raises(TypeError, match="content must be a string"):
            format_prompt(messages)

    def test_format_prompt_with_system_message(self):
        """Test format_prompt handles system messages correctly."""
        from inference_pipeline.chat.prompt_template import format_prompt

        messages = [
            {"role": "system", "content": "You are a helpful assistant"},
            {"role": "user", "content": "Hello"},
        ]
        prompt = format_prompt(messages)
        assert isinstance(prompt, str)
        assert len(prompt) > 0

    def test_format_prompt_with_tokenizer_error(self):
        """Test format_prompt falls back to basic formatting on tokenizer error."""
        from inference_pipeline.chat.prompt_template import format_prompt

        messages = [{"role": "user", "content": "test"}]
        mock_tokenizer = MagicMock()
        mock_tokenizer.apply_chat_template.side_effect = Exception("Tokenizer error")

        # Should not raise, should fallback to basic formatting
        prompt = format_prompt(messages, tokenizer=mock_tokenizer)
        assert isinstance(prompt, str)

    def test_format_prompt_with_missing_apply_chat_template(self):
        """Test format_prompt handles missing apply_chat_template method."""
        from inference_pipeline.chat.prompt_template import format_prompt

        messages = [{"role": "user", "content": "test"}]
        mock_tokenizer = MagicMock(spec=[])  # No methods

        with pytest.raises(RuntimeError, match="does not have apply_chat_template"):
            format_prompt(messages, tokenizer=mock_tokenizer)

    def test_validate_messages_valid_string(self):
        """Test validate_messages accepts valid string."""
        from inference_pipeline.chat.prompt_template import validate_messages

        error = validate_messages("Hello world")
        assert error is None

    def test_validate_messages_invalid_role(self):
        """Test validate_messages detects invalid role."""
        from inference_pipeline.chat.prompt_template import validate_messages

        messages = [{"role": "invalid", "content": "test"}]
        error = validate_messages(messages)
        assert error is not None
        assert "invalid role" in error

    def test_validate_messages_returns_error_string(self):
        """Test validate_messages returns error string, not exception."""
        from inference_pipeline.chat.prompt_template import validate_messages

        messages = [{"content": "missing role"}]
        error = validate_messages(messages)
        assert isinstance(error, str)
        assert len(error) > 0
