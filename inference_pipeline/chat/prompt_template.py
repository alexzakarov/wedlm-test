"""
Prompt templating for WeDLM instruction model chat format.

This module provides functions to format conversations into properly
structured prompts for the WeDLM instruction-tuned model. It handles
multi-turn conversations and applies the model's chat template correctly.

The WeDLM-8B-Instruct model expects conversations formatted with proper
role markers and separators. This module abstracts away the formatting
details and provides a clean interface for chat prompt preparation.

Example:
    >>> from inference_pipeline.chat.prompt_template import format_prompt
    >>> # Format single message
    >>> prompt = format_prompt("What is AI?")
    >>> # Format conversation history
    >>> messages = [
    ...     {"role": "user", "content": "What is AI?"},
    ...     {"role": "assistant", "content": "AI is..."},
    ...     {"role": "user", "content": "Tell me more"}
    ... ]
    >>> prompt = format_prompt(messages, tokenizer=tokenizer)
"""

from typing import List, Dict, Union, Optional, Any
from inference_pipeline.utils.logging import get_logger

logger = get_logger(__name__)


def format_prompt(
    messages: Union[str, List[Dict[str, str]]],
    tokenizer: Optional[Any] = None,
    add_generation_prompt: bool = True,
) -> str:
    """
    Format messages into a properly structured prompt for the WeDLM model.

    This function handles formatting of both single-turn prompts and
    multi-turn conversations using the WeDLM chat template format.
    It applies the tokenizer's chat template to ensure proper formatting.

    Args:
        messages (Union[str, List[Dict[str, str]]]): Either a single string
            prompt or a list of message dictionaries with "role" and "content"
            keys. Roles should be "user", "assistant", or "system".
        tokenizer (Optional[Any]): The tokenizer instance with apply_chat_template()
            method. If None, basic formatting is applied without the full
            chat template. Defaults to None.
        add_generation_prompt (bool): Whether to add generation prompt tokens
            at the end (e.g., "Assistant:" prompt). This tells the model to
            generate a response. Defaults to True.

    Returns:
        str: Formatted prompt string ready for inference

    Raises:
        ValueError: If messages format is invalid
        TypeError: If required arguments are missing

    Example:
        >>> # Single message
        >>> prompt = format_prompt("What is Python?")
        >>> # Multi-turn conversation
        >>> messages = [
        ...     {"role": "user", "content": "What is Python?"},
        ...     {"role": "assistant", "content": "Python is a programming language..."},
        ...     {"role": "user", "content": "How do I learn it?"}
        ... ]
        >>> prompt = format_prompt(messages, tokenizer=tokenizer)
    """
    # Normalize input: convert string to message format
    if isinstance(messages, str):
        if not messages or not messages.strip():
            raise ValueError("Prompt cannot be empty")
        messages = [{"role": "user", "content": messages.strip()}]
        logger.debug("Converted single string prompt to message format")

    # Validate message format
    if not isinstance(messages, list):
        raise TypeError(
            f"messages must be a string or list of dicts, got {type(messages).__name__}"
        )

    if len(messages) == 0:
        raise ValueError("messages list cannot be empty")

    # Validate each message
    for i, msg in enumerate(messages):
        if not isinstance(msg, dict):
            raise ValueError(f"Message {i} must be a dictionary, got {type(msg).__name__}")

        if "role" not in msg or "content" not in msg:
            raise ValueError(
                f"Message {i} must have 'role' and 'content' keys, got keys: {list(msg.keys())}"
            )

        # Validate role
        role = msg.get("role", "").lower()
        if role not in ("user", "assistant", "system"):
            raise ValueError(
                f"Message {i} has invalid role '{role}'. "
                f"Must be 'user', 'assistant', or 'system'."
            )

        # Validate content is not empty
        content = msg.get("content", "")
        if not isinstance(content, str):
            raise TypeError(
                f"Message {i} content must be a string, got {type(content).__name__}"
            )
        if not content or not content.strip():
            raise ValueError(f"Message {i} content cannot be empty")

    logger.debug(f"Validated {len(messages)} messages for formatting")

    # Apply chat template using tokenizer if available
    if tokenizer is not None:
        try:
            logger.debug("Applying chat template with tokenizer")
            prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
            )
            logger.debug(f"Chat template applied successfully, prompt length: {len(prompt)}")
            return prompt

        except AttributeError as e:
            error_msg = (
                f"Tokenizer does not have apply_chat_template() method. "
                f"Original error: {e}"
            )
            logger.error(error_msg)
            raise RuntimeError(error_msg)

        except Exception as e:
            error_msg = (
                f"Error applying chat template: {type(e).__name__}: {e}. "
                f"Falling back to basic formatting."
            )
            logger.warning(error_msg)
            # Fall through to basic formatting
            pass

    # Basic formatting fallback (when no tokenizer or template application fails)
    logger.debug("Using basic prompt formatting (no tokenizer)")
    prompt = _basic_format_prompt(messages, add_generation_prompt)
    logger.debug(f"Basic formatting applied, prompt length: {len(prompt)}")

    return prompt


def _basic_format_prompt(
    messages: List[Dict[str, str]],
    add_generation_prompt: bool = True,
) -> str:
    """
    Apply basic formatting to messages without relying on tokenizer.

    This is a fallback function used when the tokenizer is not available
    or when apply_chat_template() fails. It provides basic formatting
    compatible with instruction-tuned models.

    The format follows a simple pattern:
    - System prompt (if present): "System: {content}"
    - Each user message: "User: {content}"
    - Each assistant message: "Assistant: {content}"
    - Generation prompt: "Assistant:" (if add_generation_prompt=True)

    Args:
        messages (List[Dict[str, str]]): List of message dictionaries
        add_generation_prompt (bool): Whether to add generation prompt

    Returns:
        str: Formatted prompt string
    """
    formatted_parts = []

    for msg in messages:
        role = msg.get("role", "").lower()
        content = msg.get("content", "").strip()

        if role == "system":
            formatted_parts.append(f"System: {content}")
        elif role == "user":
            formatted_parts.append(f"User: {content}")
        elif role == "assistant":
            formatted_parts.append(f"Assistant: {content}")

    # Join all parts with newlines
    prompt = "\n".join(formatted_parts)

    # Add generation prompt marker
    if add_generation_prompt:
        prompt += "\nAssistant:"

    logger.debug(f"Basic format result: {len(prompt)} characters, {len(prompt.split())} words")

    return prompt


def get_formatted_message_count(messages: Union[str, List[Dict[str, str]]]) -> int:
    """
    Get the number of messages after normalization.

    Utility function to determine how many message turns will be included
    in the formatted prompt.

    Args:
        messages (Union[str, List[Dict[str, str]]]): Messages in either format

    Returns:
        int: Number of message dictionaries

    Example:
        >>> count = get_formatted_message_count("Hello")
        >>> print(count)  # Output: 1
    """
    if isinstance(messages, str):
        return 1

    if isinstance(messages, list):
        return len(messages)

    return 0


def validate_messages(messages: Union[str, List[Dict[str, str]]]) -> Optional[str]:
    """
    Validate message format without raising exceptions.

    Use this to check if messages are valid before calling format_prompt().

    Args:
        messages (Union[str, List[Dict[str, str]]]): Messages to validate

    Returns:
        Optional[str]: Error message if invalid, None if valid

    Example:
        >>> error = validate_messages([{"role": "invalid", "content": "test"}])
        >>> if error:
        ...     print(f"Invalid: {error}")
    """
    try:
        # Normalize input
        if isinstance(messages, str):
            if not messages or not messages.strip():
                return "Prompt cannot be empty"
            return None

        # Check type
        if not isinstance(messages, list):
            return f"messages must be a string or list, got {type(messages).__name__}"

        if len(messages) == 0:
            return "messages list cannot be empty"

        # Validate each message
        for i, msg in enumerate(messages):
            if not isinstance(msg, dict):
                return f"Message {i} must be a dict, got {type(msg).__name__}"

            if "role" not in msg or "content" not in msg:
                return f"Message {i} missing 'role' or 'content' key"

            role = msg.get("role", "").lower()
            if role not in ("user", "assistant", "system"):
                return f"Message {i} has invalid role '{role}'"

            content = msg.get("content", "")
            if not isinstance(content, str):
                return f"Message {i} content must be string, got {type(content).__name__}"

            if not content or not content.strip():
                return f"Message {i} content cannot be empty"

        return None

    except Exception as e:
        return f"Validation error: {e}"
