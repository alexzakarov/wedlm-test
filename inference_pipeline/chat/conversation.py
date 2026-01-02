"""
Conversation history management with context preservation.

This module provides the Conversation class for managing multi-turn conversations
with proper context preservation across turns. It maintains a history of all
messages (user and assistant) and provides utilities for working with conversation
state.

The Conversation class handles:
- Storing and retrieving conversation history
- Adding user and assistant messages in proper format
- Preserving context across multiple turns
- Conversation reset and management
- Context window awareness and truncation

Example:
    >>> from inference_pipeline.chat.conversation import Conversation
    >>> conversation = Conversation()
    >>> conversation.add_user_message("What is AI?")
    >>> conversation.add_assistant_message("AI is artificial intelligence...")
    >>> messages = conversation.get_messages()
    >>> conversation.clear()
"""

from typing import List, Dict, Optional, Any
from datetime import datetime
import json

from inference_pipeline.utils.logging import get_logger

logger = get_logger(__name__)


class Conversation:
    """
    Manages conversation history with context preservation across turns.

    This class maintains a multi-turn conversation with proper message tracking
    and context preservation. It stores all messages in a structured format and
    provides utilities for accessing and managing conversation state.

    The Conversation class tracks:
    - Full message history (user and assistant messages)
    - Message metadata (timestamps, role information)
    - Conversation statistics (turn count, message count)
    - Context window awareness for long conversations

    Attributes:
        messages (List[Dict[str, str]]): List of message dictionaries with
            "role" and "content" keys
        created_at (datetime): Timestamp when conversation was created
        last_updated (datetime): Timestamp of last message addition

    Example:
        >>> conv = Conversation()
        >>> conv.add_user_message("Hello")
        >>> conv.add_assistant_message("Hi there!")
        >>> len(conv.messages)
        2
        >>> conv.get_turn_count()
        1
    """

    def __init__(self, max_turns: Optional[int] = None):
        """
        Initialize a new Conversation instance.

        Creates an empty conversation with optional maximum turn limit.
        A "turn" is one complete exchange (one user message + one assistant response).

        Args:
            max_turns (Optional[int]): Maximum number of turns to keep in memory.
                If None, no limit is applied. When exceeded, oldest turns are
                removed to maintain context window. Defaults to None.

        Example:
            >>> conv = Conversation()
            >>> conv = Conversation(max_turns=10)  # Keep only last 10 turns
        """
        self.messages: List[Dict[str, str]] = []
        self.created_at: datetime = datetime.now()
        self.last_updated: datetime = self.created_at
        self.max_turns: Optional[int] = max_turns

        logger.debug(
            f"Conversation initialized (max_turns={max_turns})"
        )

    def add_user_message(self, content: str) -> None:
        """
        Add a user message to the conversation history.

        Adds a message from the user to the conversation with proper formatting.
        The message is stored with role="user" and current timestamp.

        Args:
            content (str): The user's message content

        Raises:
            ValueError: If content is empty or not a string
            TypeError: If content is not a string

        Example:
            >>> conv = Conversation()
            >>> conv.add_user_message("What is machine learning?")
            >>> conv.messages[0]['role']
            'user'
        """
        # Validate input
        if not isinstance(content, str):
            error_msg = f"Message content must be a string, got {type(content).__name__}"
            logger.error(error_msg)
            raise TypeError(error_msg)

        if not content or not content.strip():
            error_msg = "Message content cannot be empty"
            logger.error(error_msg)
            raise ValueError(error_msg)

        # Strip whitespace
        content = content.strip()

        # Create message dictionary
        message = {
            "role": "user",
            "content": content,
        }

        # Add to history
        self.messages.append(message)
        self.last_updated = datetime.now()

        logger.debug(
            f"Added user message ({len(content)} chars, turn {self.get_turn_count()})"
        )

        # Check if we need to trim conversation
        self._trim_to_max_turns()

    def add_assistant_message(self, content: str) -> None:
        """
        Add an assistant message to the conversation history.

        Adds a message from the assistant (model response) to the conversation
        with proper formatting. The message is stored with role="assistant"
        and current timestamp.

        Args:
            content (str): The assistant's message content (generated response)

        Raises:
            ValueError: If content is empty or not a string
            TypeError: If content is not a string

        Example:
            >>> conv = Conversation()
            >>> conv.add_user_message("Hello")
            >>> conv.add_assistant_message("Hi there! How can I help?")
            >>> conv.messages[1]['role']
            'assistant'
        """
        # Validate input
        if not isinstance(content, str):
            error_msg = f"Message content must be a string, got {type(content).__name__}"
            logger.error(error_msg)
            raise TypeError(error_msg)

        if not content or not content.strip():
            error_msg = "Message content cannot be empty"
            logger.error(error_msg)
            raise ValueError(error_msg)

        # Strip whitespace
        content = content.strip()

        # Create message dictionary
        message = {
            "role": "assistant",
            "content": content,
        }

        # Add to history
        self.messages.append(message)
        self.last_updated = datetime.now()

        logger.debug(
            f"Added assistant message ({len(content)} chars, turn {self.get_turn_count()})"
        )

        # Check if we need to trim conversation
        self._trim_to_max_turns()

    def get_messages(self) -> List[Dict[str, str]]:
        """
        Get all messages in the conversation.

        Returns a copy of the complete message history in the format expected
        by format_prompt() and the tokenizer's apply_chat_template() function.

        Returns:
            List[Dict[str, str]]: List of message dictionaries with "role"
                and "content" keys. Empty list if no messages yet.

        Example:
            >>> conv = Conversation()
            >>> conv.add_user_message("Hello")
            >>> messages = conv.get_messages()
            >>> len(messages)
            1
            >>> messages[0]['role']
            'user'
        """
        return self.messages.copy()

    def get_turn_count(self) -> int:
        """
        Get the number of conversation turns.

        A "turn" is one complete exchange (one user message + one assistant response).
        If the last message is from the user (incomplete turn), it's not counted.

        Returns:
            int: Number of complete turns. 0 if conversation is empty or has
                only user messages.

        Example:
            >>> conv = Conversation()
            >>> conv.add_user_message("Hi")
            >>> conv.get_turn_count()
            0
            >>> conv.add_assistant_message("Hello!")
            >>> conv.get_turn_count()
            1
        """
        if len(self.messages) < 2:
            return 0

        # Count complete turns (user + assistant pairs)
        # If last message is from user, it's an incomplete turn
        turn_count = 0
        for i in range(0, len(self.messages) - 1, 2):
            if (i + 1 < len(self.messages) and
                    self.messages[i].get("role") == "user" and
                    self.messages[i + 1].get("role") == "assistant"):
                turn_count += 1

        return turn_count

    def get_message_count(self) -> int:
        """
        Get the total number of messages in the conversation.

        Returns the count of all messages (both user and assistant messages)
        that have been added to the conversation.

        Returns:
            int: Total number of messages

        Example:
            >>> conv = Conversation()
            >>> conv.add_user_message("Hi")
            >>> conv.add_assistant_message("Hello!")
            >>> conv.get_message_count()
            2
        """
        return len(self.messages)

    def clear(self) -> None:
        """
        Clear all messages from the conversation.

        Removes all messages from the conversation history, effectively starting
        a new conversation. The conversation instance is reused but all history
        is removed. Timestamps are NOT reset.

        This is useful for:
        - Starting a new conversation while keeping the same Conversation instance
        - Resetting context without creating a new object
        - Memory management in long-running applications

        Example:
            >>> conv = Conversation()
            >>> conv.add_user_message("Hello")
            >>> len(conv.messages)
            1
            >>> conv.clear()
            >>> len(conv.messages)
            0
        """
        old_count = len(self.messages)
        self.messages = []
        logger.debug(f"Cleared conversation (removed {old_count} messages)")

    def is_empty(self) -> bool:
        """
        Check if the conversation has any messages.

        Returns:
            bool: True if no messages have been added, False otherwise

        Example:
            >>> conv = Conversation()
            >>> conv.is_empty()
            True
            >>> conv.add_user_message("Hello")
            >>> conv.is_empty()
            False
        """
        return len(self.messages) == 0

    def get_last_message(self) -> Optional[Dict[str, str]]:
        """
        Get the last message in the conversation.

        Returns the most recent message added to the conversation, or None
        if the conversation is empty.

        Returns:
            Optional[Dict[str, str]]: The last message dictionary with "role"
                and "content" keys, or None if conversation is empty

        Example:
            >>> conv = Conversation()
            >>> conv.add_user_message("Hello")
            >>> last = conv.get_last_message()
            >>> last['content']
            'Hello'
        """
        if not self.messages:
            return None
        return self.messages[-1].copy()

    def get_last_user_message(self) -> Optional[Dict[str, str]]:
        """
        Get the last user message in the conversation.

        Searches backwards through the message history to find the most recent
        message from the user.

        Returns:
            Optional[Dict[str, str]]: The last user message dictionary, or None
                if no user messages exist

        Example:
            >>> conv = Conversation()
            >>> conv.add_user_message("What is AI?")
            >>> conv.add_assistant_message("AI is...")
            >>> conv.add_user_message("Tell me more")
            >>> last_user = conv.get_last_user_message()
            >>> last_user['content']
            'Tell me more'
        """
        # Search backwards through messages
        for message in reversed(self.messages):
            if message.get("role") == "user":
                return message.copy()
        return None

    def get_last_assistant_message(self) -> Optional[Dict[str, str]]:
        """
        Get the last assistant message in the conversation.

        Searches backwards through the message history to find the most recent
        message from the assistant.

        Returns:
            Optional[Dict[str, str]]: The last assistant message dictionary, or None
                if no assistant messages exist

        Example:
            >>> conv = Conversation()
            >>> conv.add_user_message("Hello")
            >>> conv.add_assistant_message("Hi!")
            >>> last_asst = conv.get_last_assistant_message()
            >>> last_asst['content']
            'Hi!'
        """
        # Search backwards through messages
        for message in reversed(self.messages):
            if message.get("role") == "assistant":
                return message.copy()
        return None

    def _trim_to_max_turns(self) -> None:
        """
        Trim conversation history to max_turns if limit is set.

        When the conversation exceeds max_turns, removes the oldest turn
        (one user message + one assistant response) to maintain the limit.

        This is an internal method called automatically after adding messages.

        Example:
            >>> conv = Conversation(max_turns=2)
            >>> for i in range(5):
            ...     conv.add_user_message(f"Message {i}")
            ...     conv.add_assistant_message(f"Response {i}")
            >>> conv.get_turn_count()
            2
        """
        if self.max_turns is None:
            return

        current_turns = self.get_turn_count()
        if current_turns > self.max_turns:
            # Remove oldest turn (2 messages: user + assistant)
            self.messages = self.messages[2:]
            logger.debug(
                f"Trimmed conversation to max_turns={self.max_turns} "
                f"(removed oldest turn)"
            )

    def get_stats(self) -> Dict[str, Any]:
        """
        Get conversation statistics.

        Returns various statistics about the conversation including message counts,
        turn count, and creation time information.

        Returns:
            Dict[str, Any]: Dictionary containing:
                - 'total_messages' (int): Total number of messages
                - 'total_turns' (int): Number of complete turns
                - 'user_messages' (int): Number of user messages
                - 'assistant_messages' (int): Number of assistant messages
                - 'is_empty' (bool): Whether conversation is empty
                - 'created_at' (str): ISO format creation timestamp
                - 'last_updated' (str): ISO format last update timestamp
                - 'duration_seconds' (float): Seconds since creation

        Example:
            >>> conv = Conversation()
            >>> conv.add_user_message("Hello")
            >>> conv.add_assistant_message("Hi!")
            >>> stats = conv.get_stats()
            >>> stats['total_messages']
            2
            >>> stats['total_turns']
            1
        """
        now = datetime.now()
        duration = (now - self.created_at).total_seconds()

        user_count = sum(1 for msg in self.messages if msg.get("role") == "user")
        assistant_count = sum(1 for msg in self.messages if msg.get("role") == "assistant")

        return {
            'total_messages': len(self.messages),
            'total_turns': self.get_turn_count(),
            'user_messages': user_count,
            'assistant_messages': assistant_count,
            'is_empty': self.is_empty(),
            'created_at': self.created_at.isoformat(),
            'last_updated': self.last_updated.isoformat(),
            'duration_seconds': duration,
        }

    def to_dict(self) -> Dict[str, Any]:
        """
        Export conversation to dictionary format.

        Serializes the entire conversation including history and metadata
        to a dictionary. Useful for serialization to JSON, database storage,
        or passing to other components.

        Returns:
            Dict[str, Any]: Dictionary containing:
                - 'messages' (List[Dict]): All conversation messages
                - 'stats' (Dict): Conversation statistics
                - 'metadata' (Dict): Conversation metadata

        Example:
            >>> conv = Conversation()
            >>> conv.add_user_message("Hello")
            >>> conv.add_assistant_message("Hi!")
            >>> data = conv.to_dict()
            >>> len(data['messages'])
            2
        """
        return {
            'messages': self.get_messages(),
            'stats': self.get_stats(),
            'metadata': {
                'max_turns': self.max_turns,
                'created_at': self.created_at.isoformat(),
                'last_updated': self.last_updated.isoformat(),
            }
        }

    def to_json(self) -> str:
        """
        Export conversation to JSON string format.

        Serializes the conversation to a JSON string. Useful for saving to files
        or transmitting over networks.

        Returns:
            str: JSON string representation of the conversation

        Example:
            >>> conv = Conversation()
            >>> conv.add_user_message("Hello")
            >>> json_str = conv.to_json()
            >>> isinstance(json_str, str)
            True
        """
        return json.dumps(self.to_dict(), indent=2)

    def from_messages(self, messages: List[Dict[str, str]]) -> None:
        """
        Load conversation from a list of message dictionaries.

        Allows restoring a conversation from previously saved messages.
        Validates that all messages have proper format before loading.

        Args:
            messages (List[Dict[str, str]]): List of message dictionaries
                with "role" and "content" keys

        Raises:
            ValueError: If message format is invalid
            TypeError: If messages is not a list

        Example:
            >>> conv = Conversation()
            >>> msgs = [
            ...     {"role": "user", "content": "Hello"},
            ...     {"role": "assistant", "content": "Hi!"}
            ... ]
            >>> conv.from_messages(msgs)
            >>> len(conv.messages)
            2
        """
        if not isinstance(messages, list):
            error_msg = f"messages must be a list, got {type(messages).__name__}"
            logger.error(error_msg)
            raise TypeError(error_msg)

        # Validate each message
        for i, msg in enumerate(messages):
            if not isinstance(msg, dict):
                error_msg = f"Message {i} must be a dict, got {type(msg).__name__}"
                logger.error(error_msg)
                raise ValueError(error_msg)

            if "role" not in msg or "content" not in msg:
                error_msg = f"Message {i} missing 'role' or 'content' key"
                logger.error(error_msg)
                raise ValueError(error_msg)

            role = msg.get("role", "").lower()
            if role not in ("user", "assistant"):
                error_msg = (
                    f"Message {i} has invalid role '{role}'. "
                    f"Must be 'user' or 'assistant'."
                )
                logger.error(error_msg)
                raise ValueError(error_msg)

        # Clear existing messages and load new ones
        self.messages = messages.copy()
        self.last_updated = datetime.now()
        logger.debug(f"Loaded {len(messages)} messages into conversation")
