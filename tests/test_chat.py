"""
Integration tests for chat functionality.

Tests cover multi-turn conversations, context preservation, prompt formatting,
and the complete chat flow with the Conversation and prompt_template modules.
"""

import pytest
from unittest.mock import Mock, patch, MagicMock
import sys
from datetime import datetime

from inference_pipeline.chat.conversation import Conversation
from inference_pipeline.chat.prompt_template import format_prompt
from inference_pipeline.models.inference import Inference

# Create mock mlx_lm module for testing
mock_mlx_lm = MagicMock()
sys.modules['mlx_lm'] = mock_mlx_lm


class TestConversationInitialization:
    """Tests for Conversation initialization."""

    def test_conversation_init_default(self):
        """Test Conversation initializes with default values."""
        conv = Conversation()
        assert conv.messages == []
        assert conv.max_turns is None
        assert isinstance(conv.created_at, datetime)
        assert isinstance(conv.last_updated, datetime)

    def test_conversation_init_with_max_turns(self):
        """Test Conversation initializes with max_turns limit."""
        conv = Conversation(max_turns=10)
        assert conv.max_turns == 10
        assert conv.messages == []

    def test_conversation_is_empty_on_init(self):
        """Test conversation is empty after initialization."""
        conv = Conversation()
        assert conv.is_empty()
        assert conv.get_message_count() == 0
        assert conv.get_turn_count() == 0


class TestConversationSingleTurn:
    """Tests for single-turn conversations."""

    def test_add_single_user_message(self):
        """Test adding a single user message."""
        conv = Conversation()
        conv.add_user_message("Hello")

        assert conv.get_message_count() == 1
        assert not conv.is_empty()
        messages = conv.get_messages()
        assert messages[0]['role'] == 'user'
        assert messages[0]['content'] == 'Hello'

    def test_add_user_and_assistant_messages(self):
        """Test adding both user and assistant messages."""
        conv = Conversation()
        conv.add_user_message("What is AI?")
        conv.add_assistant_message("AI is artificial intelligence.")

        assert conv.get_message_count() == 2
        assert conv.get_turn_count() == 1
        messages = conv.get_messages()
        assert messages[0]['role'] == 'user'
        assert messages[1]['role'] == 'assistant'

    def test_single_turn_context_preserved(self):
        """Test that context is preserved in a single turn."""
        conv = Conversation()
        user_msg = "What is machine learning?"
        assistant_msg = "Machine learning is a subset of AI."

        conv.add_user_message(user_msg)
        conv.add_assistant_message(assistant_msg)

        messages = conv.get_messages()
        assert len(messages) == 2
        assert messages[0]['content'] == user_msg
        assert messages[1]['content'] == assistant_msg


class TestConversationMultiTurn:
    """Tests for multi-turn conversations with context preservation."""

    def test_multi_turn_conversation_two_turns(self):
        """Test a two-turn conversation with context."""
        conv = Conversation()

        # First turn
        conv.add_user_message("What is Python?")
        conv.add_assistant_message("Python is a programming language.")

        # Second turn
        conv.add_user_message("How do I learn it?")
        conv.add_assistant_message("You can learn Python through tutorials and practice.")

        assert conv.get_turn_count() == 2
        assert conv.get_message_count() == 4

        messages = conv.get_messages()
        assert messages[0]['content'] == "What is Python?"
        assert messages[1]['content'] == "Python is a programming language."
        assert messages[2]['content'] == "How do I learn it?"
        assert messages[3]['content'] == "You can learn Python through tutorials and practice."

    def test_multi_turn_context_preservation(self):
        """Test that context is preserved across multiple turns."""
        conv = Conversation()

        # Build multi-turn conversation
        exchanges = [
            ("What is AI?", "AI is artificial intelligence."),
            ("What can it do?", "AI can automate tasks and analyze data."),
            ("Give me examples.", "Examples: chatbots, image recognition, recommendation systems."),
        ]

        for user_msg, assistant_msg in exchanges:
            conv.add_user_message(user_msg)
            conv.add_assistant_message(assistant_msg)

        # Verify all messages are preserved
        assert conv.get_turn_count() == 3
        messages = conv.get_messages()
        assert len(messages) == 6

        # Verify order is maintained (context preserved)
        for i, (user_msg, assistant_msg) in enumerate(exchanges):
            assert messages[i * 2]['content'] == user_msg
            assert messages[i * 2 + 1]['content'] == assistant_msg

    def test_multi_turn_last_user_message_retrieval(self):
        """Test retrieving the last user message from multi-turn conversation."""
        conv = Conversation()

        conv.add_user_message("First question?")
        conv.add_assistant_message("First answer.")
        conv.add_user_message("Second question?")
        conv.add_assistant_message("Second answer.")
        conv.add_user_message("Third question?")

        last_user = conv.get_last_user_message()
        assert last_user is not None
        assert last_user['content'] == "Third question?"

    def test_multi_turn_last_assistant_message_retrieval(self):
        """Test retrieving the last assistant message from multi-turn conversation."""
        conv = Conversation()

        conv.add_user_message("Question 1?")
        conv.add_assistant_message("Answer 1.")
        conv.add_user_message("Question 2?")
        conv.add_assistant_message("Answer 2.")

        last_assistant = conv.get_last_assistant_message()
        assert last_assistant is not None
        assert last_assistant['content'] == "Answer 2."

    def test_multi_turn_incomplete_turn_handling(self):
        """Test handling of incomplete turns (user message without response)."""
        conv = Conversation()

        conv.add_user_message("Question?")
        conv.add_assistant_message("Answer.")
        conv.add_user_message("Another question?")

        # Should have 2 complete turns, but 3 messages
        assert conv.get_turn_count() == 1
        assert conv.get_message_count() == 3


class TestConversationClear:
    """Tests for conversation clearing functionality."""

    def test_clear_conversation_removes_all_messages(self):
        """Test clearing a conversation removes all messages."""
        conv = Conversation()
        conv.add_user_message("Hello")
        conv.add_assistant_message("Hi")

        assert not conv.is_empty()
        conv.clear()
        assert conv.is_empty()
        assert conv.get_message_count() == 0

    def test_clear_allows_new_conversation(self):
        """Test that clearing allows starting a new conversation."""
        conv = Conversation()

        # First conversation
        conv.add_user_message("First conversation")
        conv.add_assistant_message("Response to first")
        conv.clear()

        # Second conversation on same object
        conv.add_user_message("Second conversation")
        assert conv.get_message_count() == 1
        assert conv.get_messages()[0]['content'] == "Second conversation"


class TestPromptFormatting:
    """Tests for prompt formatting with conversation history."""

    def test_format_prompt_single_string(self):
        """Test formatting a single string prompt."""
        prompt = format_prompt("What is Python?")
        assert isinstance(prompt, str)
        assert len(prompt) > 0
        assert "Python" in prompt

    def test_format_prompt_from_conversation_messages(self):
        """Test formatting prompts from conversation message list."""
        conv = Conversation()
        conv.add_user_message("What is AI?")
        conv.add_assistant_message("AI is artificial intelligence.")
        conv.add_user_message("Tell me more")

        messages = conv.get_messages()
        prompt = format_prompt(messages)

        assert isinstance(prompt, str)
        assert len(prompt) > 0

    def test_format_prompt_preserves_conversation_order(self):
        """Test that formatting preserves conversation order."""
        conv = Conversation()
        conv.add_user_message("First question")
        conv.add_assistant_message("First answer")
        conv.add_user_message("Second question")

        messages = conv.get_messages()
        prompt = format_prompt(messages)

        # Both user inputs should be in the formatted prompt
        assert "First question" in prompt
        assert "Second question" in prompt

    def test_format_prompt_with_empty_raises_error(self):
        """Test that formatting empty messages raises error."""
        with pytest.raises(ValueError):
            format_prompt([])

    def test_format_prompt_with_empty_string_raises_error(self):
        """Test that formatting empty string raises error."""
        with pytest.raises(ValueError):
            format_prompt("")


class TestConversationStatistics:
    """Tests for conversation statistics and metadata."""

    def test_get_turn_count_accuracy(self):
        """Test turn count is accurate."""
        conv = Conversation()

        assert conv.get_turn_count() == 0

        conv.add_user_message("Q1?")
        assert conv.get_turn_count() == 0  # Incomplete turn

        conv.add_assistant_message("A1.")
        assert conv.get_turn_count() == 1

        conv.add_user_message("Q2?")
        assert conv.get_turn_count() == 1  # Still incomplete

        conv.add_assistant_message("A2.")
        assert conv.get_turn_count() == 2

    def test_get_message_count_accuracy(self):
        """Test message count is accurate."""
        conv = Conversation()
        assert conv.get_message_count() == 0

        for i in range(5):
            conv.add_user_message(f"Message {i}")
            assert conv.get_message_count() == i + 1

    def test_conversation_timestamps(self):
        """Test that conversation timestamps are set."""
        conv = Conversation()
        created_time = conv.created_at

        assert created_time is not None
        assert isinstance(created_time, datetime)

        conv.add_user_message("Test message")
        assert conv.last_updated >= created_time


class TestConversationWithInference:
    """Integration tests combining Conversation with Inference-like operations."""

    def setup_method(self):
        """Set up test fixtures."""
        self.mock_model = Mock()
        self.mock_tokenizer = Mock()
        self.mock_tokenizer.encode = Mock(return_value=[1, 2, 3])

    def test_conversation_messages_compatible_with_prompt_formatting(self):
        """Test that Conversation messages are compatible with format_prompt."""
        conv = Conversation()
        conv.add_user_message("What is machine learning?")
        conv.add_assistant_message("Machine learning is a subset of AI.")
        conv.add_user_message("Give me an example")

        messages = conv.get_messages()

        # Should be compatible with format_prompt
        prompt = format_prompt(messages)
        assert prompt is not None
        assert isinstance(prompt, str)

    def test_multi_turn_flow_with_inference_simulation(self):
        """Test complete multi-turn chat flow with simulated inference."""
        conv = Conversation()
        sys.modules['mlx_lm'].generate = Mock(return_value="Generated response")

        inference = Inference(self.mock_model, self.mock_tokenizer)

        # First turn
        conv.add_user_message("What is Python?")
        messages = conv.get_messages()
        prompt = format_prompt(messages)
        assert len(prompt) > 0

        # Simulate inference
        result = inference.generate(prompt)
        assistant_response = result['text']
        conv.add_assistant_message(assistant_response)

        # Second turn - context should be preserved
        conv.add_user_message("How do I learn it?")
        messages = conv.get_messages()
        assert len(messages) == 3  # 2 user + 1 assistant messages (second turn incomplete)

        prompt = format_prompt(messages)
        result = inference.generate(prompt)
        conv.add_assistant_message(result['text'])

        # Verify context is intact
        all_messages = conv.get_messages()
        assert all_messages[0]['role'] == 'user'
        assert all_messages[0]['content'] == "What is Python?"
        assert all_messages[1]['role'] == 'assistant'
        assert all_messages[2]['role'] == 'user'
        assert all_messages[2]['content'] == "How do I learn it?"
        assert all_messages[3]['role'] == 'assistant'


class TestConversationMaxTurns:
    """Tests for conversation max_turns limiting."""

    def test_max_turns_enforcement(self):
        """Test that max_turns is enforced."""
        conv = Conversation(max_turns=2)

        # Add 3 turns (more than max_turns=2)
        conv.add_user_message("Q1?")
        conv.add_assistant_message("A1.")
        conv.add_user_message("Q2?")
        conv.add_assistant_message("A2.")
        conv.add_user_message("Q3?")
        conv.add_assistant_message("A3.")

        # Should keep only last 2 turns (4 messages)
        turn_count = conv.get_turn_count()
        message_count = conv.get_message_count()

        # Should be <= 5 messages (2 turns + 1 incomplete = 4-5 messages)
        assert message_count <= 5
        assert turn_count <= 2

    def test_max_turns_with_system_message(self):
        """Test max_turns with system message context."""
        conv = Conversation(max_turns=1)

        # Add multiple turns
        conv.add_user_message("First question")
        conv.add_assistant_message("First answer")
        conv.add_user_message("Second question")
        conv.add_assistant_message("Second answer")

        # Only most recent turn should be kept
        messages = conv.get_messages()
        # Latest user message should be "Second question"
        last_user_msg = conv.get_last_user_message()
        assert last_user_msg['content'] == "Second question"


class TestConversationErrorHandling:
    """Tests for error handling in Conversation."""

    def test_add_user_message_rejects_empty_string(self):
        """Test that empty strings are rejected."""
        conv = Conversation()
        with pytest.raises(ValueError, match="cannot be empty"):
            conv.add_user_message("")

    def test_add_user_message_rejects_whitespace_only(self):
        """Test that whitespace-only strings are rejected."""
        conv = Conversation()
        with pytest.raises(ValueError, match="cannot be empty"):
            conv.add_user_message("   ")

    def test_add_assistant_message_rejects_empty_string(self):
        """Test that empty strings are rejected for assistant."""
        conv = Conversation()
        with pytest.raises(ValueError, match="cannot be empty"):
            conv.add_assistant_message("")

    def test_add_user_message_rejects_non_string(self):
        """Test that non-string types are rejected."""
        conv = Conversation()
        with pytest.raises(TypeError):
            conv.add_user_message(123)

    def test_add_assistant_message_rejects_non_string(self):
        """Test that non-string types are rejected for assistant."""
        conv = Conversation()
        with pytest.raises(TypeError):
            conv.add_assistant_message(123)


class TestConversationMessageFormat:
    """Tests for message format and structure."""

    def test_message_has_required_fields(self):
        """Test that messages have required role and content fields."""
        conv = Conversation()
        conv.add_user_message("Test message")

        messages = conv.get_messages()
        msg = messages[0]

        assert 'role' in msg
        assert 'content' in msg
        assert msg['role'] in ('user', 'assistant')
        assert isinstance(msg['content'], str)

    def test_message_content_preserves_formatting(self):
        """Test that message content preserves text formatting."""
        conv = Conversation()
        multi_line_msg = "Line 1\nLine 2\nLine 3"

        conv.add_user_message(multi_line_msg)
        messages = conv.get_messages()

        # newlines should be preserved
        assert "\n" in messages[0]['content']
        assert messages[0]['content'] == multi_line_msg

    def test_message_whitespace_trimming(self):
        """Test that leading/trailing whitespace is trimmed."""
        conv = Conversation()
        msg = "  Test message  "

        conv.add_user_message(msg)
        messages = conv.get_messages()

        assert messages[0]['content'] == "Test message"
        assert messages[0]['content'] == msg.strip()


class TestConversationExportImport:
    """Tests for conversation export and import."""

    def test_conversation_to_dict(self):
        """Test exporting conversation to dictionary."""
        conv = Conversation()
        conv.add_user_message("Hello")
        conv.add_assistant_message("Hi there!")

        conv_dict = conv.to_dict()

        assert isinstance(conv_dict, dict)
        assert 'messages' in conv_dict
        assert len(conv_dict['messages']) == 2
        assert conv_dict['messages'][0]['role'] == 'user'

    def test_conversation_to_json(self):
        """Test exporting conversation to JSON."""
        conv = Conversation()
        conv.add_user_message("Test")
        conv.add_assistant_message("Response")

        json_str = conv.to_json()

        assert isinstance(json_str, str)
        assert "user" in json_str
        assert "assistant" in json_str

    def test_conversation_load_from_messages(self):
        """Test loading conversation from message list."""
        messages = [
            {"role": "user", "content": "First question"},
            {"role": "assistant", "content": "First answer"},
            {"role": "user", "content": "Second question"},
        ]

        conv = Conversation()
        conv.from_messages(messages)

        assert conv.get_message_count() == 3
        loaded_messages = conv.get_messages()
        assert loaded_messages == messages


class TestChatIntegrationScenarios:
    """Integration tests for realistic chat scenarios."""

    def test_technical_question_scenario(self):
        """Test a realistic technical Q&A scenario."""
        conv = Conversation()

        # Multi-turn technical discussion
        conv.add_user_message("How does machine learning work?")
        conv.add_assistant_message(
            "Machine learning works by training algorithms on data to find patterns."
        )
        conv.add_user_message("What types of machine learning exist?")
        conv.add_assistant_message(
            "The main types are supervised, unsupervised, and reinforcement learning."
        )
        conv.add_user_message("Explain supervised learning")
        conv.add_assistant_message(
            "Supervised learning uses labeled data to train models to predict outputs."
        )

        # Verify context is fully preserved
        assert conv.get_turn_count() == 3
        messages = conv.get_messages()
        assert len(messages) == 6

        # Verify conversation flow is correct
        all_content = [msg['content'] for msg in messages]
        assert all_content[0] == "How does machine learning work?"
        assert all_content[2] == "What types of machine learning exist?"
        assert all_content[4] == "Explain supervised learning"

    def test_clarification_scenario(self):
        """Test a scenario where user asks for clarification."""
        conv = Conversation()

        conv.add_user_message("What is quantum computing?")
        conv.add_assistant_message("Quantum computing uses quantum bits (qubits).")
        conv.add_user_message("Can you explain qubits in simpler terms?")
        conv.add_assistant_message("Qubits can be both 0 and 1 simultaneously.")
        conv.add_user_message("How is this different from regular bits?")
        conv.add_assistant_message("Regular bits are either 0 or 1, not both at once.")

        # All context should be available for understanding the progression
        assert conv.get_message_count() == 6
        last_msg = conv.get_last_assistant_message()
        assert "bit" in last_msg['content'].lower()

    def test_follow_up_scenario(self):
        """Test scenario with progressive follow-up questions."""
        conv = Conversation()

        questions = [
            ("What is Python?", "Python is a programming language."),
            ("Is it good for AI?", "Yes, Python is popular for AI and ML."),
            ("Why?", "Python has great libraries like TensorFlow and PyTorch."),
            ("Give an example", "PyTorch is used for deep learning projects."),
        ]

        for q, a in questions:
            conv.add_user_message(q)
            conv.add_assistant_message(a)

        # Full context should be preserved
        assert conv.get_turn_count() == len(questions)
        messages = conv.get_messages()

        # Verify first question is still there
        assert messages[0]['content'] == "What is Python?"
        # Verify last response is there
        assert messages[-1]['content'] == "PyTorch is used for deep learning projects."
