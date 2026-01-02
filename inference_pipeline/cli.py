"""
Command-line interface for the WeDLM inference pipeline.

This module provides the main entry point for the interactive chat interface.
It handles command-line argument parsing, model loading, conversation management,
and the interactive chat loop.

The CLI provides:
- Model loading and caching from Hugging Face
- Interactive multi-turn conversation with context preservation
- Custom system prompt support
- Built-in commands (exit, quit, clear)
- Performance metrics and progress indicators
- Comprehensive error handling with helpful messages

Example:
    >>> # Run with default system prompt
    >>> python -m inference_pipeline.cli
    >>> # Run with custom system prompt
    >>> python -m inference_pipeline.cli --system-prompt "You are a helpful Python expert"
"""

import argparse
import sys
import time
import threading

from inference_pipeline.config.settings import Config
from inference_pipeline.utils.logging import get_logger, configure_logging
from inference_pipeline.utils.platform import check_apple_silicon
from inference_pipeline.models.model_loader import ModelLoader
from inference_pipeline.models.inference import Inference
from inference_pipeline.chat.conversation import Conversation
from inference_pipeline.chat.prompt_template import format_prompt

logger = get_logger(__name__)

# Spinner animation frames for progress indication
SPINNER_FRAMES = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]
SIMPLE_SPINNER_FRAMES = ["|", "/", "-", "\\"]

# Default system prompt for the WeDLM model
DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful and thoughtful assistant. "
    "Provide clear, concise, and accurate responses to user queries."
)


def parse_arguments() -> argparse.Namespace:
    """
    Parse command-line arguments.

    Returns:
        argparse.Namespace: Parsed command-line arguments with attributes:
            - system_prompt (str): Custom system prompt for the model
            - help (bool): Show help message
            - version (bool): Show version information

    Example:
        >>> args = parse_arguments()
        >>> print(args.system_prompt)
    """
    parser = argparse.ArgumentParser(
        prog="inference_pipeline",
        description=(
            "Interactive chat interface for WeDLM-8B-Instruct-MLX-4bit model. "
            "Leverages MLX framework for efficient inference on Apple Silicon."
        ),
        epilog=(
            "Examples:\n"
            "  python -m inference_pipeline.cli\n"
            "  python -m inference_pipeline.cli --system-prompt 'You are a Python expert'\n"
            "  DEBUG=1 python -m inference_pipeline.cli"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--system-prompt",
        type=str,
        default=DEFAULT_SYSTEM_PROMPT,
        help=(
            "Custom system prompt to guide model behavior. "
            f"(default: '{DEFAULT_SYSTEM_PROMPT}')"
        ),
        metavar="PROMPT",
    )

    parser.add_argument(
        "--version",
        action="version",
        version="%(prog)s 1.0.0",
    )

    return parser.parse_args()


def show_welcome_message() -> None:
    """
    Display welcome message and usage instructions.

    Example:
        >>> show_welcome_message()
    """
    print()
    print("=" * 80)
    print("WeDLM Interactive Chat Interface")
    print("=" * 80)
    print()
    print("Commands:")
    print("  exit, quit    - Exit the chat interface")
    print("  clear         - Clear conversation history and start fresh")
    print()
    print("Tips:")
    print("  - Type your message and press Enter to send")
    print("  - The model will respond with a generated message")
    print("  - Conversation history is preserved across turns")
    print()
    print("-" * 80)
    print()


def get_user_input(prompt: str = "> ") -> str:
    """
    Get user input from stdin with error handling.

    Args:
        prompt (str): Prompt to display to user. Defaults to "> "

    Returns:
        str: User input, stripped of whitespace

    Example:
        >>> user_input = get_user_input()
        >>> print(f"You said: {user_input}")
    """
    try:
        user_input = input(prompt)
        return user_input.strip()
    except EOFError:
        # Handle Ctrl+D (EOF)
        logger.debug("EOF received, exiting")
        return "exit"
    except KeyboardInterrupt:
        # Handle Ctrl+C
        logger.debug("KeyboardInterrupt received, exiting")
        return "exit"


def handle_command(
    command: str, conversation: Conversation
) -> bool:
    """
    Handle built-in chat commands.

    Args:
        command (str): User input that might be a command
        conversation (Conversation): Conversation instance to potentially clear

    Returns:
        bool: True if command was handled and should continue chat, False to exit

    Example:
        >>> conv = Conversation()
        >>> continue_chat = handle_command("clear", conv)
        >>> continue_chat
        True
        >>> continue_chat = handle_command("exit", conv)
        >>> continue_chat
        False
    """
    command_lower = command.lower().strip()

    # Check for exit commands
    if command_lower in ("exit", "quit"):
        logger.debug("User requested exit")
        print()
        print("Goodbye! Thank you for using WeDLM Interactive Chat.")
        print()
        return False

    # Check for clear command
    if command_lower == "clear":
        conversation.clear()
        print()
        print("[Conversation history cleared]")
        print()
        logger.debug("Conversation cleared")
        return True

    # Not a command
    return None


class ProgressIndicator:
    """
    Animated progress indicator for long-running operations.

    This class provides a thread-safe spinner animation to show progress
    during model loading and text generation.

    Example:
        >>> indicator = ProgressIndicator("Loading model")
        >>> indicator.start()
        >>> # Do some work...
        >>> indicator.stop()
    """

    def __init__(self, message: str, frames: list = None):
        """
        Initialize progress indicator.

        Args:
            message (str): Message to display alongside spinner
            frames (list): List of spinner frames. Defaults to braille frames.
        """
        self.message = message
        self.frames = frames or SPINNER_FRAMES
        self.is_running = False
        self.thread = None
        self.frame_index = 0

    def _animate(self) -> None:
        """
        Animation loop that runs in a separate thread.
        """
        while self.is_running:
            frame = self.frames[self.frame_index % len(self.frames)]
            print(f"\r{frame} {self.message}", end="", flush=True)
            self.frame_index += 1
            time.sleep(0.1)

    def start(self) -> None:
        """
        Start the progress animation in a background thread.
        """
        if not self.is_running:
            self.is_running = True
            self.frame_index = 0
            self.thread = threading.Thread(target=self._animate, daemon=True)
            self.thread.start()
            logger.debug(f"Progress indicator started: {self.message}")

    def stop(self) -> None:
        """
        Stop the progress animation and clear the line.
        """
        if self.is_running:
            self.is_running = False
            if self.thread:
                self.thread.join(timeout=0.5)
            print("\r", end="")  # Clear the line
            logger.debug(f"Progress indicator stopped: {self.message}")


def show_loading_indicator(message: str) -> ProgressIndicator:
    """
    Show an animated loading indicator for model loading.

    Returns a ProgressIndicator instance that can be started and stopped.
    Uses braille spinner frames for smooth animation.

    Args:
        message (str): Message to display with the spinner

    Returns:
        ProgressIndicator: The progress indicator instance

    Example:
        >>> indicator = show_loading_indicator("Loading model")
        >>> indicator.start()
        >>> # Do work...
        >>> indicator.stop()
    """
    return ProgressIndicator(message, frames=SPINNER_FRAMES)


def show_generation_indicator() -> ProgressIndicator:
    """
    Show an animated progress indicator for text generation.

    Returns a ProgressIndicator instance that displays animation while
    the model generates a response.

    Returns:
        ProgressIndicator: The progress indicator instance

    Example:
        >>> indicator = show_generation_indicator()
        >>> indicator.start()
        >>> # Generate text...
        >>> indicator.stop()
    """
    return ProgressIndicator("Generating response", frames=SIMPLE_SPINNER_FRAMES)


def format_metrics(metrics: dict) -> str:
    """
    Format inference metrics for display.

    Args:
        metrics (dict): Metrics dictionary from inference.generate()

    Returns:
        str: Formatted metrics string for display

    Example:
        >>> metrics = {"tokens_per_sec": 50.5, "generation_time_sec": 2.0}
        >>> print(format_metrics(metrics))
    """
    tokens_per_sec = metrics.get("tokens_per_sec", 0)
    generation_time = metrics.get("generation_time_sec", 0)
    tokens_generated = metrics.get("tokens_generated", 0)

    return (
        f"[{tokens_generated} tokens, {generation_time:.2f}s, "
        f"{tokens_per_sec:.1f} tokens/sec]"
    )


def run_chat_loop(
    inference: Inference,
    conversation: Conversation,
    system_prompt: str,
) -> None:
    """
    Run the interactive chat loop.

    This function implements the main chat loop where users can interact
    with the model. It handles user input, generates responses, and manages
    the conversation history.

    Args:
        inference (Inference): Initialized inference engine with model and tokenizer
        conversation (Conversation): Conversation manager for context preservation
        system_prompt (str): System prompt to guide model behavior

    Example:
        >>> loader = ModelLoader()
        >>> model, tokenizer = loader.load()
        >>> inference = Inference(model, tokenizer)
        >>> conversation = Conversation()
        >>> run_chat_loop(inference, conversation, "You are a helpful assistant")
    """
    logger.debug("Starting chat loop")

    show_welcome_message()

    while True:
        try:
            # Get user input
            user_input = get_user_input()

            if not user_input:
                continue

            # Check for built-in commands
            command_result = handle_command(user_input, conversation)
            if command_result is not None:
                # Command was handled (either continue or exit)
                if not command_result:
                    break  # Exit
                continue  # Continue chat loop

            # Add user message to conversation
            conversation.add_user_message(user_input)
            logger.debug(f"User message added: {len(user_input)} chars")

            # Build prompt with system prompt and conversation history
            messages = [
                {"role": "system", "content": system_prompt},
            ] + conversation.get_messages()

            logger.debug(f"Formatting prompt with {len(conversation.get_messages())} conversation messages")

            # Format prompt
            prompt = format_prompt(messages, tokenizer=inference.tokenizer)
            logger.debug(f"Prompt formatted: {len(prompt)} chars")

            # Generate response with progress indication
            indicator = show_generation_indicator()
            indicator.start()

            try:
                response_data = inference.generate(prompt)
            finally:
                indicator.stop()

            response_text = response_data.get("text", "").strip()

            if not response_text:
                print("[Error: Model generated empty response]")
                logger.error("Model generated empty response")
                continue

            # Add assistant message to conversation
            conversation.add_assistant_message(response_text)
            logger.debug(f"Assistant message added: {len(response_text)} chars")

            # Display response
            print()
            print(response_text)
            print()

            # Display metrics
            metrics = response_data.get("metrics", {})
            if metrics:
                metrics_str = format_metrics(metrics)
                print(metrics_str)
                print()

            logger.debug("Response generated and displayed")

        except ValueError as e:
            # Handle validation errors (e.g., input too long)
            print(f"[Input error: {e}]")
            print()
            logger.warning(f"Input validation error: {e}")
            continue

        except Exception as e:
            # Handle unexpected errors
            print(f"[Error during generation: {e}]")
            print()
            logger.error(f"Unexpected error during generation: {e}", exc_info=True)
            continue


def main() -> int:
    """
    Main entry point for the CLI.

    Handles platform detection, configuration, model loading, and starts
    the interactive chat loop. Returns appropriate exit codes.

    Returns:
        int: Exit code (0 for success, non-zero for errors)

    Example:
        >>> exit_code = main()
        >>> sys.exit(exit_code)
    """
    try:
        # Configure logging early
        configure_logging()

        logger.info("Starting WeDLM inference pipeline CLI")

        # Parse arguments
        args = parse_arguments()
        logger.debug(f"Arguments parsed: system_prompt={args.system_prompt[:50]}...")

        # Check Apple Silicon compatibility
        logger.info("Checking Apple Silicon compatibility")
        check_apple_silicon()
        logger.info("✓ Apple Silicon detected")

        # Create model loader
        logger.info(f"Initializing model loader for {Config.MODEL_ID}")
        loader = ModelLoader()

        # Load model with progress indication
        logger.info("Loading model from Hugging Face Hub...")
        indicator = show_loading_indicator("Loading model")
        indicator.start()
        try:
            model, tokenizer = loader.load()
        finally:
            indicator.stop()

        print(f"✓ Model loaded ({loader.load_time:.2f}s)")
        print()

        # Create inference engine
        logger.debug("Creating inference engine")
        inference = Inference(model, tokenizer)

        # Create conversation manager
        logger.debug("Creating conversation manager")
        conversation = Conversation()

        # Run chat loop
        logger.info("Starting interactive chat loop")
        run_chat_loop(inference, conversation, args.system_prompt)

        logger.info("Chat loop ended, exiting normally")
        return 0

    except RuntimeError as e:
        # Platform or framework compatibility errors
        print(f"[ERROR] {e}")
        logger.error(f"Runtime error: {e}")
        return 1

    except ImportError as e:
        # Missing dependencies
        print(f"[ERROR] Missing dependency: {e}")
        print()
        print("Please install required dependencies:")
        print("  pip install -r requirements.txt")
        logger.error(f"Import error (missing dependency): {e}")
        return 1

    except KeyboardInterrupt:
        # User pressed Ctrl+C
        print()
        print()
        print("Chat interrupted by user. Goodbye!")
        logger.info("Chat interrupted by user (KeyboardInterrupt)")
        return 0

    except Exception as e:
        # Unexpected errors
        print("[ERROR] An unexpected error occurred:")
        print(f"  {type(e).__name__}: {e}")
        print()
        print("Please check the logs for more details.")
        logger.error(f"Unexpected error: {e}", exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
