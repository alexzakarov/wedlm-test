"""
WeDLM-8B-Instruct Interactive Inference Pipeline.

A Python module for running interactive inference with the WeDLM-8B-Instruct
model optimized for Apple Silicon using MLX-LM framework.

Example:
    Basic usage of the inference pipeline::

        from inference_pipeline.models import load_model
        from inference_pipeline.chat import ChatInterface

        # Load the model
        model, tokenizer = load_model()

        # Create chat interface
        chat = ChatInterface(model, tokenizer)

        # Interact with the model
        response = chat.generate("What is machine learning?")
"""

__version__ = "0.1.0"
__author__ = "WeDLM Project"

__all__ = [
    "__version__",
    "__author__",
]
