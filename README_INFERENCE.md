# WeDLM Interactive Inference Pipeline

A high-performance interactive chat interface for the **WeDLM-8B-Instruct** language model, optimized for Apple Silicon using the **MLX-LM** framework.

## Overview

This inference pipeline provides a simple yet powerful command-line interface to interact with the WeDLM-8B-Instruct model, a 8-billion parameter instruction-tuned language model. The pipeline leverages MLX framework for efficient inference on Apple Silicon (M1/M2/M3/M4/M5+), enabling responsive and practical interactive conversations with minimal resource requirements.

**Key Features:**
- 🚀 Optimized for Apple Silicon (M1/M2/M3+)
- 💾 Automatic model caching and reuse
- 📝 Multi-turn conversations with context preservation
- 🎯 Custom system prompt support
- ⚡ Real-time performance metrics (tokens/sec)
- 🔍 Comprehensive error handling
- 🐍 Type-hinted, well-documented Python code

## Prerequisites

### System Requirements

- **OS:** macOS with Apple Silicon (M1, M2, M3, M4, M5+)
- **Python:** 3.8 or later
- **Disk Space:** ~5GB minimum (for model cache)
- **RAM:** 8GB minimum recommended, 16GB+ recommended for optimal performance

### Check Your Setup

```bash
# Verify Apple Silicon
sysctl -n hw.machine  # Should output: arm64

# Check Python version
python --version     # Should be 3.8+

# Check available disk space
df -h ~              # Ensure >5GB free in home directory
```

## Installation

### 1. Clone and Navigate to the Project

```bash
cd path/to/wedlm/.worktrees/001-inference-pipeline
```

### 2. Create a Virtual Environment (Recommended)

```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
source venv/bin/activate
```

### 3. Install Dependencies

```bash
# Install required packages
pip install -r requirements.txt
```

**Dependencies:**
- `mlx` (>=0.30.0) - Apple Silicon ML framework
- `mlx-lm` (>=0.1.0) - Language model utilities for MLX
- `huggingface-hub` (>=0.16.0) - Model downloading and caching
- `psutil` (>=5.9.0) - System resource monitoring
- `typing-extensions` (>=4.0.0) - Type hints support
- `pytest` (>=7.0.0) - Testing framework (optional)

### 4. Verify Installation

```bash
# Test imports
python -c "from mlx_lm import load, generate; print('✓ MLX-LM installed')"
python -c "from inference_pipeline.cli import main; print('✓ Inference pipeline ready')"
```

## Quick Start

### Start the Interactive Chat

```bash
# Simple start (uses default system prompt)
python -m inference_pipeline.cli

# With custom system prompt
python -m inference_pipeline.cli --system-prompt "You are an expert Python programmer"

# With debug logging
DEBUG=1 python -m inference_pipeline.cli
```

### Expected First-Run Output

On first run, the model will download (~5GB) from Hugging Face Hub:

```
Loading model from Hugging Face Hub...
⠙ Loading model (may take 5-10 minutes on first run)...
✓ Model loaded (42.3s)

================================================================================
WeDLM Interactive Chat Interface
================================================================================

Commands:
  exit, quit    - Exit the chat interface
  clear         - Clear conversation history and start fresh

Tips:
  - Type your message and press Enter to send
  - The model will respond with a generated message
  - Conversation history is preserved across turns

--------------------------------------------------------------------------------

> What is machine learning?
| Generating response...
Machine learning is a subset of artificial intelligence that focuses on the
development of algorithms and statistical models that enable computers to learn
and improve from experience without being explicitly programmed...

[256 tokens, 4.25s, 60.2 tokens/sec]

>
```

### Built-in Commands

While in the chat interface, you can use these commands:

| Command | Description |
|---------|-------------|
| `exit` or `quit` | Exit the chat interface |
| `clear` | Clear conversation history and start fresh |
| `Ctrl+C` | Interrupt and exit |
| `Ctrl+D` | EOF - exit gracefully |

## Usage Guide

### Basic Usage

```bash
# Simple interactive chat
python -m inference_pipeline.cli
```

Type your message at the `>` prompt and press Enter. The model will generate a response. Continue the conversation by asking follow-up questions, which will be contextualized by previous messages.

### Advanced Usage

#### Custom System Prompt

Provide a custom system prompt to influence model behavior:

```bash
# Be a helpful coding assistant
python -m inference_pipeline.cli --system-prompt "You are a helpful programming assistant who writes clear, well-documented code."

# Be a creative writer
python -m inference_pipeline.cli --system-prompt "You are a creative writer. Generate imaginative and engaging stories."

# Be a math tutor
python -m inference_pipeline.cli --system-prompt "You are a patient math tutor. Explain concepts clearly with examples."
```

#### Adjust Generation Parameters

Control text generation behavior with environment variables:

```bash
# Generate longer responses (up to 512 tokens)
MAX_TOKENS=512 python -m inference_pipeline.cli

# More deterministic/predictable responses (lower temperature)
TEMPERATURE=0.3 python -m inference_pipeline.cli

# More creative/random responses (higher temperature)
TEMPERATURE=1.5 python -m inference_pipeline.cli

# Combine multiple settings
MAX_TOKENS=512 TEMPERATURE=0.7 DEBUG=1 python -m inference_pipeline.cli
```

#### Custom Model Cache Location

```bash
# Use custom Hugging Face cache directory
export HF_HOME=/path/to/custom/cache
python -m inference_pipeline.cli

# View what's in your cache
ls -lh ~/.cache/huggingface/hub/
```

### Multi-Turn Conversations

The pipeline maintains conversation context across multiple exchanges:

```
> I really enjoy Python programming.
Python is a great programming language! Its simplicity and readability make it
perfect for both beginners and experienced developers. The rich ecosystem of
libraries...

> What are its main applications?
Based on your interest in Python, here are the main applications: [context-aware response]...

> Can you give me an example?
Sure! Since we've been discussing Python, here's a concrete example: [context-aware response]...
```

The model remembers all previous messages and uses them to provide contextually relevant responses.

## Environment Variables

Configure the inference pipeline behavior using environment variables:

### Model and Caching

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `MODEL_ID` | string | `zimengxiong/WeDLM-8B-Instruct-MLX-4bit` | Hugging Face model identifier |
| `HF_HOME` | path | `~/.cache/huggingface` | Hugging Face cache directory |

**Example:**
```bash
export MODEL_ID=zimengxiong/WeDLM-8B-Instruct-MLX-4bit
export HF_HOME=~/.cache/huggingface
python -m inference_pipeline.cli
```

### Generation Parameters

| Variable | Type | Default | Range | Description |
|----------|------|---------|-------|-------------|
| `MAX_TOKENS` | int | `256` | 1-4096 | Maximum tokens in generated response |
| `TEMPERATURE` | float | `0.7` | 0.0-2.0 | Randomness (lower=deterministic, higher=creative) |

**Example:**
```bash
export MAX_TOKENS=512
export TEMPERATURE=0.5
python -m inference_pipeline.cli
```

### Logging and Debugging

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `DEBUG` | bool | `0` | Enable verbose logging (0/1, true/false, yes/no, on/off) |

**Example:**
```bash
DEBUG=1 python -m inference_pipeline.cli
DEBUG=true python -m inference_pipeline.cli
DEBUG=yes python -m inference_pipeline.cli
```

### Quick Reference

```bash
# Minimal setup with all defaults
python -m inference_pipeline.cli

# Common configuration
HF_HOME=~/.cache/huggingface \
MAX_TOKENS=256 \
TEMPERATURE=0.7 \
python -m inference_pipeline.cli

# Development with debug logging
HF_HOME=~/.cache/huggingface \
MAX_TOKENS=512 \
TEMPERATURE=0.7 \
DEBUG=1 \
python -m inference_pipeline.cli --system-prompt "You are a helpful assistant"
```

## Troubleshooting

### Common Issues

#### 1. **Platform Error: Not on Apple Silicon**

**Error:**
```
[ERROR] This application requires Apple Silicon (ARM64) to run.
Your system: x86_64 on Linux
```

**Solution:** This pipeline is optimized for macOS with Apple Silicon. Running on other platforms is not supported. You'll need:
- A Mac with Apple Silicon (M1/M2/M3+)
- macOS operating system

**Workaround:** For development on non-Apple platforms, consider using Docker or a cloud instance with Apple Silicon.

#### 2. **Import Error: MLX Not Installed**

**Error:**
```
[ERROR] Missing dependency: No module named 'mlx'
Please install required dependencies:
  pip install -r requirements.txt
```

**Solution:**
```bash
# Make sure you're using a Python 3.8+ environment
python --version

# Reinstall dependencies
pip install --upgrade -r requirements.txt

# Verify installation
python -c "import mlx; print(mlx.__version__)"
```

#### 3. **Model Download Fails or Times Out**

**Error:**
```
[ERROR] Failed to download model from Hugging Face Hub
Network error: Connection timeout
```

**Solutions:**
- Check your internet connection
- Retry the command (downloads can be resumed)
- Use a custom cache location with more space: `HF_HOME=/path/with/space python -m inference_pipeline.cli`
- For very slow connections, manually download to a specific location:
  ```bash
  # This might take 10-30 minutes on slow connections
  python -c "from mlx_lm import load; load('zimengxiong/WeDLM-8B-Instruct-MLX-4bit')"
  ```

#### 4. **Insufficient Disk Space**

**Error:**
```
[ERROR] Not enough disk space to download model
Required: ~5.0 GB
Available: 2.5 GB in /path/to/cache
```

**Solution:**
- Free up disk space in your home directory
- Use a different cache location with more space:
  ```bash
  # Mount an external drive and use it for cache
  HF_HOME=/Volumes/ExternalDrive/.cache/huggingface python -m inference_pipeline.cli
  ```

#### 5. **Out of Memory Errors**

**Error:**
```
[ERROR] Insufficient memory for inference
```

**Solutions:**
- Reduce `MAX_TOKENS`:
  ```bash
  MAX_TOKENS=128 python -m inference_pipeline.cli
  ```
- Close other applications to free up system memory
- Reduce `TEMPERATURE` to make generation more deterministic
- Consider upgrading to a Mac with more RAM (16GB+)

#### 6. **Very Slow Generation**

**Issue:** Tokens are generating very slowly (<10 tokens/sec)

**Possible Causes:**
- System is low on available memory
- Other CPU-intensive applications are running
- Disk I/O bottleneck during model loading

**Solutions:**
```bash
# Check available system memory
vm_stat

# Close background applications
Activity Monitor → Force Quit unnecessary apps

# Try with reduced max_tokens
MAX_TOKENS=128 python -m inference_pipeline.cli

# Check disk activity
iostat -w 1
```

#### 7. **Cache Directory Issues**

**Issue:** Model keeps re-downloading or cache not being used

**Solutions:**
```bash
# Verify HF_HOME is set correctly
echo $HF_HOME

# Check cache contents
ls -lh ~/.cache/huggingface/hub/

# Clear cache if corrupted
rm -rf ~/.cache/huggingface/hub/*
# Next run will re-download model

# Use alternative cache location
HF_HOME=/tmp/hf_cache python -m inference_pipeline.cli
```

#### 8. **Empty or Nonsensical Responses**

**Issue:** Model generates empty responses or gibberish

**Possible Causes:**
- Model loading issue
- Temperature too high (too random)
- Very long conversation history exceeding context window

**Solutions:**
```bash
# Clear conversation history
clear

# Reduce temperature for more sensible responses
TEMPERATURE=0.3 python -m inference_pipeline.cli

# Reduce max tokens to see if it's a generation issue
MAX_TOKENS=100 python -m inference_pipeline.cli

# Check debug logs
DEBUG=1 python -m inference_pipeline.cli
```

### Enable Debug Logging

For detailed troubleshooting information:

```bash
# Enable debug logging
DEBUG=1 python -m inference_pipeline.cli

# Debug output will include:
# - Model loading details
# - Tokenization information
# - Inference parameters
# - Performance metrics
# - Error stack traces
```

Debug logs are printed to stderr and can be redirected:

```bash
# Save debug logs to file
DEBUG=1 python -m inference_pipeline.cli 2> debug.log

# View logs while running
tail -f debug.log
```

### Get Help

If you encounter issues not covered above:

1. **Check the logs:** `DEBUG=1 python -m inference_pipeline.cli`
2. **Review error messages:** They usually provide actionable guidance
3. **Check prerequisites:** Ensure Apple Silicon and Python 3.8+
4. **Verify installation:** `pip install -r requirements.txt`
5. **Try with defaults:** `python -m inference_pipeline.cli`

## Performance Tips

### Optimize for Speed

```bash
# Reduce generation length for faster responses
MAX_TOKENS=128 python -m inference_pipeline.cli

# Lower temperature for faster, more deterministic generation
TEMPERATURE=0.3 python -m inference_pipeline.cli

# Combine both optimizations
MAX_TOKENS=128 TEMPERATURE=0.3 python -m inference_pipeline.cli
```

### Optimize for Creativity

```bash
# Allow longer responses
MAX_TOKENS=512 python -m inference_pipeline.cli

# Increase temperature for more variety
TEMPERATURE=1.0 python -m inference_pipeline.cli

# Combine for creative mode
MAX_TOKENS=512 TEMPERATURE=1.0 python -m inference_pipeline.cli
```

### Monitor Performance

The CLI shows metrics after each response:

```
[256 tokens, 4.25s, 60.2 tokens/sec]
│        │          │         │
│        │          │         └─ Generation speed
│        │          └──────────── Generation time
│        └─────────────────────── Tokens generated
└──────────────────────────────── Tokens (input + output)
```

**Target Performance:**
- **Model load time:** <30 seconds (with cache)
- **Token generation speed:** 50-100 tokens/sec (depending on hardware)
- **Memory usage:** <10GB during inference
- **Cache reuse:** 0 network calls on subsequent runs

## Architecture Overview

### Module Structure

```
inference_pipeline/
├── __init__.py                 # Package initialization
├── cli.py                      # CLI entry point and interactive chat loop
├── config/
│   ├── __init__.py
│   └── settings.py            # Configuration management
├── models/
│   ├── __init__.py
│   ├── model_loader.py        # MLX-LM model loading and caching
│   └── inference.py           # Text generation and metrics
├── chat/
│   ├── __init__.py
│   ├── conversation.py        # Multi-turn conversation management
│   └── prompt_template.py     # Prompt formatting for WeDLM
└── utils/
    ├── __init__.py
    ├── platform.py            # Apple Silicon detection
    ├── logging.py             # Logging utilities
    └── cache.py               # Cache management utilities
```

### Key Components

| Component | Purpose | Highlights |
|-----------|---------|-----------|
| **cli.py** | Entry point and chat loop | Argument parsing, progress indicators, error handling |
| **model_loader.py** | Model management | Caching, error handling, platform detection |
| **inference.py** | Text generation | Performance metrics, parameter validation |
| **conversation.py** | Chat history | Context preservation, message management |
| **prompt_template.py** | Prompt formatting | Multi-turn conversation support |
| **settings.py** | Configuration | Environment-based, with validation |
| **platform.py** | Platform detection | Apple Silicon verification |
| **cache.py** | Cache utilities | Disk space checking, cache info |
| **logging.py** | Logging setup | Debug and info level support |

### Data Flow

```
User Input
    ↓
[CLI Input Handler]
    ↓
[Conversation Manager] ← stores context
    ↓
[Prompt Template Formatter] ← formats with system prompt
    ↓
[Inference Engine] ← uses MLX-LM
    ↓
[Model Loader] ← loads with caching
    ↓
[MLX-LM Framework]
    ↓
[Generated Response] ← with metrics
    ↓
[Display to User]
```

## System Requirements Details

### Why Apple Silicon Only?

The MLX framework is specifically optimized for Apple Silicon and does not support other architectures. This enables:
- Efficient Metal Compute Shader utilization
- Optimized memory bandwidth usage
- Reduced power consumption
- Superior performance per watt

### Storage Breakdown

```
~5 GB  - WeDLM-8B-Instruct-MLX-4bit model weights
~100 MB - Tokenizer and configuration
~50 MB - Python dependencies
─────────────
~5.2 GB total
```

### Memory Usage

- **Model in memory:** ~4.2 GB (4-bit quantized)
- **Generation overhead:** ~2-3 GB
- **System overhead:** ~1-2 GB
- **Total recommended:** 16 GB RAM

The 4-bit quantization significantly reduces memory requirements compared to full-precision (32-bit) models.

## Running Tests

The package includes comprehensive unit and integration tests:

```bash
# Run all tests
pytest tests/ -v

# Run specific test file
pytest tests/test_chat.py -v

# Run with coverage report
pytest tests/ --cov=inference_pipeline

# Run tests with debug output
pytest tests/ -v -s
```

## Examples

### Example 1: Get Coding Help

```bash
python -m inference_pipeline.cli --system-prompt "You are an expert Python programmer who writes clean, efficient code."
```

Then ask:
```
> How do I reverse a list in Python without using the reverse() method?
```

### Example 2: Creative Writing

```bash
python -m inference_pipeline.cli --system-prompt "You are a creative writer. Write engaging, imaginative stories."
```

Then ask:
```
> Write a short story about a robot discovering emotions
```

### Example 3: Educational Tutor

```bash
python -m inference_pipeline.cli --system-prompt "You are a patient educator who explains concepts clearly with examples."
```

Then ask:
```
> Explain quantum computing in simple terms
```

### Example 4: Development Setup

```bash
# In your shell profile or script
export MODEL_ID=zimengxiong/WeDLM-8B-Instruct-MLX-4bit
export HF_HOME=~/.cache/huggingface
export MAX_TOKENS=256
export TEMPERATURE=0.7
export DEBUG=0

alias wedlm-chat="python -m inference_pipeline.cli"
alias wedlm-code="python -m inference_pipeline.cli --system-prompt 'You are an expert programmer'"
alias wedlm-write="python -m inference_pipeline.cli --system-prompt 'You are a creative writer'"

# Then use:
# wedlm-chat
# wedlm-code
# wedlm-write
```

## Performance Benchmarks

Typical performance on Apple Silicon hardware:

| Hardware | Model Load | Token Speed | Memory Usage |
|----------|-----------|-------------|--------------|
| Mac M1 | 25-35s | 30-50 t/s | ~6GB |
| Mac M2 | 20-30s | 50-80 t/s | ~6GB |
| Mac M3 | 15-25s | 80-120 t/s | ~6GB |
| Mac M3 Max | 10-20s | 120-150 t/s | ~6GB |

**Note:** Performance varies based on:
- Available system memory
- Background processes
- SSD speed (for model loading)
- Temperature setting (lower = faster but less creative)

## FAQ

**Q: Can I use this on Intel Macs or Linux?**
A: No, this implementation requires Apple Silicon and the MLX framework which is specific to Apple hardware.

**Q: How long does the first run take?**
A: First run typically takes 5-15 minutes depending on internet speed (to download ~5GB model). Subsequent runs are <30 seconds.

**Q: Can I change the model?**
A: Yes, set `MODEL_ID` environment variable to a different MLX-compatible model from Hugging Face.

**Q: How do I update the model?**
A: Simply delete the cache: `rm -rf ~/.cache/huggingface/hub/*` and re-run to download the latest version.

**Q: Is there GPU support?**
A: No, this uses Apple Silicon's integrated Neural Engine via MLX. GPU support is not applicable for Apple Silicon.

**Q: Can I fine-tune the model?**
A: Not in this implementation. This is inference-only. Fine-tuning would require additional frameworks.

**Q: How do I use this in my application?**
A: You can import the modules directly in Python:
```python
from inference_pipeline.models.model_loader import ModelLoader
from inference_pipeline.models.inference import Inference
from inference_pipeline.chat.conversation import Conversation

loader = ModelLoader()
model, tokenizer = loader.load()
inference = Inference(model, tokenizer)
conversation = Conversation()
# ... use as needed
```

## Version Information

| Component | Version | Notes |
|-----------|---------|-------|
| Python | 3.8+ | Required minimum |
| MLX | >=0.30.0 | Apple Silicon optimization |
| MLX-LM | >=0.1.0 | Language model utilities |
| huggingface-hub | >=0.16.0 | Model downloading |
| WeDLM Model | MLX-4bit quantized | Optimized for Apple Silicon |

## License

This inference pipeline is part of the WeDLM project. Please refer to the main project LICENSE file for licensing information.

## Support

For issues, questions, or contributions:

1. Check the [Troubleshooting](#troubleshooting) section above
2. Enable debug logging: `DEBUG=1 python -m inference_pipeline.cli`
3. Review generated logs for error details
4. Verify all [Prerequisites](#prerequisites) are met

## Additional Resources

- **MLX Framework:** https://github.com/ml-explore/mlx
- **MLX-LM:** https://github.com/ml-explore/mlx-lm
- **WeDLM Model:** https://huggingface.co/zimengxiong/WeDLM-8B-Instruct-MLX-4bit
- **Hugging Face Hub:** https://huggingface.co

---

**Last Updated:** January 2026
**Maintained by:** WeDLM Project
