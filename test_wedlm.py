"""
WeDLM Test Script
Test basic functionality of WeDLM
"""

import torch
from wedlm import LLM, SamplingParams
from transformers import AutoTokenizer

print("=" * 80)
print("WeDLM Test Script")
print("=" * 80)
print()

# Check CUDA availability
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA device: {torch.cuda.get_device_name(0)}")
    print(f"CUDA memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
print()

# Model name
model_name = "tencent/WeDLM-8B-Instruct"
print(f"Loading model: {model_name}")
print()

try:
    # Load tokenizer
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    print("[OK] Tokenizer loaded")
    print()

    # Load model
    print("Loading WeDLM model...")
    llm = LLM(
        model=model_name,
        gpu_memory_utilization=0.85,
        max_model_len=2048,
        enforce_eager=True
    )
    print("[OK] Model loaded")
    print()

    # Test prompt
    prompt = "Fibonacci dizisinin 10. elemanı nedir?"
    print(f"Test prompt: {prompt}")
    print()

    # Format as chat
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    # Generate
    print("Generating response...")
    sampling_params = SamplingParams(
        temperature=0.2,
        max_tokens=256,
        top_p=0.9
    )

    outputs = llm.generate([text], sampling_params)

    print()
    print("=" * 80)
    print("RESPONSE:")
    print("=" * 80)
    print(outputs[0]["text"])
    print()
    print("=" * 80)
    print("[OK] Test completed successfully!")
    print("=" * 80)

except Exception as e:
    print(f"[ERROR] {e}")
    import traceback
    traceback.print_exc()
