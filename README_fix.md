# HunyuanOCR Fix Instructions

The scripts `test_hunyuan.py` and `evaluate_all.py` have been updated to fix model loading errors and memory issues.

## Prerequisites

To run these scripts successfully, you need a specific version of `transformers` that supports `HunYuanVLForConditionalGeneration`.

Please run the following command in your environment (e.g., `conda activate base` if that's what you use):

```bash
pip install git+https://github.com/huggingface/transformers.git@82a06db
```

## Changes Made

1. **Model Loading**: Replaced `AutoModel` with `HunYuanVLForConditionalGeneration` to correctly load the HunYuanVL architecture.
2. **Memory Management**: Added image resizing logic to limit input images to ~2 million pixels (e.g., ~1400x1400), preventing `CUDA OutOfMemoryError` on large images.
3. **Configuration**: Added `attn_implementation="eager"` to resolve `KeyError: None` during generation.

## Running the Scripts

```bash
# Test single image
python test_hunyuan.py

# Evaluate all models
python evaluate_all.py
```
