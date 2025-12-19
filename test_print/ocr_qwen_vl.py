import os
import torch
from PIL import Image
from transformers import AutoModel, AutoTokenizer
import io
import sys
import re
import time

# --- 依赖安装提示 ---
# 在运行此脚本之前，请确保已安装以下库：
# pip install torch transformers Pillow easydict
# pip install flash-attn --no-build-isolation (如果使用GPU加速且环境兼容)
# --------------------

# Set environment variables for proxy and HF mirror
# 请根据您的实际情况修改代理设置
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
# os.environ["https_proxy"] = "http://100.76.56.75:7897"
# os.environ["http_proxy"] = "http://100.76.56.75:7897"
# os.environ["all_proxy"] = "socks5://100.76.56.75:7897"

# Configuration
MODEL_NAME = "Qwen/Qwen3-VL-8B-Instruct"
LOCAL_IMAGE_DIR = "/home/lai/unilm/test/downloaded_images"

from transformers import Qwen3VLForConditionalGeneration, AutoProcessor

def setup_model():
    print(f"Loading model: {MODEL_NAME}...")
    try:
        processor = AutoProcessor.from_pretrained(MODEL_NAME, trust_remote_code=True, local_files_only=False)
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            MODEL_NAME,
            trust_remote_code=True,
            use_safetensors=True,
            local_files_only=False,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            device_map="auto"
        )
    except Exception as e:
        print(f"Error loading model or processor: {e}")
        print("Please ensure you have a stable internet connection or the model is correctly cached locally.")
        exit(1)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.eval()
    print(f"Model loaded on {device}")
    return processor, model, device

def get_local_images(directory):
    image_paths = []
    if not os.path.exists(directory):
        print(f"Error: Local image directory '{directory}' does not exist.")
        return []
    
    for filename in os.listdir(directory):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.gif', '.bmp')):
            image_paths.append(os.path.join(directory, filename))
    return image_paths

def ocr_image(image_path, processor, model, device):
    try:
        image = Image.open(image_path).convert("RGB")
    except Exception as e:
        print(f"Error opening image {image_path}: {e}")
        return None, None, None

    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "image": image,
                },
                {"type": "text", "text": "Generate the OCR result for this image."},
            ],
        }
    ]

    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt"
    )
    inputs = inputs.to(model.device)

    start_time = time.time()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        memory_before = torch.cuda.memory_allocated()
    else:
        memory_before = 0

    generated_ids = model.generate(**inputs, max_new_tokens=1024)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
        memory_after = torch.cuda.memory_allocated()
    else:
        memory_after = 0
    end_time = time.time()

    generated_ids_trimmed = [
        out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    output_text = processor.batch_decode(
        generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )
    
    inference_time = end_time - start_time
    gpu_memory_usage = (memory_after - memory_before) / (1024 ** 2) # MB

    return output_text[0] if output_text else "", inference_time, gpu_memory_usage

def main():
    processor, model, device = setup_model()
    
    local_image_paths = get_local_images(LOCAL_IMAGE_DIR)
    
    if not local_image_paths:
        print(f"No images found in {LOCAL_IMAGE_DIR}. Please place images in this directory.")
        return

    print(f"Found {len(local_image_paths)} images in {LOCAL_IMAGE_DIR}.")
    for i, image_path in enumerate(local_image_paths):
        print(f"\n[{i+1}] Processing: {image_path}")
        text, inference_time, gpu_memory_usage = ocr_image(image_path, processor, model, device)
        if text:
            print(f"Recognized Text: {text}")
            print(f"Inference Time: {inference_time:.2f} seconds")
            if torch.cuda.is_available():
                print(f"GPU Memory Used: {gpu_memory_usage:.2f} MB")
        else:
            print(f"Failed to recognize text from {image_path}")

if __name__ == "__main__":
    main()
