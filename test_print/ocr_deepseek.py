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
MODEL_NAME = "deepseek-ai/DeepSeek-OCR"
LOCAL_IMAGE_DIR = "/home/lai/unilm/test/downloaded_images"

def setup_model():
    print(f"Loading model: {MODEL_NAME}...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True, local_files_only=False)
        model = AutoModel.from_pretrained(
            MODEL_NAME,
            trust_remote_code=True,
            use_safetensors=True,
            local_files_only=False
        )
    except Exception as e:
        print(f"Error loading model or tokenizer: {e}")
        print("Please ensure you have a stable internet connection or the model is correctly cached locally.")
        exit(1)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.eval().to(device)
    if device == "cuda":
        model = model.to(torch.bfloat16) # 使用bfloat16可以节省显存
    print(f"Model loaded on {device}")
    return tokenizer, model, device

def get_local_images(directory):
    image_paths = []
    if not os.path.exists(directory):
        print(f"Error: Local image directory '{directory}' does not exist.")
        return []
    
    for filename in os.listdir(directory):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.gif', '.bmp')):
            image_paths.append(os.path.join(directory, filename))
    return image_paths

def ocr_image(image_path, tokenizer, model, device):
    try:
        image = Image.open(image_path).convert("RGB")
    except Exception as e:
        print(f"Error opening image {image_path}: {e}")
        return None, None, None

    # DeepSeek-OCR的prompt可以根据需求调整，例如：
    # "Free OCR." 或者 "<|grounding|>Convert the document to markdown. "
    # 注意：实际传递给模型的prompt会是 "<image>\n" + prompt内容
    prompt = "<image>\nFree OCR."
    
    # DeepSeek-OCR的infer方法直接接受image_file路径
    # 注意：这里假设model对象有infer方法，这是DeepSeek-OCR模型在HuggingFace上的示例用法
    # 如果实际模型没有直接的infer方法，可能需要手动处理图像输入和模型调用
    old_stdout = sys.stdout
    redirected_output = io.StringIO()
    sys.stdout = redirected_output
    
    start_time = time.time()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        memory_before = torch.cuda.memory_allocated()
    else:
        memory_before = 0

    try:
        with torch.no_grad():
            model.infer(
                tokenizer, 
                prompt=prompt, 
                image_file=image_path, # 直接传递图片路径
                output_path="/tmp/deepseek_ocr_output", # 提供一个临时路径以避免TypeError
                base_size=1024, 
                image_size=640, 
                crop_mode=True, 
                save_results=False, 
                test_compress=False
            )
        full_output = redirected_output.getvalue()
        
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            memory_after = torch.cuda.memory_allocated()
        else:
            memory_after = 0
        end_time = time.time()

        # Define the pattern to look for, which precedes the actual OCR text
        # This pattern is based on the last warning message observed in the previous run
        pattern = r"The attention layers in this model are transitioning from computing the RoPE embeddings internally through `position_ids` \(2D tensor with the indexes of the tokens\), to using externally computed `position_embeddings` \(Tuple of tensors, containing cos and sin\)\. In v4\.46 `position_ids` will be removed and `position_embeddings` will be mandatory\\n(.*)"
        
        match = re.search(pattern, full_output, re.DOTALL)
        if match:
            res = match.group(1).strip()
        else:
            res = full_output.strip() # Fallback to full output if pattern not found
            
    finally:
        sys.stdout = old_stdout
    
    inference_time = end_time - start_time
    gpu_memory_usage = (memory_after - memory_before) / (1024 ** 2) # MB

    if isinstance(res, str):
        return res, inference_time, gpu_memory_usage
    elif isinstance(res, dict) and 'text' in res: # 假设返回字典且包含'text'键
        return res['text'], inference_time, gpu_memory_usage
    else:
        print(f"Unexpected output format from model.infer: {res}")
        return str(res), inference_time, gpu_memory_usage

def main():
    tokenizer, model, device = setup_model()
    
    local_image_paths = get_local_images(LOCAL_IMAGE_DIR)
    
    if not local_image_paths:
        print(f"No images found in {LOCAL_IMAGE_DIR}. Please place images in this directory.")
        return

    print(f"Found {len(local_image_paths)} images in {LOCAL_IMAGE_DIR}.")
    for i, image_path in enumerate(local_image_paths):
        print(f"\n[{i+1}] Processing: {image_path}")
        text, inference_time, gpu_memory_usage = ocr_image(image_path, tokenizer, model, device)
        if text:
            print(f"Recognized Text: {text}")
            print(f"Inference Time: {inference_time:.2f} seconds")
            if torch.cuda.is_available():
                print(f"GPU Memory Used: {gpu_memory_usage:.2f} MB")
        else:
            print(f"Failed to recognize text from {image_path}")

if __name__ == "__main__":
    main()
