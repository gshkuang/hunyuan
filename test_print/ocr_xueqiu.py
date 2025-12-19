import requests
from bs4 import BeautifulSoup
from PIL import Image
from transformers import AutoProcessor, AutoModelForVision2Seq
import torch
from io import BytesIO
import os

# Set environment variables for proxy and HF mirror
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["https_proxy"] = "http://100.76.56.75:7897"
os.environ["http_proxy"] = "http://100.76.56.75:7897"
os.environ["all_proxy"] = "socks5://100.76.56.75:7897"

# Configuration
MODEL_NAME = "tencent/HunyuanOCR"
LOCAL_IMAGE_DIR = "/home/lai/unilm/test/downloaded_images"

def setup_model():
    print(f"Loading model: {MODEL_NAME}...")
    processor = AutoProcessor.from_pretrained(MODEL_NAME, trust_remote_code=True)
    model = AutoModelForVision2Seq.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        attn_implementation="eager"
    )
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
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

def ocr_image(image, processor, model, device):
    # Preprocess image for HunyuanOCR to avoid CUDA out of memory
    max_dim = 1600
    width, height = image.size
    if max(width, height) > max_dim:
        if width > height:
            new_width = max_dim
            new_height = int(height * (max_dim / width))
        else:
            new_height = max_dim
            new_width = int(width * (max_dim / height))
        image = image.resize((new_width, new_height), Image.LANCZOS)
        print(f"Resized image to {new_width}x{new_height} for OCR.")

    prompt = "检测并识别图片中的文字。"
    
    messages = [
        {"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}
    ]
    
    if hasattr(processor, "apply_chat_template"):
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    else:
        text = f"<image>\n{prompt}"
        
    inputs = processor(text=[text], images=image, padding=True, return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    
    with torch.no_grad():
        generated_ids = model.generate(**inputs, max_new_tokens=4096, do_sample=False)
        
    generated_ids_trimmed = [
        out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs["input_ids"], generated_ids)
    ]
    output_text = processor.batch_decode(
        generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0]
    
    return output_text

def main():
    processor, model, device = setup_model()
    
    local_image_paths = get_local_images(LOCAL_IMAGE_DIR)
    
    if not local_image_paths:
        print(f"No images found in {LOCAL_IMAGE_DIR}. Please place images in this directory.")
        return

    print(f"Found {len(local_image_paths)} images in {LOCAL_IMAGE_DIR}.")
    for i, image_path in enumerate(local_image_paths):
        print(f"\n[{i+1}] Processing: {image_path}")
        try:
            image = Image.open(image_path).convert("RGB")
            width, height = image.size
            if width > 100 and height > 100:
                print(f"Image size: {width}x{height}")
                text = ocr_image(image, processor, model, device)
                print(f"Recognized Text: {text}")
            else:
                print(f"Skipping small image: {width}x{height}")
        except Exception as e:
            print(f"Error processing {image_path}: {e}")

if __name__ == "__main__":
    main()
