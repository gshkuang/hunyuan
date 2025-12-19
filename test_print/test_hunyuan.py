import os
from transformers import AutoProcessor, HunYuanVLForConditionalGeneration
from PIL import Image
import torch
import sys

def clean_repeated_substrings(text):
    """Clean repeated substrings in text"""
    n = len(text)
    if n < 8000:
        return text
    for length in range(2, n // 10 + 1):
        candidate = text[-length:] 
        count = 0
        i = n - length
        
        while i >= 0 and text[i:i + length] == candidate:
            count += 1
            i -= length
        if count >= 10:
            return text[:n - length * (count - 1)]  
    return text

def resize_image(image, max_pixels=2000000):
    width, height = image.size
    num_pixels = width * height
    if num_pixels > max_pixels:
        scale_factor = (max_pixels / num_pixels) ** 0.5
        new_width = int(width * scale_factor)
        new_height = int(height * scale_factor)
        print(f"Resizing image from {image.size} to ({new_width}, {new_height}) to save memory.")
        image = image.resize((new_width, new_height), Image.Resampling.LANCZOS)
    return image

def main():
    model_name_or_path = "tencent/HunyuanOCR"
    img_dir = 'test/downloaded_images'
    
    print(f"Loading model: {model_name_or_path}...")
    try:
        processor = AutoProcessor.from_pretrained(model_name_or_path, trust_remote_code=True)
        model = HunYuanVLForConditionalGeneration.from_pretrained(
            model_name_or_path,
            trust_remote_code=True,
            attn_implementation="eager",
            torch_dtype=torch.bfloat16,
            device_map="auto"
        )
    except Exception as e:
        print(f"Error loading model: {e}")
        print("Attempting to load with use_fast=False for processor...")
        try:
            processor = AutoProcessor.from_pretrained(model_name_or_path, trust_remote_code=True, use_fast=False)
            model = HunYuanVLForConditionalGeneration.from_pretrained(
                model_name_or_path,
                trust_remote_code=True,
                attn_implementation="eager",
                torch_dtype=torch.bfloat16,
                device_map="auto"
            )
        except Exception as e2:
            print(f"Failed to load model: {e2}")
            return

    print("Model loaded.")
    
    for filename in os.listdir(img_dir):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.gif', '.bmp')):
            img_path = os.path.join(img_dir, filename)
            print(f"Processing image: {img_path}")
            image = Image.open(img_path).convert("RGB")
            image = resize_image(image)
            
            prompt = "检测并识别图片中的文字，将文本坐标格式化输出。"
            
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": prompt},
                    ],
                }
            ]
            
            # Check if processor has apply_chat_template
            if hasattr(processor, "apply_chat_template"):
                text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            else:
                # Fallback if no chat template
                text = f"<image>\n{prompt}"
                
            inputs = processor(
                text=[text],
            images=image,
            padding=True,
            return_tensors="pt",
        )
    
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        
        print("Generating...")
        with torch.no_grad():
            generated_ids = model.generate(**inputs, max_new_tokens=4096, do_sample=False)
            
        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs["input_ids"], generated_ids)
        ]
        
        output_text = processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]
        
        cleaned_text = clean_repeated_substrings(output_text)
        print(f"\n--- HunyuanOCR Result for {filename} ---")
        print(cleaned_text)
if __name__ == "__main__":
    main()