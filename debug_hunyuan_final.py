import os
import torch
from transformers import AutoProcessor, AutoModelForVision2Seq, AutoModel, AutoConfig

model_path = "tencent/HunyuanOCR"
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

print(f"CUDA available: {torch.cuda.is_available()}")

try:
    print("Attempting to load AutoModelForVision2Seq without device_map...")
    model = AutoModelForVision2Seq.from_pretrained(
        model_path,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        attn_implementation="eager"
    )
    print("Success loading AutoModelForVision2Seq")
    if torch.cuda.is_available():
        print("Moving to CUDA...")
        model.to('cuda')
        print("Moved to CUDA successfully")
        
    # Try prediction
    print("Attempting prediction...")
    from PIL import Image
    image_path = "/home/lai/unilm/1/823691251133809-1.jpg"
    image = Image.open(image_path).convert("RGB")
    
    # Load processor if not already loaded (it wasn't in previous snippet)
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    
    prompt = "检测并识别图片中的文字，将文本坐标格式化输出。"
    messages = [
        {"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}
    ]
    
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=image, padding=True, return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    
    with torch.no_grad():
        generated_ids = model.generate(**inputs, max_new_tokens=100, do_sample=False)
        
    generated_ids_trimmed = [
        out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs["input_ids"], generated_ids)
    ]
    output_text = processor.batch_decode(
        generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0]
    
    print(f"Prediction success. Output: {output_text[:100]}...")

except Exception as e:
    import traceback
    traceback.print_exc()
    print(f"Failed AutoModelForVision2Seq: {e}")

try:
    print("Attempting to load AutoModel without device_map...")
    model = AutoModel.from_pretrained(
        model_path,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16
    )
    print("Success loading AutoModel")
except Exception as e:
    print(f"Failed AutoModel: {e}")
