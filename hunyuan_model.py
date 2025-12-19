import os
import time
import torch
import gc
from PIL import Image
from transformers import AutoProcessor, AutoConfig, AutoModelForVision2Seq, HunYuanVLForConditionalGeneration

def measure_vram():
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / 1024**2 # MB
    return 0

def reset_vram():
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()
    gc.collect()

class HunyuanEvaluator:
    def __init__(self):
        self.name = "HunyuanOCR"
        self.processor = None
        self.model = None
        # Use remote path or local if available
        self.model_path = os.environ.get("MODEL_PATH", "tencent/HunyuanOCR")
        
        # Log path for debugging
        print(f"Initial model path: {self.model_path}")
        
        # Check if local path exists (hardcoded fallback check for local dev)
        local_path = "/home/lai/unilm/1/hunyuan_ocr_model"
        if self.model_path == "tencent/HunyuanOCR" and os.path.exists(local_path):
             if os.path.exists(os.path.join(local_path, "config.json")):
                 self.model_path = local_path
                 print(f"Fallback to local path: {self.model_path}")

    def clean_repeated_substrings(self, text):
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

    def resize_image(self, image, max_pixels=1000000):
        width, height = image.size
        num_pixels = width * height
        if num_pixels > max_pixels:
            scale_factor = (max_pixels / num_pixels) ** 0.5
            new_width = int(width * scale_factor)
            new_height = int(height * scale_factor)
            print(f"Resizing image from {image.size} to ({new_width}, {new_height}) to save memory.")
            image = image.resize((new_width, new_height), Image.Resampling.LANCZOS)
        return image

    def load(self):
        print(f"Loading Hunyuan model from {self.model_path}...")
        try:
            self.processor = AutoProcessor.from_pretrained(self.model_path, trust_remote_code=True)
            
            # Use 'sdpa' for better performance if flash-attn is not installed
            # 'sdpa' is PyTorch's built-in optimized attention (includes FlashAttention kernels)
            self.model = HunYuanVLForConditionalGeneration.from_pretrained(
                self.model_path,
                trust_remote_code=True,
                torch_dtype=torch.bfloat16,
                attn_implementation="sdpa"
            )
            if torch.cuda.is_available():
                self.model.to('cuda')
            
            # Optional: compile the model for faster inference
            # try:
            #     print("Compiling model...")
            #     self.model = torch.compile(self.model)
            #     print("Model compiled.")
            # except Exception as e:
            #     print(f"Model compilation failed: {e}")

            print("Hunyuan model loaded successfully.")
                
        except Exception as e:
            print(f"Error loading Hunyuan: {e}")
            # Try fallback
            try:
                self.processor = AutoProcessor.from_pretrained(self.model_path, trust_remote_code=True, use_fast=False)
                self.model = HunYuanVLForConditionalGeneration.from_pretrained(
                    self.model_path,
                    trust_remote_code=True,
                    torch_dtype=torch.bfloat16,
                    attn_implementation="sdpa"
                )
                if torch.cuda.is_available():
                    self.model.to('cuda')
                print("Hunyuan model loaded successfully (fallback).")
            except Exception as e2:
                print(f"Failed to load model: {e2}")
                self.model = None 

    def predict(self, image_input):
        if self.model is None:
             return {
                'text': "Error: Model not loaded",
                'time': 0,
                'vram': 0
            }

        start_time = time.time()
        # Only reset VRAM if absolutely necessary, it's very slow
        # reset_vram() 
        
        try:
            if isinstance(image_input, str):
                image = Image.open(image_input).convert("RGB")
            else:
                image = image_input.convert("RGB")

            image = self.resize_image(image)
            prompt = "检测并识别图片中的文字，将文本坐标格式化输出。"
            
            messages = [
                {"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}
            ]
            
            if hasattr(self.processor, "apply_chat_template"):
                text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            else:
                text = f"<image>\n{prompt}"
                
            inputs = self.processor(text=[text], images=image, padding=True, return_tensors="pt")
            inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                # For CET-4/6 essays, 2048 tokens are sufficient to cover text and coordinates, 
                # while preventing excessive latency from potential runaway generation.
                generated_ids = self.model.generate(**inputs, max_new_tokens=2048, do_sample=False, use_cache=True)
                
            generated_ids_trimmed = [
                out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs["input_ids"], generated_ids)
            ]
            output_text = self.processor.batch_decode(
                generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )[0]
            
            cleaned_text = self.clean_repeated_substrings(output_text)
            
            end_time = time.time()
            vram = measure_vram()
            
            return {
                'text': cleaned_text,
                'time': end_time - start_time,
                'vram': vram
            }
        except Exception as e:
            import traceback
            traceback.print_exc()
            return {
                'text': f"Error during prediction: {e}",
                'time': 0,
                'vram': 0
            }
