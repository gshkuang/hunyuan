
import os
import time
import torch
import numpy as np
from PIL import Image
import tesserocr
import difflib
from paddleocr import PaddleOCR
from transformers import TrOCRProcessor, VisionEncoderDecoderModel, AutoProcessor, AutoModel, AutoModelForVision2Seq, HunYuanVLForConditionalGeneration
import gc
import glob
import pandas as pd

# Set environment variables
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ['TESSDATA_PREFIX'] = '/usr/share/tesseract-ocr/4.00/'

# Images to evaluate
IMAGE_DIR = '/home/lai/unilm/1'

def get_image_paths():
    paths = glob.glob(os.path.join(IMAGE_DIR, "*.jpg"))
    if not paths:
        print(f"Warning: No jpg images found in {IMAGE_DIR}")
    return sorted(paths)

def measure_vram():
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / 1024**2 # MB
    return 0

def reset_vram():
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()
    gc.collect()

class BaseEvaluator:
    def __init__(self, name):
        self.name = name
    
    def load(self):
        pass
    
    def predict(self, image_path):
        pass
    
    def release(self):
        pass

class TesseractEvaluator(BaseEvaluator):
    def __init__(self):
        super().__init__("Tessarocr")

    def load(self):
        # No pre-load needed for simple image_to_text, or we can check languages
        pass

    def predict(self, image_path):
        start_time = time.time()
        reset_vram()
        
        try:
            # Use PyTessBaseAPI with explicit path
            with tesserocr.PyTessBaseAPI(path='/usr/share/tesseract-ocr/4.00/tessdata') as api:
                api.SetImageFile(image_path)
                text = api.GetUTF8Text()
        except Exception as e:
            return {'text': f"Error: {e}", 'time': 0, 'vram': 0}
            
        end_time = time.time()
        vram = measure_vram() 
        return {
            'text': text.strip(),
            'time': end_time - start_time,
            'vram': vram
        }
        
    def release(self):
        pass

class PaddleEvaluator(BaseEvaluator):
    def __init__(self):
        super().__init__("PaddleOCR")
        self.ocr = None

    def load(self):
        # Initialize PaddleOCR
        # Removed show_log=False as it caused errors
        self.ocr = PaddleOCR(use_angle_cls=True, lang='en')

    def predict(self, image_path):
        start_time = time.time()
        reset_vram() 
        
        # Removed cls=True as it might also cause issues if not supported in predict, 
        # but usually it is. The error was in init.
        # However, test_paddle.py calls ocr.ocr(img_path).
        # ocr.ocr() default cls is use_angle_cls from init?
        # Let's use ocr.ocr(image_path) as typical.
        result = self.ocr.ocr(image_path)
        
        texts = []
        # Check result structure (list of lists vs OCRResult object)
        if result and len(result) > 0:
            res0 = result[0]
            if isinstance(res0, list):
                # Old format: [[box, (text, score)], ...]
                for line in res0:
                    texts.append(line[1][0])
            elif hasattr(res0, 'keys') and 'rec_texts' in res0:
                # New format: OCRResult object with 'rec_texts'
                texts = res0['rec_texts']
            else:
                 # Fallback or unknown
                 texts = [str(res0)]
        
        full_text = "\n".join(texts)
        
        end_time = time.time()
        vram = measure_vram() 
        
        return {
            'text': full_text,
            'time': end_time - start_time,
            'vram': vram 
        }

class PipelineEvaluator(BaseEvaluator):
    def __init__(self):
        super().__init__("Pipeline (Paddle+TrOCR)")
        self.paddle_det = None
        self.processor = None
        self.model = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def load(self):
        print("Loading Pipeline models...")
        # Removed show_log=False
        self.paddle_det = PaddleOCR(use_angle_cls=True, lang='en')
        self.processor = TrOCRProcessor.from_pretrained('microsoft/trocr-base-handwritten')
        self.model = VisionEncoderDecoderModel.from_pretrained('microsoft/trocr-base-handwritten')
        self.model.to(self.device)

    def predict(self, image_path):
        start_time = time.time()
        reset_vram()
        
        original_image = Image.open(image_path).convert("RGB")
        
        # 1. Detection only
        try:
            # Use default ocr (det+rec) and extract boxes, as rec=False might fail or return different format
            result = self.paddle_det.ocr(image_path)
        except Exception as e:
             return {'text': f"Error in detection: {e}", 'time': 0, 'vram': 0}
        
        boxes = []
        if result and len(result) > 0:
             res0 = result[0]
             if isinstance(res0, list):
                 # Old format: [[box, ...], ...]
                 boxes = [line[0] for line in res0]
             elif hasattr(res0, 'keys') and 'dt_polys' in res0:
                 # New format: OCRResult object with 'dt_polys'
                 boxes = res0['dt_polys']
        
        if not boxes:
            return {'text': "", 'time': time.time() - start_time, 'vram': measure_vram()}

        # Sort boxes top to bottom
        # boxes = sorted(boxes, key=lambda b: b[0][1]) # Simple sort
        
        full_text = []
        
        for box in boxes:
            try:
                np_box = np.array(box).astype(int)
            except Exception as e:
                print(f"Error converting box {box}: {e}")
                continue

            x_min = max(0, np.min(np_box[:, 0]) - 2)
            x_max = min(original_image.width, np.max(np_box[:, 0]) + 2)
            y_min = max(0, np.min(np_box[:, 1]) - 2)
            y_max = min(original_image.height, np.max(np_box[:, 1]) + 2)
            
            cropped_image = original_image.crop((x_min, y_min, x_max, y_max))
            
            pixel_values = self.processor(images=cropped_image, return_tensors="pt").pixel_values.to(self.device)
            with torch.no_grad():
                generated_ids = self.model.generate(pixel_values)
            generated_text = self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
            full_text.append(generated_text)
            
        end_time = time.time()
        vram = measure_vram()
        
        return {
            'text': "\n".join(full_text),
            'time': end_time - start_time,
            'vram': vram
        }

class HunyuanEvaluator(BaseEvaluator):
    def __init__(self):
        super().__init__("HunyuanOCR")
        self.processor = None
        self.model = None
        # Use remote path because local might be incomplete (missing python code)
        self.model_path = "tencent/HunyuanOCR"
        # self.model_path = "/home/lai/unilm/1/hunyuan_ocr_model"
        # if not os.path.exists(self.model_path):
        #    self.model_path = "tencent/HunyuanOCR"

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

    def resize_image(self, image, max_pixels=2000000):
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
            from transformers import AutoConfig, AutoModelForVision2Seq
            
            # Load config first to be safe
            config = AutoConfig.from_pretrained(self.model_path, trust_remote_code=True)
            
            self.processor = AutoProcessor.from_pretrained(self.model_path, trust_remote_code=True)
            
            # Try AutoModelForVision2Seq without device_map="auto" to avoid accelerate dependency
            self.model = HunYuanVLForConditionalGeneration.from_pretrained(
                self.model_path,
                trust_remote_code=True,
                torch_dtype=torch.bfloat16,
                attn_implementation="eager"
            )
            if torch.cuda.is_available():
                self.model.to('cuda')
                
        except Exception as e:
            print(f"Error loading Hunyuan: {e}")
            # Try fallback to AutoModel just in case, or use_fast=False
            try:
                self.processor = AutoProcessor.from_pretrained(self.model_path, trust_remote_code=True, use_fast=False)
                self.model = HunYuanVLForConditionalGeneration.from_pretrained(
                    self.model_path,
                    trust_remote_code=True,
                    torch_dtype=torch.bfloat16,
                    attn_implementation="eager"
                )
                if torch.cuda.is_available():
                    self.model.to('cuda')
            except Exception as e2:
                print(f"Failed to load model: {e2}")
                self.model = None # Ensure it is None

    def predict(self, image_path):
        if self.model is None:
             return {
                'text': "Error: Model not loaded",
                'time': 0,
                'vram': 0
            }

        start_time = time.time()
        reset_vram()
        
        try:
            image = Image.open(image_path).convert("RGB")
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
                generated_ids = self.model.generate(**inputs, max_new_tokens=4096, do_sample=False)
                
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
            return {
                'text': f"Error during prediction: {e}",
                'time': 0,
                'vram': 0
            }

def generate_comparison_report(df):
    print("\nGenerating Comparison Report...")
    
    # Filter for relevant models
    models = ['PaddleOCR', 'HunyuanOCR']
    df_filtered = df[df['Model'].isin(models)]
    
    current_models = df_filtered['Model'].unique()
    if len(current_models) < 2:
        print(f"Not enough models to compare. Found: {current_models}")
        return

    images = df_filtered['Image'].unique()
    
    total_images = len(images)
    same_count = 0
    diff_count = 0
    
    report_lines = ["# PaddleOCR vs HunyuanOCR Comparison", "", "## Statistics", ""]
    
    details_lines = ["## Detailed Comparison", ""]
    
    for img in images:
        img_df = df_filtered[df_filtered['Image'] == img]
        
        try:
            paddle_row = img_df[img_df['Model'] == 'PaddleOCR']
            hunyuan_row = img_df[img_df['Model'] == 'HunyuanOCR']
            
            if paddle_row.empty or hunyuan_row.empty:
                continue

            paddle_text = paddle_row['Result'].values[0]
            hunyuan_text = hunyuan_row['Result'].values[0]
        except Exception as e:
            print(f"Error comparing {img}: {e}")
            continue
            
        # Normalize newlines for comparison
        p_text_norm = paddle_text.replace('\r\n', '\n').strip()
        h_text_norm = hunyuan_text.replace('\r\n', '\n').strip()
        
        if p_text_norm == h_text_norm:
            same_count += 1
        else:
            diff_count += 1
            details_lines.append(f"### Image: {img}")
            details_lines.append("**Status:** Different")
            
            # Diff
            diff = difflib.ndiff(p_text_norm.splitlines(keepends=True), h_text_norm.splitlines(keepends=True))
            diff_text = "".join(diff)
            
            details_lines.append("```diff")
            details_lines.append(diff_text)
            details_lines.append("```")
            details_lines.append("")
            
            details_lines.append("#### PaddleOCR Output:")
            details_lines.append("```")
            details_lines.append(p_text_norm)
            details_lines.append("```")
            details_lines.append("#### HunyuanOCR Output:")
            details_lines.append("```")
            details_lines.append(h_text_norm)
            details_lines.append("```")
            details_lines.append("---")

    ratio = same_count / total_images if total_images > 0 else 0
    report_lines.append(f"- **Total Images:** {total_images}")
    report_lines.append(f"- **Identical Results:** {same_count}")
    report_lines.append(f"- **Different Results:** {diff_count}")
    report_lines.append(f"- **Same Ratio:** {ratio:.2%}")
    report_lines.append("")
    
    report_lines.extend(details_lines)
    
    with open("comparison_report.md", "w") as f:
        f.write("\n".join(report_lines))
        
    print(f"Comparison report saved to comparison_report.md. Same: {same_count}, Diff: {diff_count}")

def main():
    image_paths = get_image_paths()
    if not image_paths:
        print("No images found.")
        return

    evaluators = [
        PaddleEvaluator(),
        HunyuanEvaluator()
    ]
    
    results = []

    for evaluator in evaluators:
        print(f"\nEvaluating {evaluator.name}...")
        try:
            evaluator.load()
            
            for img_path in image_paths:
                img_name = os.path.basename(img_path)
                print(f"  Processing {img_name}...")
                try:
                    res = evaluator.predict(img_path)
                    results.append({
                        'Model': evaluator.name,
                        'Image': img_name,
                        'Time (s)': round(res['time'], 2),
                        'VRAM (MB)': round(res['vram'], 2),
                        'Result': res['text']
                    })
                except Exception as e:
                    print(f"  Error processing {img_name}: {e}")
                    results.append({
                        'Model': evaluator.name,
                        'Image': img_name,
                        'Time (s)': -1,
                        'VRAM (MB)': -1,
                        'Result': f"Error: {e}"
                    })
            
            # Clean up to free memory for next model
            evaluator.release()
            if hasattr(evaluator, 'model'): del evaluator.model
            if hasattr(evaluator, 'processor'): del evaluator.processor
        except Exception as e:
            print(f"Failed to load or run {evaluator.name}: {e}")
            if hasattr(evaluator, 'model'): del evaluator.model
        
        reset_vram()
        
    # Generate Report
    df = pd.DataFrame(results)
    
    # Save raw results
    df.to_csv("evaluation_results.csv", index=False)
    
    # Create Markdown
    md_lines = ["# OCR Model Evaluation Report", "", "## Summary Table", ""]
    
    # Pivot for summary (Time and VRAM)
    summary_df = df.pivot(index='Image', columns='Model', values=['Time (s)', 'VRAM (MB)'])
    
    # Manual markdown table generation since tabulate might be missing
    # summary_df is multi-index columns.
    # Columns: (Time (s), HunyuanOCR), (Time (s), PaddleOCR), ...
    
    # Flatten columns
    cols = sorted(df['Model'].unique())
    header = "| Image | " + " | ".join([f"{c} Time" for c in cols]) + " | " + " | ".join([f"{c} VRAM" for c in cols]) + " |"
    separator = "|---" * (1 + 2 * len(cols)) + "|"
    
    md_lines.append(header)
    md_lines.append(separator)
    
    for img in df['Image'].unique():
        row_str = f"| {img} |"
        img_data = df[df['Image'] == img].set_index('Model')
        
        # Time
        for col in cols:
            val = img_data.loc[col, 'Time (s)'] if col in img_data.index else "N/A"
            row_str += f" {val} |"
            
        # VRAM
        for col in cols:
            val = img_data.loc[col, 'VRAM (MB)'] if col in img_data.index else "N/A"
            row_str += f" {val} |"
            
        md_lines.append(row_str)

    md_lines.append("\n## Detailed Results\n")
    
    for model in df['Model'].unique():
        md_lines.append(f"### {model}")
        model_data = df[df['Model'] == model]
        for _, row in model_data.iterrows():
            md_lines.append(f"**Image:** {row['Image']}")
            md_lines.append(f"- **Time:** {row['Time (s)']} s")
            md_lines.append(f"- **VRAM:** {row['VRAM (MB)']} MB")
            md_lines.append(f"- **Output:**\n```\n{row['Result']}\n```\n")
            
    with open("evaluation_report.md", "w") as f:
        f.write("\n".join(md_lines))
        
    print("\nEvaluation complete. Report saved to evaluation_report.md")
    
    # Generate Comparison Report
    generate_comparison_report(df)

if __name__ == "__main__":
    main()
