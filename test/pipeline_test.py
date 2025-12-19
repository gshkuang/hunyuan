import torch
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from paddleocr import PaddleOCR
from PIL import Image
import numpy as np
import os

def main():
    image_path = './823691251133809-1.jpg'
    
    if not os.path.exists(image_path):
        print(f"Error: Image {image_path} not found.")
        return

    print("Loading models...")
    # 1. Initialize PaddleOCR for Text Detection only
    # rec=False disables the recognition part
    # It seems the installed version of paddleocr is strict about arguments.
    # 'rec' might need to be passed during inference, not initialization, or we initialize normally
    # and just use the detection part.
    paddle_det = PaddleOCR(use_angle_cls=True, lang='en')

    # 2. Initialize TrOCR for Text Recognition
    processor = TrOCRProcessor.from_pretrained('microsoft/trocr-base-handwritten')
    model = VisionEncoderDecoderModel.from_pretrained('microsoft/trocr-base-handwritten')
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    print(f"TrOCR model loaded on {device}")

    # Load image
    original_image = Image.open(image_path).convert("RGB")
    
    print("Running Text Detection (PaddleOCR)...")
    # result is a list of lists. For one image, we look at result[0]
    # For newer versions, we might need to rely on the 'ocr' method returning dictionary or list
    # We pass rec=False to disable recognition during inference if supported, 
    # otherwise we ignore the text part of the result.
    # Note: 'ocr' method might not accept 'rec' in some versions, but 'predict' might?
    # Let's try calling ocr() without rec=False first, as it will just do both and we take boxes.
    # Or check if we can access the detector directly.
    # For simplicity, let's run full OCR and just take the boxes. It's a bit slower but safer API-wise.
    # Removing cls=True as it caused error in previous run
    result = paddle_det.ocr(image_path)
    
    # Handle PaddleOCR output format variations
    boxes = []
    if result and len(result) > 0:
        # Check if result[0] is the dictionary format we saw earlier
        if isinstance(result[0], dict):
             if 'dt_polys' in result[0]:
                 boxes = result[0]['dt_polys']
             elif 'rec_polys' in result[0]: # In previous log it was rec_polys
                 boxes = result[0]['rec_polys']
             elif 'rec_boxes' in result[0]:
                 boxes = result[0]['rec_boxes']
        elif isinstance(result[0], list):
             # Old format: [ [[box], [text, score]], ... ]
             # We need to extract just the boxes
             boxes = [line[0] for line in result[0]]
    
    if not boxes:
        print("No text detected.")
        return

    print(f"Detected {len(boxes)} text regions. Starting recognition...")

    # Sort boxes from top to bottom (and left to right for same lines)
    # PaddleOCR usually returns them sorted, but we can ensure it.
    # Box format: [[x1, y1], [x2, y2], [x3, y3], [x4, y4]]
    # We sort by the Y coordinate of the first point (top-left)
    # Actually, proper sorting requires handling slight y-variations for same line. 
    # For now, let's trust PaddleOCR's order or do a simple sort by Y.
    # boxes = sorted(boxes, key=lambda b: b[0][1]) 

    full_text = []

    for i, box in enumerate(boxes):
        # box is [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
        # We need to crop this region.
        # Since the box might be rotated, strictly we should warp.
        # But for simplicity, let's take the bounding rectangle first.
        
        np_box = np.array(box).astype(int)
        
        x_min = np.min(np_box[:, 0])
        x_max = np.max(np_box[:, 0])
        y_min = np.min(np_box[:, 1])
        y_max = np.max(np_box[:, 1])
        
        # Add a little padding if possible
        padding = 2
        x_min = max(0, x_min - padding)
        y_min = max(0, y_min - padding)
        x_max = min(original_image.width, x_max + padding)
        y_max = min(original_image.height, y_max + padding)

        # Crop
        cropped_image = original_image.crop((x_min, y_min, x_max, y_max))
        
        # Run TrOCR
        pixel_values = processor(images=cropped_image, return_tensors="pt").pixel_values.to(device)
        
        with torch.no_grad():
            generated_ids = model.generate(pixel_values)
            generated_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
            
        print(f"Line {i+1}: {generated_text}")
        full_text.append(generated_text)

    print("\n--- Final Merged Text ---")
    print("\n".join(full_text))

if __name__ == "__main__":
    main()
