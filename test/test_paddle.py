from paddleocr import PaddleOCR
import os

# Initialize PaddleOCR
# use_angle_cls=True enables angle classification (useful if text is rotated)
# lang='en' for English. You can use 'ch' for Chinese/English mixed.
ocr = PaddleOCR(use_angle_cls=True, lang='en') 

img_path = '823691251133809-1.jpg'

if not os.path.exists(img_path):
    print(f"Error: Image {img_path} not found.")
else:
    # For newer versions of PaddleOCR/PaddleX where the API might have changed slightly or 
    # 'cls' is implied or passed differently. The error suggests 'cls' is not a valid arg for predict()
    # which ocr() calls. Let's try removing cls=True from the call since we already set 
    # use_angle_cls=True in initialization.
    result = ocr.ocr(img_path)

    # Print raw result
    print("Raw Result:", result)

    print("\n--- Recognized Text ---")
    # The output structure seems to be a list containing a dictionary with 'rec_texts' and 'rec_scores'
    # keys based on the log output.
    # Structure: [{'rec_texts': ['text1', 'text2', ...], 'rec_scores': [0.99, 0.98, ...], ...}]
    
    if isinstance(result, list) and len(result) > 0 and isinstance(result[0], dict):
        data = result[0]
        if 'rec_texts' in data and 'rec_scores' in data:
            rec_texts = data['rec_texts']
            rec_scores = data['rec_scores']
            
            for text, score in zip(rec_texts, rec_scores):
                print(f"Text: {text} (Conf: {score:.2f})")
        else:
            print("Unexpected dictionary keys:", data.keys())

    # Fallback for the older list-of-lists structure
    elif not result or result[0] is None:
         print("No text detected.")
    else:
         # Iterate through the result. If result[0] is a list of lines, we iterate that.
         # If result is just a list of lines (single image), we might iterate result directly.
         # Based on typical output: result = [ [line1, line2, ...] ] for one image.
         
         lines = result[0] 
         if isinstance(lines, list):
             for line in lines:
                 # line structure: [ [[x1,y1],[x2,y2],[x3,y3],[x4,y4]], ('text', 0.99) ]
                 if len(line) >= 2 and isinstance(line[1], (list, tuple)):
                     text_info = line[1]
                     text = text_info[0]
                     confidence = text_info[1]
                     print(f"Text: {text} (Conf: {confidence:.2f})")
                 else:
                     print(f"Unexpected line format: {line}")
         else:
             print(f"Unexpected result format: {result}")
