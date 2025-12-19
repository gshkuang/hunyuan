import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from PIL import Image
import os

def test_moondream():
    model_id = "ModularityAI/Moondream-ocr-enhanced"
    image_path = "823691251133809-1.jpg"
    
    if not os.path.exists(image_path):
        # Try to find an image in the current directory if the specific one doesn't exist
        files = [f for f in os.listdir('.') if f.endswith('.jpg') or f.endswith('.png')]
        if files:
            image_path = files[0]
        else:
            print("No image found to test.")
            return

    print(f"Testing model: {model_id}")
    print(f"Using image: {image_path}")

    try:
        if torch.cuda.is_available():
            device = "cuda"
        else:
            device = "cpu"
        print(f"Device: {device}")

        # Load model and tokenizer
        # Moondream usually requires trust_remote_code=True
        model = AutoModelForCausalLM.from_pretrained(
            model_id, 
            trust_remote_code=True,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32
        ).to(device)
        
        tokenizer = AutoTokenizer.from_pretrained(model_id)

        image = Image.open(image_path)
        
        # Check available methods
        if hasattr(model, 'encode_image') and hasattr(model, 'answer_question'):
            print("Using encode_image and answer_question...")
            enc_image = model.encode_image(image)
            prompt = "Transcribe the text in the image."
            answer = model.answer_question(enc_image, prompt, tokenizer)
            print("Answer:", answer)
            
        elif hasattr(model, 'query'):
            print("Using query method...")
            prompt = "Transcribe the text in the image."
            answer = model.query(image, prompt)["answer"]
            print("Answer:", answer)
            
        else:
            print("Unknown model interface. Checking dir(model):", dir(model))
            # Fallback to standard generation if possible (might need specific formatting)
            
    except Exception as e:
        print(f"An error occurred: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_moondream()
