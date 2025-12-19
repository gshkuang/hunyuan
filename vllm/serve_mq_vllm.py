import os
import json
import base64
import pika
import io
import uuid
import time
import logging
import requests
from PIL import Image
import re

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Environment variables
RABBITMQ_HOST = os.environ.get('RABBITMQ_HOST', 'localhost')
RABBITMQ_PORT = int(os.environ.get('RABBITMQ_PORT', 5672))
RABBITMQ_USERNAME = os.environ.get('RABBITMQ_USERNAME', 'guest')
RABBITMQ_PASSWORD = os.environ.get('RABBITMQ_PASSWORD', 'guest')
INPUT_QUEUE = os.environ.get('INPUT_QUEUE', 'ocr_input')
OUTPUT_QUEUE = os.environ.get('OUTPUT_QUEUE', 'ocr_output')
VLLM_API_URL = os.environ.get('VLLM_API_URL', 'http://localhost:8000/v1/chat/completions')
MODEL_NAME = os.environ.get('MODEL_NAME', 'tencent/HunyuanOCR')

def transform_text(text):
    """
    Transforms text into the specific format: 
    - space between every character
    - '\tab' between words
    """
    words = text.split(' ')
    transformed_words = []
    for word in words:
        if word:
            transformed_words.append(' '.join(list(word)))
    return ' \\tab '.join(transformed_words)

def parse_hunyuan_output(text, width, height):
    """
    Parses Hunyuan output format: TEXT(x1,y1),(x2,y2)TEXT(x1,y1),(x2,y2)...
    into the requested structured format.
    """
    # Regex to find text followed by two coordinate pairs
    # Pattern: (text)(x1,y1),(x2,y2)
    pattern = r'(.*?)\((\d+),(\d+)\),\((\d+),(\d+)\)'
    matches = re.findall(pattern, text)
    
    result = []
    if not matches:
        # Fallback if no coordinates found
        logger.warning("No coordinates found in model output, using fallback.")
        result.append({
            "uuid": str(uuid.uuid4()),
            "text": [transform_text(text.strip())],
            "ref": "1",
            "order": 0,
            "conf": [0.99],
            "bbox": [0, 0, width, height]
        })
        return result

    for i, match in enumerate(matches):
        raw_text, x1, y1, x2, y2 = match
        raw_text = raw_text.strip()
        
        # If text is empty (e.g. coordinates at the very beginning), skip or handle
        if not raw_text and i == 0:
            continue
            
        result.append({
            "uuid": str(uuid.uuid4()),
            "text": [transform_text(raw_text)],
            "ref": "1",
            "order": i,
            "conf": [0.99], # Dummy confidence
            "bbox": [int(x1), int(y1), int(x2), int(y2)]
        })
        
    return result

def call_vllm_api(image_base64, prompt="检测并识别图片中的文字，将文本坐标格式化输出。"):
    headers = {
        "Content-Type": "application/json",
        "Authorization": "Bearer EMPTY"
    }
    
    data = {
        "model": MODEL_NAME,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{image_base64}"
                        }
                    },
                    {"type": "text", "text": prompt}
                ]
            }
        ],
        "max_tokens": 2048,
        "temperature": 0.0,
        "top_p": 0.95,
        "stream": False
    }
    
    try:
        response = requests.post(VLLM_API_URL, headers=headers, json=data, timeout=300)
        response.raise_for_status()
        result = response.json()
        return result['choices'][0]['message']['content']
    except Exception as e:
        logger.error(f"vLLM API call failed: {e}")
        raise

def process_message(ch, method, properties, body):
    logger.info("Received message")
    try:
        # Parse Input JSON
        message = json.loads(body)
        msg_id = message.get('id')
        image_base64 = message.get('imageBase64')
        
        if not image_base64:
            raise ValueError("No imageBase64 found in message")

        # Get image dimensions for fallback/bbox logic
        # Decode just to get size, or trust the model? 
        # We need size for the fallback bbox logic in parse_hunyuan_output
        image_data = base64.b64decode(image_base64)
        image = Image.open(io.BytesIO(image_data))
        width, height = image.size

        # Predict via vLLM
        logger.info(f"Processing image {msg_id} via vLLM...")
        raw_text = call_vllm_api(image_base64)
        
        # Format Output
        parsed_result = parse_hunyuan_output(raw_text, width, height)
        
        response_data = {
            "id": msg_id,
            "result": parsed_result
        }
        
        response = {
            "data": response_data,
            "code": 200,
            "msg": "success"
        }

        # Send Response
        target_queue = properties.reply_to if properties.reply_to else OUTPUT_QUEUE
        
        ch.basic_publish(
            exchange='',
            routing_key=target_queue,
            body=json.dumps(response, ensure_ascii=False),
            properties=pika.BasicProperties(
                correlation_id=properties.correlation_id
            )
        )
        logger.info(f"Sent response to {target_queue}")

    except Exception as e:
        logger.error(f"Error processing message: {e}")
        error_response = {
            "code": 500,
            "msg": str(e),
            "data": {}
        }
        if properties.reply_to:
             ch.basic_publish(
                exchange='',
                routing_key=properties.reply_to,
                body=json.dumps(error_response),
                properties=pika.BasicProperties(
                    correlation_id=properties.correlation_id
                )
            )

    finally:
        ch.basic_ack(delivery_tag=method.delivery_tag)

def main():
    credentials = pika.PlainCredentials(RABBITMQ_USERNAME, RABBITMQ_PASSWORD)
    parameters = pika.ConnectionParameters(
        host=RABBITMQ_HOST,
        port=RABBITMQ_PORT,
        credentials=credentials,
        heartbeat=600,
        blocked_connection_timeout=300
    )
    
    # Wait for vLLM to be ready?
    # In a container, we might want to wait, or let it fail and retry.
    
    while True:
        try:
            logger.info(f"Connecting to RabbitMQ at {RABBITMQ_HOST}:{RABBITMQ_PORT}...")
            connection = pika.BlockingConnection(parameters)
            channel = connection.channel()

            channel.queue_declare(queue=INPUT_QUEUE, durable=True)
            if OUTPUT_QUEUE:
                channel.queue_declare(queue=OUTPUT_QUEUE, durable=True)

            channel.basic_qos(prefetch_count=1)
            channel.basic_consume(queue=INPUT_QUEUE, on_message_callback=process_message)

            logger.info("Waiting for messages...")
            channel.start_consuming()
        except pika.exceptions.AMQPConnectionError as e:
            logger.error(f"Connection failed: {e}. Retrying in 5 seconds...")
            time.sleep(5)
        except Exception as e:
            logger.error(f"Unexpected error: {e}")
            time.sleep(5)

if __name__ == "__main__":
    main()
