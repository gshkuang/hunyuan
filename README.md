# Hunyuan OCR Service

This service provides OCR capabilities using the Hunyuan model, integrated with RabbitMQ for message-based processing.

## Project Structure

- `Dockerfile`: Multi-stage build that installs dependencies and downloads the Hunyuan model into the image.
- `hunyuan_model.py`: Core logic for loading the Hunyuan model and performing inference.
- `serve_mq.py`: RabbitMQ consumer that handles input messages, processes images, and sends results.
- `ocr-gpu.yml`: Docker Compose configuration for running the service with GPU support.
- `requirements.txt`: Python dependencies.

## Features

- **Self-contained Image**: The Hunyuan model is downloaded during the build process, making the image portable and ready to run.
- **RabbitMQ Integration**: Asynchronous processing with configurable input and output queues.
- **GPU Optimized**: Uses CUDA for high-performance inference.
- **Auto-scaling ready**: Designed to run as a worker in a distributed system.

## Configuration

The service is configured via environment variables in `ocr-gpu.yml`:

| Variable | Description | Default |
|----------|-------------|---------|
| `RABBITMQ_HOST` | RabbitMQ server address | `localhost` |
| `RABBITMQ_PORT` | RabbitMQ port | `5672` |
| `RABBITMQ_USERNAME` | RabbitMQ username | `admin` |
| `RABBITMQ_PASSWORD` | RabbitMQ password | `MQ@Meijunfeng` |
| `INPUT_QUEUE` | Queue to listen for OCR requests | `ocr_input` |
| `OUTPUT_QUEUE` | Queue to send results to | `ocr_output` |
| `HF_ENDPOINT` | HuggingFace mirror for downloads | `https://hf-mirror.com` |

## How to Build and Run

1. **Build the image**:
   ```bash
   docker build -t hunyuan-ocr:latest .
   ```

2. **Run with Docker Compose**:
   ```bash
   docker-compose -f ocr-gpu.yml up -d
   ```

## Input/Output Format

### Input JSON
```json
{
  "id": "unique-message-id",
  "imageBase64": "..."
}
```

### Output JSON
```json
{
  "data": {
    "id": "unique-message-id",
    "result": [
      {
        "uuid": "...",
        "text": ["detected text"],
        "bbox": [x1, y1, x2, y2],
        ...
      }
    ]
  },
  "code": 200,
  "msg": "success"
}
```
