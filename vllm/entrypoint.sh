#!/bin/bash
set -e

# Start vLLM server in the background
echo "Starting vLLM server for model $MODEL_NAME..."
python3 -m vllm.entrypoints.openai.api_server \
    --model $MODEL_NAME \
    --trust-remote-code \
    --gpu-memory-utilization 0.85 \
    --max-model-len 4096 \
    --port 8000 &

# Wait for vLLM to be ready
echo "Waiting for vLLM to be ready..."
until curl -s http://localhost:8000/health > /dev/null; do
    sleep 5
    echo "Waiting for vLLM..."
done
echo "vLLM is ready!"

# Start the MQ worker
echo "Starting MQ worker..."
python3 serve_mq_vllm.py
