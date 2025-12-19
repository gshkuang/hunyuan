#!/bin/bash
# Example run command
# Requires a running RabbitMQ instance and GPU access
docker run -d --gpus all \
    -e NVIDIA_DISABLE_REQUIRE=true \
    -e HF_HUB_OFFLINE=1 \
    -e VLLM_USE_V1=0 \
    --network host \
    -e RABBITMQ_HOST=localhost \
    -e MODEL_NAME=tencent/HunyuanOCR \
    -v /home/lai/.cache/huggingface:/root/.cache/huggingface \
    --name hunyuan-ocr-vllm \
    hunyuan-ocr-vllm:latest
