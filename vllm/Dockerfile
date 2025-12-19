FROM vllm/vllm-openai:v0.6.3.post1

# Upgrade vLLM to 0.12.0 which supports HunyuanOCR
# We use -i to speed up and --no-cache-dir to save space
RUN pip install --upgrade vllm==0.12.0 pika Pillow requests -i https://pypi.tuna.tsinghua.edu.cn/simple

# Copy the worker script
COPY serve_mq_vllm.py /app/serve_mq_vllm.py

# Set working directory
WORKDIR /app

# The entrypoint needs to start both vLLM and the MQ worker
# We can use a shell script for this
COPY entrypoint.sh /app/entrypoint.sh
RUN chmod +x /app/entrypoint.sh

# Default environment variables
ENV MODEL_NAME=tencent/HunyuanOCR
ENV RABBITMQ_HOST=localhost
ENV RABBITMQ_PORT=5672
ENV RABBITMQ_USERNAME=guest
ENV RABBITMQ_PASSWORD=guest

ENTRYPOINT ["/app/entrypoint.sh"]
