FROM pytorch/pytorch:2.4.0-cuda12.1-cudnn9-runtime

ENV HF_ENDPOINT=https://hf-mirror.com
ENV DEBIAN_FRONTEND=noninteractive

WORKDIR /app

# Install system dependencies
RUN sed -i 's/archive.ubuntu.com/mirrors.aliyun.com/g' /etc/apt/sources.list && \
    sed -i 's/security.ubuntu.com/mirrors.aliyun.com/g' /etc/apt/sources.list && \
    apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    git \
    && rm -rf /var/lib/apt/lists/*

# Install python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -i https://pypi.tuna.tsinghua.edu.cn/simple -r requirements.txt huggingface_hub

# Download model
ENV MODEL_PATH=/app/hunyuan_ocr_model
RUN huggingface-cli download --resume-download tencent/HunyuanOCR --local-dir $MODEL_PATH

# Copy application code
COPY hunyuan_model.py .
COPY serve_mq.py .

# Set default command
CMD ["python", "serve_mq.py"]
