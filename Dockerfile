FROM docker.m.daocloud.io/library/python:3.12-slim

WORKDIR /app

# Use Aliyun Debian mirror for faster download
RUN sed -i 's|http://deb.debian.org|http://mirrors.aliyun.com|g' /etc/apt/sources.list.d/debian.sources \
    && sed -i 's|http://security.debian.org|http://mirrors.aliyun.com|g' /etc/apt/sources.list.d/debian.sources

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Use Aliyun pip mirror for faster download
RUN pip config set global.timeout 600 \
    && pip config set global.index-url https://mirrors.aliyun.com/pypi/simple/ \
    && pip config set install.trusted-host mirrors.aliyun.com

# Install Python dependencies
RUN pip install --no-cache-dir \
    pydantic \
    pydantic-settings \
    pyyaml \
    pymysql \
    pymupdf \
    rapidocr-onnxruntime \
    opencv-python-headless \
    numpy \
    python-docx \
    openpyxl \
    python-pptx \
    beautifulsoup4 \
    sentence-transformers \
    openai \
    "ragas>=0.2,<0.3" \
    datasets \
    "langchain<0.4" \
    "langchain-core<0.4" \
    "langchain-community<0.4" \
    "langchain-openai<0.4" \
    fastapi \
    "uvicorn<0.48" \
    pymilvus \
    python-multipart

# Copy application code
COPY standard_rag/ ./standard_rag/
COPY configs/ ./configs/

# Copy models (bge-small-zh-v1.5)
COPY models/ ./models/

# Create uploads directory
RUN mkdir -p uploads

# Expose port
EXPOSE 8001

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8001/ || exit 1

# Default config
ENV STDRAG_CONFIG_PATH=/app/configs/docker.yaml

# Start server
CMD ["python", "-c", "import os; from standard_rag.config import Settings; from standard_rag.server.app import create_app; import uvicorn; s=Settings.from_yaml_file(os.environ.get('STDRAG_CONFIG_PATH', '/app/configs/docker.yaml')); app=create_app(settings=s); uvicorn.run(app, host='0.0.0.0', port=8001)"]
