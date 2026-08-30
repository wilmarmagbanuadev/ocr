FROM python:3.11-slim

# Install system dependencies required for OpenCV and image processing
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Ensure NumPy 1.x compatibility to prevent native extension import errors
RUN pip install --no-cache-dir "numpy<2.0.0"

# Install PyTorch (CPU version) and OCR dependencies
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir easyocr fastapi uvicorn requests pillow pydantic

COPY . /app

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]