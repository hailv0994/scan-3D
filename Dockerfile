# Image đã có sẵn COLMAP + ffmpeg để chạy pipeline trên CPU.
# colmap/colmap có cả bản CPU. Nếu deploy lên máy có GPU NVIDIA, dùng tag
# kèm CUDA và chạy với `--gpus all` + SCAN3D_USE_GPU=true, SCAN3D_ENABLE_DENSE=true.
FROM colmap/colmap:latest

# COLMAP image dựa trên Ubuntu. Cài thêm ffmpeg + python.
RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg python3 python3-pip python3-venv \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip3 install --no-cache-dir --break-system-packages -r requirements.txt

COPY app ./app

ENV SCAN3D_DATA_DIR=/data \
    SCAN3D_USE_GPU=false \
    SCAN3D_ENABLE_DENSE=false

EXPOSE 8000
VOLUME ["/data"]

# Override entrypoint của image gốc (vốn là `colmap`).
ENTRYPOINT []
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
