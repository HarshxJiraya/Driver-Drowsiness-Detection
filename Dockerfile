FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MALLOC_ARENA_MAX=2 \
    PORT=7860

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libegl1 \
    libgles2 \
    libglib2.0-0 \
    libgomp1 \
    libx11-6 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements-web.txt .
RUN pip install --no-cache-dir -r requirements-web.txt

COPY src/ ./src/
COPY web/ ./web/
COPY model/face_landmarker.task ./model/face_landmarker.task
COPY model/MRL_fineTuned.tflite ./model/MRL_fineTuned.tflite

# Fail build immediately if any native shared library (.so) for MediaPipe or LiteRT is missing
RUN python -c "from src.face_detection import FaceDetector; from src.eye_inference import EyeInference; fd = FaceDetector(running_mode='IMAGE'); fd.close(); EyeInference()"

RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 7860

CMD ["sh", "-c", "uvicorn web.app:app --host 0.0.0.0 --port ${PORT:-7860}"]
