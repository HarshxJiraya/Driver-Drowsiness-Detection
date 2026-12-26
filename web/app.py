from contextlib import asynccontextmanager
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from fastapi import FastAPI, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.eye_inference import EyeInference
from src.face_detection import FaceDetector
from src.pipeline import DrowsinessPipeline

STATIC_DIR = Path(__file__).resolve().parent / "static"
MAX_FRAME_BYTES = 2 * 1024 * 1024  # 2 MB safety cap per frame

shared_eye_inference = None
face_landmarker_ready = False


@asynccontextmanager
async def lifespan(app: FastAPI):
    global shared_eye_inference, face_landmarker_ready
    shared_eye_inference = EyeInference()
    # Smoke-check MediaPipe native libraries on startup so /health catches missing system deps
    probe = FaceDetector(running_mode="IMAGE")
    probe.close()
    face_landmarker_ready = True
    yield
    shared_eye_inference = None
    face_landmarker_ready = False


app = FastAPI(
    title="Driver Drowsiness Detection Web Demo",
    description="WebSocket showcase wrapper over the offline Edge AI DrowsinessPipeline.",
    version="1.0.0",
    lifespan=lifespan,
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
async def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
async def health():
    engine = shared_eye_inference
    return JSONResponse(
        {
            "status": "ok" if (engine is not None and face_landmarker_ready) else "degraded",
            "model_loaded": engine is not None,
            "face_landmarker_ready": face_landmarker_ready,
            "is_tflite": bool(engine.is_tflite) if engine is not None else False,
            "runtime_backend": getattr(engine, "runtime_backend", "uninitialized") if engine is not None else "uninitialized",
        }
    )


def _decode_and_process(pipeline: DrowsinessPipeline, frame_bytes: bytes, timestamp_sec: float):
    if len(frame_bytes) > MAX_FRAME_BYTES:
        return {"error": "Frame payload exceeds 2 MB limit."}

    np_buf = np.frombuffer(frame_bytes, dtype=np.uint8)
    frame = cv2.imdecode(np_buf, cv2.IMREAD_COLOR)
    if frame is None or frame.size == 0:
        return {"error": "Invalid JPEG frame."}

    t0 = time.perf_counter()
    result = pipeline.process_frame(frame, timestamp_sec, include_pose_axes=False)
    result["server_latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    return result


@app.websocket("/ws/monitor")
async def monitor_websocket(
    websocket: WebSocket,
    calib_time: float = Query(5.0, ge=1.0, le=15.0),
    no_calib: bool = Query(False),
    eye_time: float = Query(2.0, ge=0.5, le=10.0),
    yawn_time: float = Query(3.0, ge=0.5, le=10.0),
    nod_time: float = Query(1.2, ge=0.3, le=10.0),
    nod_pitch: float = Query(-12.0, ge=-45.0, le=-3.0),
):
    await websocket.accept()
    global shared_eye_inference
    if shared_eye_inference is None:
        shared_eye_inference = EyeInference()

    pipeline = None
    try:
        pipeline = await run_in_threadpool(
            DrowsinessPipeline,
            calib_time=calib_time,
            enable_calibration=(not no_calib),
            nod_pitch=nod_pitch,
            nod_time=nod_time,
            eye_time=eye_time,
            yawn_time=yawn_time,
            eye_inference=shared_eye_inference,
            verbose_calibration=False,
            face_running_mode="IMAGE",
            min_detection_confidence=0.4,
        )

        while True:
            message = await websocket.receive()
            if message.get("type") == "websocket.disconnect":
                break

            frame_bytes = message.get("bytes")
            if frame_bytes is None:
                continue

            now_sec = time.monotonic()
            payload = await run_in_threadpool(_decode_and_process, pipeline, frame_bytes, now_sec)
            await websocket.send_json(payload)

    except WebSocketDisconnect:
        pass
    except Exception as exc:
        try:
            await websocket.send_json({"error": str(exc)})
        except Exception:
            pass
    finally:
        if pipeline is not None:
            pipeline.close()
