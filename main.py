#!/usr/bin/env python3
"""
Driver Drowsiness Detection System - Main Application Entrypoint
================================================================
Real-time context-aware and occlusion-resilient driver monitoring:
- Google MediaPipe Face Landmarker (478 3D landmarks)
- 3D Head Pose Estimation (Pitch, Yaw, Roll via solvePnP)
- Adaptive Personalized Self-Calibration & Pitch-Compensated Dynamic Gating (Option 1)
- Periocular Occlusion & Sunglasses Detection (Option 4)
- Multi-Cue Fallback State Machine (Eye Closure, Yawning, Head Nodding)
- Fine-Tuned TensorFlow Lite CNN on MRL Eye Dataset (XNNPACK CPU Accelerated)
- Multi-Threaded Video Streaming (Zero-Latency Frame Reads)
- Universal Cross-Platform Audio Alarm (Windows, macOS, Linux, Raspberry Pi)

Usage:
    python main.py                     # Run live webcam detection
    python main.py --camera 0          # Select specific webcam index
    python main.py --source video.mp4  # Run detection on video file
    python main.py --no-alarm          # Silent mode (no audio alert)
    python main.py --no-calib          # Disable self-calibration (use static thresholds)
    python main.py --show-axes         # Render 3D head pose orientation axes
"""

import argparse
import sys
import time
from pathlib import Path

import cv2

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.alarm import Alarm
from src.pipeline import DrowsinessPipeline
from src.video_stream import VideoStream


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Real-Time Driver Drowsiness Detection System (Adaptive & Occlusion-Resilient)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=1,
        help="Primary camera device index (falls back to 0 if unavailable)",
    )
    parser.add_argument(
        "--source",
        type=str,
        default=None,
        help="Path to pre-recorded video file (overrides live camera if set)",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=640,
        help="Webcam stream capture width",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=480,
        help="Webcam stream capture height",
    )
    parser.add_argument(
        "--ear-thresh",
        type=float,
        default=0.28,
        help="Fallback Eye Aspect Ratio (EAR) threshold for open eye bypass",
    )
    parser.add_argument(
        "--mar-thresh",
        type=float,
        default=0.60,
        help="Fallback Mouth Aspect Ratio (MAR) threshold for yawn detection",
    )
    parser.add_argument(
        "--calib-time",
        type=float,
        default=5.0,
        help="Self-calibration window in seconds for personalized baseline",
    )
    parser.add_argument(
        "--no-calib",
        action="store_true",
        help="Disable personalized calibration and use static thresholds",
    )
    parser.add_argument(
        "--nod-pitch",
        type=float,
        default=-12.0,
        help="Head pitch threshold in degrees to detect downward nod",
    )
    parser.add_argument(
        "--nod-time",
        type=float,
        default=1.2,
        help="Consecutive head nod duration in seconds before trigger",
    )
    parser.add_argument(
        "--eye-time",
        type=float,
        default=2.0,
        help="Consecutive eye closure threshold in seconds before drowsiness trigger",
    )
    parser.add_argument(
        "--yawn-time",
        type=float,
        default=3.0,
        help="Consecutive yawn duration in seconds before drowsiness trigger",
    )
    parser.add_argument(
        "--show-axes",
        action="store_true",
        help="Render 3D head pose orientation axes on nose tip",
    )
    parser.add_argument(
        "--no-alarm",
        action="store_true",
        help="Disable audio alarm playback",
    )
    return parser.parse_args()


def main():
    args = parse_arguments()

    print("=" * 65)
    print("  CONTEXT-AWARE & OCCLUSION-RESILIENT DRIVER MONITORING SYSTEM   ")
    print("=" * 65)

    # 1. Initialize Video Source
    is_video_file = args.source is not None
    video_fps = 30.0
    frame_idx = 0
    if is_video_file:
        video_path = Path(args.source)
        if not video_path.exists():
            print(f"[ERROR] Video file not found: {video_path}")
            sys.exit(1)
        print(f"[*] Opening video file: {video_path}")
        cap = cv2.VideoCapture(str(video_path))
        fps_prop = cap.get(cv2.CAP_PROP_FPS)
        if fps_prop and fps_prop > 0:
            video_fps = float(fps_prop)
        stream = None
    else:
        print(f"[*] Starting Threaded VideoStream on camera index {args.camera}...")
        try:
            stream = VideoStream(src=args.camera, width=args.width, height=args.height).start()
            cap = None
            print("[OK] VideoStream initialized with zero-latency background capture.")
        except Exception as e:
            print(f"[ERROR] Failed to open camera: {e}")
            sys.exit(1)

    # 2. Initialize AI Pipeline & Alarm
    print("[*] Loading AI models & detectors...")
    try:
        pipeline = DrowsinessPipeline(
            ear_thresh=args.ear_thresh,
            mar_thresh=args.mar_thresh,
            calib_time=args.calib_time,
            enable_calibration=(not args.no_calib),
            nod_pitch=args.nod_pitch,
            nod_time=args.nod_time,
            eye_time=args.eye_time,
            yawn_time=args.yawn_time,
            drowsiness_duration=1.5,
        )
        alarm = Alarm(frequency=1000, duration_ms=400, interval_ms=200)
    except Exception as e:
        print(f"[ERROR] Initialization failed: {e}")
        if stream:
            stream.stop()
        sys.exit(1)

    print(f"[OK] Inference Engine    : {'TFLite (' + pipeline.eye_inference.runtime_backend + ', XNNPACK CPU Accelerated)' if pipeline.eye_inference.is_tflite else 'Keras'}")
    print(f"[OK] 3D Head Pose Engine : OpenCV PnP (Iterative Metric Anthro Model)")
    print(f"[OK] Occlusion Engine    : Periocular Photometric & Variance Analyzer")
    print(f"[OK] Adaptive Calibrator : {'Active (' + str(args.calib_time) + 's window)' if pipeline.calibrator else 'Disabled (Static)'}")
    print(f"[OK] Audio Backend       : {alarm.backend} (Enabled: {not args.no_alarm})")
    print(f"[OK] Limits              : Eye: {args.eye_time}s | Yawn: {args.yawn_time}s | Nod: {args.nod_time}s")
    print("-" * 65)
    print("System active! Press 'q' or 'ESC' in the video window to quit.")
    print("-" * 65)

    try:
        while True:
            # Capture frame
            if is_video_file:
                ret, frame = cap.read()
                if not ret:
                    print("[*] End of video stream.")
                    break
                now_sec = frame_idx / video_fps
                frame_idx += 1
            else:
                grabbed, frame = stream.read()
                if not grabbed or frame is None:
                    time.sleep(0.005)
                    continue
                now_sec = time.time()

            # Run shared detection pipeline
            res = pipeline.process_frame(frame, now_sec, include_pose_axes=args.show_axes)

            if not res["face_detected"]:
                cv2.putText(
                    frame,
                    "NO FACE DETECTED",
                    (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (0, 0, 255),
                    2,
                )
                cv2.imshow("Driver Drowsiness Detection", frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                continue

            status = res["status"]
            trigger_reason = res["trigger_reason"]
            is_occluded = res["is_occluded"]

            left_eye_info = res["left_eye"]
            right_eye_info = res["right_eye"]
            left_label = left_eye_info["label"]
            left_confidence = left_eye_info["confidence"]
            left_eye_closed = left_eye_info["closed"]
            lx1, lx2, ly1, ly2 = left_eye_info["box"]

            right_label = right_eye_info["label"]
            right_confidence = right_eye_info["confidence"]
            right_eye_closed = right_eye_info["closed"]
            rx1, rx2, ry1, ry2 = right_eye_info["box"]

            avg_ear = res["ear"]["avg"]
            ear_thresh = res["ear"]["thresh"]
            mar = res["mar"]["value"]
            mar_thresh = res["mar"]["thresh"]
            yawning = res["mar"]["is_yawning"]
            yawn_dur = res["mar"]["duration"]

            pitch = res["pose"]["pitch"]
            yaw = res["pose"]["yaw"]
            roll = res["pose"]["roll"]
            is_nodding = res["pose"]["is_nodding"]
            nod_duration = res["pose"]["nod_duration"]

            # 8. Render Visual Overlays & HUD
            if args.show_axes and "pose_data" in res:
                frame = pipeline.head_pose.draw_axes(frame, res["pose_data"])

            if is_occluded:
                eye_box_color = (0, 215, 255)  # Amber/Yellow for sunglasses
            elif left_eye_closed or right_eye_closed:
                eye_box_color = (0, 0, 255)    # Red for closed
            else:
                eye_box_color = (0, 255, 0)    # Green for open

            cv2.rectangle(frame, (lx1, ly1), (lx2, ly2), eye_box_color, 2)
            cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), eye_box_color, 2)

            # Telemetry HUD
            nod_str = f"YES ({nod_duration:.1f}s)" if (is_nodding or nod_duration > 0) else "NO"
            yawn_str = f"YES ({yawn_dur:.1f}s)" if yawning else "NO"

            cv2.putText(frame, f"Left Eye: {left_label} ({left_confidence * 100:.1f}%)", (30, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 255), 2)
            cv2.putText(frame, f"Right Eye: {right_label} ({right_confidence * 100:.1f}%)", (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 255), 2)
            cv2.putText(frame, f"EAR: {avg_ear:.2f} (Dyn Thresh: {ear_thresh:.2f})", (30, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 255), 2)
            cv2.putText(frame, f"MAR: {mar:.2f} (Dyn Thresh: {mar_thresh:.2f})", (30, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 255), 2)
            cv2.putText(frame, f"Pose: Pitch {pitch:+.1f} | Yaw {yaw:+.1f} | Roll {roll:+.1f}", (30, 135), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 255), 2)
            cv2.putText(frame, f"Head Nodding: {nod_str}", (30, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (0, 165, 255) if is_nodding else (255, 255, 255), 2)
            cv2.putText(frame, f"Yawning: {yawn_str}", (30, 185), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (0, 165, 255) if yawning else (255, 255, 255), 2)
            cv2.putText(frame, f"Eye Closed: {res['timers']['eye_closed_duration']:.1f}s", (30, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 255), 2)

            # Option 1 Calibration Banner
            calib_info = res["calibration"]
            if calib_info["enabled"]:
                if not calib_info["is_calibrated"]:
                    cv2.putText(frame, f"[CALIBRATING BASELINE: {calib_info['progress_pct']:.0f}%]", (30, 235), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (0, 255, 255), 2)
                else:
                    cv2.putText(frame, f"[CALIBRATED: Base EAR {calib_info['base_ear_thresh']:.2f}]", (30, 235), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 0), 2)

            # Option 4 Occlusion Banner
            if is_occluded:
                cv2.putText(frame, "[SUNGLASSES DETECTED - FALLBACK MONITORING ACTIVE]", (30, 260), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (0, 165, 255), 2)

            # Driver Status Badge
            status_color = (0, 255, 0) if status == "Awake" else (0, 0, 255)
            badge_y = 295 if is_occluded else 285
            cv2.putText(frame, f"STATUS: {status.upper()}", (30, badge_y), cv2.FONT_HERSHEY_SIMPLEX, 1.0, status_color, 3)

            if status == "Drowsy":
                cv2.putText(frame, f"Trigger: {trigger_reason}", (30, badge_y + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)

            # 9. Audio Alarm Control
            if not args.no_alarm:
                if status == "Drowsy":
                    alarm.start()
                elif status == "Awake":
                    alarm.stop()

            # Display Output Frame
            cv2.imshow("Driver Drowsiness Detection", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break

    except KeyboardInterrupt:
        print("\n[*] Interrupted by user.")
    finally:
        print("[*] Cleaning up resources...")
        alarm.stop()
        if stream is not None:
            stream.stop()
        if cap is not None:
            cap.release()
        pipeline.close()
        cv2.destroyAllWindows()
        print("[OK] Drowsiness Detection System stopped cleanly.")


if __name__ == "__main__":
    main()
