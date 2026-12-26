#!/usr/bin/env python3
"""
Task 6: Synthetic Temporal State-Machine Validation Probe
========================================================
Tests `DrowsinessDetector` across clean, noisy, and irregular-FPS scenarios:
1. Continuous microsleep (onset & total delay analysis)
2. Normal blink bursts (false-alarm resilience)
3. Single-frame landmark/CNN glitch (reset fragility)
4. Missing-frame / irregular FPS jitter (0.1s - 0.5s frame drops)
5. Occlusion fallback mode (yawn + head-nod + ocular suppression)
"""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.drowsiness_logic import DrowsinessDetector


def sim_continuous_closure(fps=30.0, duration_s=5.0):
    det = DrowsinessDetector()
    first_alert = None
    first_prolonged = None
    for i in range(int(duration_s * fps) + 1):
        t = i / fps
        res = det.update(True, True, False, is_occluded=False, is_nodding=False, nod_duration=0.0, current_time=t)
        if res["prolonged_eye_closure"] and first_prolonged is None:
            first_prolonged = round(t, 3)
        if res["status"] == "Drowsy" and first_alert is None:
            first_alert = round(t, 3)
    return {
        "first_prolonged_eye_s": first_prolonged,
        "first_drowsy_alert_s": first_alert,
        "additive_latency_s": first_alert,
    }


def sim_normal_blinks(fps=30.0, duration_s=15.0):
    det = DrowsinessDetector()
    alerts = 0
    for i in range(int(duration_s * fps)):
        t = i / fps
        # 0.25s blink every 2.0s
        in_blink = (t % 2.0) < 0.25
        res = det.update(in_blink, in_blink, False, current_time=t)
        if res["status"] == "Drowsy":
            alerts += 1
    return {"duration_s": duration_s, "blink_len_s": 0.25, "false_alert_frames": alerts}


def sim_single_glitch_reset(fps=30.0):
    """Driver has eyes closed for 4.5s, with ONE 1-frame False glitch at t=2.1s and t=3.8s."""
    det = DrowsinessDetector()
    alerted = False
    max_drowsy_dur = 0.0
    for i in range(int(5.0 * fps) + 1):
        t = i / fps
        closed = True
        if i in (int(2.1 * fps), int(3.8 * fps)):
            closed = False
        res = det.update(closed, closed, False, current_time=t)
        max_drowsy_dur = max(max_drowsy_dur, res["drowsy_duration"])
        if res["status"] == "Drowsy":
            alerted = True
    return {
        "total_closed_4p9s_with_2_glitches_alerted": alerted,
        "max_drowsy_timer_reached_s": round(max_drowsy_dur, 3),
    }


def sim_missing_face_gap():
    """Irregular timestamps: 2.3s closure, 0.3s dropped frame (no face), then 1.8s closure."""
    det = DrowsinessDetector()
    t = 0.0
    # 0.0 -> 2.3s closed
    for _ in range(24):
        res = det.update(True, True, False, current_time=t)
        t += 0.1
    # 0.3s face lost -> main.py calls nothing for missed face! Then next closed frame arrives at t += 0.4
    t += 0.3
    res_after_gap = det.update(True, True, False, current_time=t)
    # 1.2s more -> does timer jump across the gap?
    for _ in range(12):
        t += 0.1
        res_end = det.update(True, True, False, current_time=t)
    return {
        "eye_closed_dur_across_gap_s": round(res_after_gap["eye_closed_duration"], 3),
        "status_after_gap_plus_1p2s": res_end["status"],
        "drowsy_dur_s": round(res_end["drowsy_duration"], 3),
    }


def sim_occlusion_fallback(fps=30.0):
    det = DrowsinessDetector()
    first_alert_yawn = None
    for i in range(int(6.0 * fps) + 1):
        t = i / fps
        # Sunglasses ON, eyes erroneously predicted closed too -> must ignore eye cues, fire only via yawn
        res = det.update(True, True, True, is_occluded=True, is_nodding=False, nod_duration=0.0, current_time=t)
        if res["status"] == "Drowsy" and first_alert_yawn is None:
            first_alert_yawn = round(t, 3)

    det2 = DrowsinessDetector()
    first_alert_compound = None
    for i in range(int(4.0 * fps) + 1):
        t = i / fps
        res = det2.update(True, True, True, is_occluded=True, is_nodding=True, nod_duration=t, current_time=t)
        if res["status"] == "Drowsy" and first_alert_compound is None:
            first_alert_compound = round(t, 3)
            reason = res["trigger_reason"]
    return {
        "occluded_yawn_first_alert_s": first_alert_yawn,
        "occluded_compound_nod_yawn_first_alert_s": first_alert_compound,
        "occluded_compound_reason": reason if first_alert_compound is not None else None,
    }


def main():
    out = {
        "continuous_closure": sim_continuous_closure(),
        "normal_blinks": sim_normal_blinks(),
        "single_glitch_reset": sim_single_glitch_reset(),
        "missing_face_gap": sim_missing_face_gap(),
        "occlusion_fallback": sim_occlusion_fallback(),
    }
    p = PROJECT_ROOT / "evaluation" / "final_audit" / "temporal_probe_results.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
