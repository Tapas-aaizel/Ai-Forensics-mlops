import base64
import os
import random
import time
import asyncio
import collections
import json

import cv2
import numpy as np
from fastapi import FastAPI, WebSocket
from fastapi.middleware.cors import CORSMiddleware

from src.anti_spoof_predict import AntiSpoofPredict
from src.generate_patches import CropImage
from src.utility import parse_model_name
from landmarks_detector import (
    LandmarksDetector,
    ActionTracker,
    verify_challenge,
    face_inside_oval,
)

# ───────── FASTAPI SETUP ─────────
app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ───────── PARAMETERS ─────────
MODEL_DIR = "./resources/anti_spoof_models"

PASSIVE_DURATION = 8.0
CHALLENGE_DURATION = 10.0

# Thresholds for passive
PASSIVE_FAKE_THRESHOLD = 0.30
PASSIVE_STRONG_REAL = 0.65
MIN_VALID_PASSIVE_FRAMES = 5 

# Flash parameters
FLASH_COLORS = ["RED", "GREEN", "BLUE"]
FLASH_COUNT = 3
FLASH_DURATION = 1.0
FLASH_GAP = 0.2
FLASH_MIN_PASSES = 1
FLASH_MIN_DOMINANT_DELTA = 0.01
FLASH_DOMINANT_MARGIN = 0.005
FLASH_STRONG_THRESHOLD = 0.6

RUN_PASSIVE = True
RUN_ACTIVE = True
RUN_FLASH = True

ALL_ACTIONS = ["BLINK", "LOOK_LEFT", "LOOK_RIGHT", "LOOK_UP", "LOOK_DOWN"]
ACTIONS_TO_RUN = 3

# ───────── LOAD MODELS ─────────
model_test = AntiSpoofPredict(0)
image_cropper = CropImage()
landmarks_detector = LandmarksDetector()
MODELS = [
    (n, os.path.join(MODEL_DIR, n))
    for n in os.listdir(MODEL_DIR)
    if n.endswith(".pth")
]
print(f"[INIT] Loaded {len(MODELS)} anti-spoof models")


def make_conn_id() -> str:
    return f"{int(time.time() * 1000)}-{random.randint(1000, 9999)}"


# ───────── UTILITIES ─────────
def predict_frame(frame):
    result = {"label": "UNKNOWN", "confidence": 0.0, "valid": False}
    try:
        bbox = model_test.get_bbox(frame)
    except Exception as e:
        print("[ERROR] get_bbox:", e)
        return result

    if bbox is None or bbox[2] <= 0 or bbox[3] <= 0:
        return result

    result["valid"] = True
    prediction = np.zeros((1, len(MODELS)))

    for i, (mname, mpath) in enumerate(MODELS):
        try:
            h, w, typ, scale = parse_model_name(mname)
            params = {
                "org_img": frame,
                "bbox": bbox,
                "scale": scale,
                "out_w": w,
                "out_h": h,
                "crop": True,
            }
            if scale is None:
                params["crop"] = False

            img = image_cropper.crop(**params)
            mpred = model_test.predict(img, mpath)
            prediction[0, i] = mpred[0, 1]
        except Exception as e:
            print(f"[WARN] Prediction {mname}: {e}")

    avg = float(np.mean(prediction))
    result["label"] = "REAL" if avg >= 0.5 else "FAKE"
    result["confidence"] = avg
    return result


def get_landmarks_and_oval(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    lm = landmarks_detector.detect_landmarks(rgb)

    inside_ratio = 0.0
    no_face = lm is None

    if lm is not None:
        _, inside_ratio = face_inside_oval(lm, frame.shape, required_ratio=0.75)

    OVAL_OK_RATIO = 0.80
    logical_inside_oval = (not no_face) and (inside_ratio >= OVAL_OK_RATIO)
    show_hint = (not no_face) and (inside_ratio < OVAL_OK_RATIO)

    return lm, logical_inside_oval, show_hint, inside_ratio, no_face


def compute_skin_rgb(frame, landmarks=None):
    h, w, _ = frame.shape

    if landmarks is not None:
        mesh2d = landmarks["2d"]
        x_min = max(0, int(np.min(mesh2d[:, 0])))
        x_max = min(w - 1, int(np.max(mesh2d[:, 0])))
        y_min = max(0, int(np.min(mesh2d[:, 1])))
        y_max = min(h - 1, int(np.max(mesh2d[:, 1])))

        cx = (x_min + x_max) / 2.0
        cy = (y_min + y_max) / 2.0
        bw = (x_max - x_min) * 0.6
        bh = (y_max - y_min) * 0.6
        x1 = max(0, int(cx - bw / 2.0))
        x2 = min(w, int(cx + bw / 2.0))
        y1 = max(0, int(cy - bh / 2.0))
        y2 = min(h - 1, int(cy + bh / 2.0))
        roi = frame[y1:y2, x1:x2]
    else:
        cx, cy = w // 2, h // 2
        bw, bh = int(w * 0.4), int(h * 0.4)
        x1 = max(0, cx - bw // 2)
        x2 = min(w, cx + bw // 2)
        y1 = max(0, cy - bh // 2)
        y2 = min(h - 1, cy + bh // 2)
        roi = frame[y1:y2, x1:x2]

    if roi.size == 0:
        roi = frame

    mean_bgr = roi.mean(axis=(0, 1))
    b, g, r = mean_bgr
    return float(r), float(g), float(b)


def soft_factor(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return 0.2 + 0.8 * x


# ─────────────────────────────────────────────
#  /ws/liveness  (NO FLASH)
# ─────────────────────────────────────────────
@app.websocket("/ws/liveness")
async def ws_liveness(ws: WebSocket):
    await ws.accept()
    conn_id = make_conn_id()
    print(f"\n[CLIENT {conn_id}] Connected (/ws/liveness)")

    passive_scores, actions_passed = [], []

    try:
        avg_conf = 0.0
        avg_label = "UNKNOWN"

        # PASSIVE
        if RUN_PASSIVE:
            await ws.send_json(
                {"type": "phase", "value": "passive", "duration": PASSIVE_DURATION}
            )
            start_time = time.time()

            while time.time() - start_time < PASSIVE_DURATION:
                try:
                    msg = await asyncio.wait_for(ws.receive_json(), timeout=1.0)
                except asyncio.TimeoutError:
                    continue

                if msg.get("type") != "frame":
                    continue

                frame_bytes = base64.b64decode(msg["payload"])
                frame = cv2.imdecode(
                    np.frombuffer(frame_bytes, np.uint8), cv2.IMREAD_COLOR
                )

                lm, logical_inside_oval, show_hint, inside_ratio, no_face = get_landmarks_and_oval(frame)

                res = predict_frame(frame)
                if res["valid"]:
                    passive_scores.append(res["confidence"])

                await ws.send_json(
                    {
                        "type": "frame_result",
                        "phase": "passive",
                        "confidence": res["confidence"],
                        "label": res["label"],
                        "oval": {
                            "inside": bool(logical_inside_oval),
                            "inside_ratio": float(inside_ratio),
                            "no_face": bool(no_face),
                            "show_hint": bool(show_hint),
                        },
                    }
                )

            avg_conf = float(np.mean(passive_scores)) if passive_scores else 0.0
            avg_label = "REAL" if avg_conf >= 0.5 else "FAKE"
            print(
                f"[PASSIVE {conn_id}] frames={len(passive_scores)} "
                f"avg={avg_conf:.3f} → {avg_label}"
            )
        else:
            print(f"[PASSIVE {conn_id}] Skipped (RUN_PASSIVE=False)")
            avg_conf = 0.0
            avg_label = "UNKNOWN"

        valid_frames = len(passive_scores)

        if not RUN_ACTIVE:
            await ws.send_json(
                {
                    "type": "final_result",
                    "label": avg_label,
                    "confidence": float(avg_conf),
                    "passed": [],
                }
            )
            print(f"[RESULT {conn_id}] Passive-only (RUN_ACTIVE=False). {avg_label}")
            return

        # Threshold logic for /ws/liveness
        if valid_frames >= MIN_VALID_PASSIVE_FRAMES:
            # < 0.30 → immediate FAKE
            if avg_conf < PASSIVE_FAKE_THRESHOLD:
                final_label = "FAKE"
                final_conf = avg_conf
                print(
                    f"[RESULT {conn_id}] Passive strong fake (<{PASSIVE_FAKE_THRESHOLD:.2f}). "
                    f"frames={valid_frames}, avg={avg_conf:.3f}"
                )
                await ws.send_json(
                    {
                        "type": "final_result",
                        "label": final_label,
                        "confidence": float(final_conf),
                        "passed": [],
                    }
                )
                return

            # > 0.65 → immediate REAL
            if avg_conf > PASSIVE_STRONG_REAL:
                final_label = "REAL"
                final_conf = avg_conf
                print(
                    f"[RESULT {conn_id}] Passive strong real (>{PASSIVE_STRONG_REAL:.2f}). "
                    f"frames={valid_frames}, avg={avg_conf:.3f}"
                )
                await ws.send_json(
                    {
                        "type": "final_result",
                        "label": final_label,
                        "confidence": float(final_conf),
                        "passed": [],
                    }
                )
                return

        # 0.30–0.65 OR too few frames → go active
        selected = random.sample(ALL_ACTIONS, ACTIONS_TO_RUN)
        print(f"[TRANSITION {conn_id}] Starting active with actions={selected}")
        await ws.send_json(
            {
                "type": "phase",
                "value": "active",
                "challenges": selected,
                "count": len(selected),
                "info": f"Passive result: {avg_label} (conf={avg_conf:.3f})",
            }
        )
        await asyncio.sleep(1.0)

        # ACTIVE
        for act in selected:
            if act == "BLINK":
                tracker = ActionTracker(act, min_frames=2, min_confidence=0.40)
            else:
                tracker = ActionTracker(act, min_frames=4, min_confidence=0.50)

            await ws.send_json(
                {
                    "type": "challenge_start",
                    "action": act,
                    "duration": CHALLENGE_DURATION,
                }
            )

            print(f"[ACTIVE {conn_id}] Started {act}")
            t0 = time.time()
            passed = False

            while time.time() - t0 < CHALLENGE_DURATION:
                try:
                    msg = await asyncio.wait_for(ws.receive_json(), timeout=1.0)
                except asyncio.TimeoutError:
                    continue
                except Exception as e:
                    if "disconnect" in str(e).lower():
                        print(f"[INFO {conn_id}] Client disconnected during {act}: {e}")
                        raise
                    print(f"[ERROR {conn_id}] Failed to receive frame during {act}: {e}")
                    continue

                if msg.get("type") != "frame":
                    print(
                        f"[WARN {conn_id}] Unexpected msg type during {act}: "
                        f"{msg.get('type')}"
                    )
                    continue

                try:
                    frame_bytes = base64.b64decode(msg["payload"])
                    frame = cv2.imdecode(
                        np.frombuffer(frame_bytes, np.uint8), cv2.IMREAD_COLOR
                    )

                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    lm = landmarks_detector.detect_landmarks(rgb)
                    if lm is None:
                        print(f"[WARN {conn_id}] No face during {act}")
                        continue

                    detected, conf, debug = verify_challenge(frame, lm, act)
                    tracker.update(detected, conf)

                    try:
                        await ws.send_json(
                            {
                                "type": "hint",
                                "phase": "active",
                                "code": f"{act}_pose",
                                "message": (
                                    f"{act} pitch={debug.get('pitch', 0.0):.2f}, "
                                    f"yaw={debug.get('yaw', 0.0):.2f}, "
                                    f"roll={debug.get('roll', 0.0):.2f}"
                                ),
                            }
                        )
                    except Exception:
                        pass

                    print(
                        f"[DEBUG {conn_id}] {act}: detected={detected} conf={conf:.3f}"
                    )
                except Exception as e:
                    print(f"[ERROR {conn_id}] Frame processing failed: {e}")
                    continue

                if tracker.is_confirmed():
                    actions_passed.append(act)
                    passed = True
                    print(
                        f"[ACTIVE {conn_id}] {act} PASSED in "
                        f"{round(time.time() - t0, 2)}s"
                    )
                    break

            await ws.send_json(
                {
                    "type": "challenge_result",
                    "action": act,
                    "status": "passed" if passed else "failed",
                    "time_used": round(time.time() - t0, 2),
                }
            )

        total_actions = len(selected)
        p_active = (
            float(len(actions_passed)) / float(total_actions) if total_actions > 0 else 0.0
        )
        s_active = soft_factor(p_active)
        final_conf_raw = avg_conf * s_active
        final_conf = max(0.01, min(1.0, final_conf_raw))
        all_actions_passed = len(actions_passed) == total_actions and total_actions > 0

        final_label = (
            "REAL"
            if (all_actions_passed and avg_conf >= PASSIVE_FAKE_THRESHOLD)
            else "FAKE"
        )

        await ws.send_json(
            {
                "type": "final_result",
                "label": final_label,
                "confidence": float(final_conf),
                "passed": actions_passed,
            }
        )
        print(
            f"[FINAL {conn_id}] label={final_label} "
            f"p_passive={avg_conf:.3f} p_active={p_active:.3f} "
            f"s_active={s_active:.3f} final_conf={final_conf:.3f} "
            f"passed={actions_passed}"
        )

    except Exception as e:
        try:
            await ws.send_json({"type": "error", "detail": str(e)})
        except Exception:
            pass
        print(f"[ERROR {conn_id}]", e)
    finally:
        try:
            await ws.close()
        except Exception:
            pass
        print(f"[CLIENT {conn_id}] Disconnected (/ws/liveness)")


# ─────────────────────────────────────────────
#  /ws/liveness_flash
# ─────────────────────────────────────────────
@app.websocket("/ws/liveness_flash")
async def ws_liveness_flash(ws: WebSocket):
    await ws.accept()
    conn_id = make_conn_id()
    print(f"\n[CLIENT {conn_id}] Connected (/ws/liveness_flash)")

    passive_scores, actions_passed = [], []
    baseline_rgb_samples = collections.deque(maxlen=30)

    try:
        avg_conf = 0.0
        avg_label = "UNKNOWN"

        # PASSIVE
        if RUN_PASSIVE:
            await ws.send_json(
                {"type": "phase", "value": "passive", "duration": PASSIVE_DURATION}
            )
            start_time = time.time()

            while time.time() - start_time < PASSIVE_DURATION:
                try:
                    msg = await asyncio.wait_for(ws.receive_json(), timeout=1.0)
                except asyncio.TimeoutError:
                    continue

                if msg.get("type") != "frame":
                    continue

                frame_bytes = base64.b64decode(msg["payload"])
                frame = cv2.imdecode(
                    np.frombuffer(frame_bytes, np.uint8), cv2.IMREAD_COLOR
                )

                lm, logical_inside_oval, show_hint, inside_ratio, no_face = get_landmarks_and_oval(frame)

                if lm is not None:
                    r0, g0, b0 = compute_skin_rgb(frame, lm)
                    baseline_rgb_samples.append((r0, g0, b0))

                res = predict_frame(frame)
                if res["valid"]:
                    passive_scores.append(res["confidence"])

                await ws.send_json(
                    {
                        "type": "frame_result",
                        "phase": "passive",
                        "confidence": res["confidence"],
                        "label": res["label"],
                        "oval": {
                            "inside": bool(logical_inside_oval),
                            "inside_ratio": float(inside_ratio),
                            "no_face": bool(no_face),
                            "show_hint": bool(show_hint),
                        },
                    }
                )

            avg_conf = float(np.mean(passive_scores)) if passive_scores else 0.0
            avg_label = "REAL" if avg_conf >= 0.5 else "FAKE"
            print(
                f"[PASSIVE {conn_id}] frames={len(passive_scores)} "
                f"avg={avg_conf:.3f} → {avg_label}"
            )
        else:
            print(f"[PASSIVE {conn_id}] Skipped (RUN_PASSIVE=False)")
            avg_conf = 0.0
            avg_label = "UNKNOWN"

        valid_frames = len(passive_scores)

        if baseline_rgb_samples:
            baseline_r, baseline_g, baseline_b = np.mean(
                np.array(baseline_rgb_samples), axis=0
            )
        else:
            baseline_r, baseline_g, baseline_b = 1.0, 1.0, 1.0

        # ───── FLASH  (always for p_passive ≥ 0.30; skip only for clear fake with enough frames) ─────
        if RUN_FLASH:
            # < 0.30 with enough frames → immediate FAKE, no flash, no active
            if valid_frames >= MIN_VALID_PASSIVE_FRAMES and avg_conf < PASSIVE_FAKE_THRESHOLD:
                final_label = "FAKE"
                final_conf = avg_conf
                print(
                    f"[RESULT {conn_id}] Passive strong fake (<{PASSIVE_FAKE_THRESHOLD:.2f}), "
                    f"frames={valid_frames}, avg={avg_conf:.3f}. No flash, exiting."
                )
                await ws.send_json(
                    {
                        "type": "final_result",
                        "label": final_label,
                        "confidence": float(final_conf),
                        "passed": [],
                        "flash_pass": False,
                        "flash_score": 0.0,
                        "flash_sequence": [],
                    }
                )
                return

            flash_sequence = random.sample(
                FLASH_COLORS, k=min(FLASH_COUNT, len(FLASH_COLORS))
            )

            await ws.send_json(
                {
                    "type": "phase",
                    "value": "flash",
                    "sequence": flash_sequence,
                    "flashDuration": FLASH_DURATION,
                    "gap": FLASH_GAP,
                }
            )
            print(f"[FLASH {conn_id}] sequence={flash_sequence}")

            samples_per_color = {c: [] for c in flash_sequence}
            seen_first_per_color = {c: False for c in flash_sequence}

            flash_timeout = time.time() + 15.0
            while time.time() < flash_timeout:
                try:
                    msg = await asyncio.wait_for(ws.receive_json(), timeout=2.0)
                except asyncio.TimeoutError:
                    continue

                mtype = msg.get("type")
                if mtype == "flash_done":
                    print(f"[FLASH {conn_id}] flash_done received")
                    break

                if mtype != "frame":
                    continue

                flash_id = msg.get("flash_id")
                if not flash_id:
                    continue

                color = flash_id.split("_")[0]
                if color not in samples_per_color:
                    continue

                frame_bytes = base64.b64decode(msg["payload"])
                frame = cv2.imdecode(
                    np.frombuffer(frame_bytes, np.uint8), cv2.IMREAD_COLOR
                )

                lm, _, _, _, no_face = get_landmarks_and_oval(frame)
                if lm is None or no_face:
                    continue

                if not seen_first_per_color[color]:
                    seen_first_per_color[color] = True
                    continue

                r, g, b = compute_skin_rgb(frame, lm)

                dR = (r - baseline_r) / max(1.0, baseline_r)
                dG = (g - baseline_g) / max(1.0, baseline_g)
                dB = (b - baseline_b) / max(1.0, baseline_b)

                samples_per_color[color].append((dR, dG, dB))

            total_flash_frames = sum(len(v) for v in samples_per_color.values())
            print(
                f"[FLASH {conn_id}] collected frames per color="
                f"{ {c: len(v) for c, v in samples_per_color.items()} }, "
                f"total={total_flash_frames}"
            )

            flash_pass_count = 0
            for color in flash_sequence:
                samples = samples_per_color.get(color, [])
                if not samples:
                    print(f"[FLASH {conn_id}] color {color}: NO SAMPLES → fail")
                    continue

                arr = np.array(samples)
                dR, dG, dB = np.median(arr, axis=0)
                print(
                    f"[FLASH {conn_id}] {color}: "
                    f"dR={dR:.3f}, dG={dG:.3f}, dB={dB:.3f}, n={len(samples)}"
                )

                passed = False
                if color == "RED":
                    passed = (
                        dR >= FLASH_MIN_DOMINANT_DELTA
                        and dR >= dG + FLASH_DOMINANT_MARGIN
                        and dR >= dB + FLASH_DOMINANT_MARGIN
                    )
                elif color == "GREEN":
                    passed = (
                        dG >= FLASH_MIN_DOMINANT_DELTA
                        and dG >= dR + FLASH_DOMINANT_MARGIN
                        and dG >= dB + FLASH_DOMINANT_MARGIN
                    )
                elif color == "BLUE":
                    passed = (
                        dB >= FLASH_MIN_DOMINANT_DELTA
                        and dB >= dR + FLASH_DOMINANT_MARGIN
                        and dB >= dG + FLASH_DOMINANT_MARGIN
                    )
                elif color == "WHITE":
                    inc_ok = dR > 0.08 and dG > 0.08 and dB > 0.08
                    balance = max(abs(dR - dG), abs(dR - dB), abs(dG - dB))
                    passed = inc_ok and balance < 0.10

                if passed:
                    flash_pass_count += 1
                    print(f"[FLASH {conn_id}] {color}: PASSED")
                else:
                    print(f"[FLASH {conn_id}] {color}: FAILED")

            total = max(1, len(flash_sequence))
            flash_score = flash_pass_count / float(total)
            flash_pass = flash_pass_count >= min(FLASH_MIN_PASSES, total)
            s_flash = soft_factor(flash_score)

            print(
                f"[FLASH {conn_id}] flash_pass={flash_pass}, "
                f"pass_count={flash_pass_count}, flash_score={flash_score:.3f}, "
                f"s_flash={s_flash:.3f}"
            )
        else:
            flash_sequence = []
            flash_score = 1.0
            flash_pass = True
            s_flash = 1.0

        # ───── DECISION: ACTIVE OR FINAL ─────
        if not RUN_ACTIVE:
            final_label = (
                "REAL"
                if (avg_conf >= PASSIVE_FAKE_THRESHOLD and flash_pass)
                else "FAKE"
            )
            final_conf = max(0.01, min(1.0, avg_conf * s_flash))
            await ws.send_json(
                {
                    "type": "final_result",
                    "label": final_label,
                    "confidence": float(final_conf),
                    "passed": [],
                    "flash_pass": bool(flash_pass),
                    "flash_score": float(flash_score),
                    "flash_sequence": flash_sequence,
                }
            )
            print(
                f"[RESULT {conn_id}] Passive+flash only (RUN_ACTIVE=False). "
                f"label={final_label} final_conf={final_conf:.3f}"
            )
            return

        need_active = False
        if avg_conf >= PASSIVE_STRONG_REAL:
            # > 0.65 → flash only; if flash fails → go active
            if not flash_pass or flash_score < FLASH_STRONG_THRESHOLD:
                need_active = True
        elif avg_conf >= PASSIVE_FAKE_THRESHOLD or valid_frames < MIN_VALID_PASSIVE_FRAMES:
            # 0.30–0.65 (or not enough frames) → flash first, then active if flash weak
            if not (flash_pass and flash_score >= FLASH_STRONG_THRESHOLD):
                need_active = True

        if not need_active:
            final_label = (
                "REAL"
                if (avg_conf >= PASSIVE_FAKE_THRESHOLD and flash_pass)
                else "FAKE"
            )
            final_conf = max(0.01, min(1.0, avg_conf * s_flash))
            await ws.send_json(
                {
                    "type": "final_result",
                    "label": final_label,
                    "confidence": float(final_conf),
                    "passed": [],
                    "flash_pass": bool(flash_pass),
                    "flash_score": float(flash_score),
                    "flash_sequence": flash_sequence,
                }
            )
            print(
                f"[RESULT {conn_id}] Passive+flash high-confidence, no active. "
                f"label={final_label} final_conf={final_conf:.3f}"
            )
            return

        # ───── ACTIVE (for flash endpoint) ─────
        selected = random.sample(ALL_ACTIONS, ACTIONS_TO_RUN)
        print(f"[TRANSITION {conn_id}] Starting active with actions={selected}")
        await ws.send_json(
            {
                "type": "phase",
                "value": "active",
                "challenges": selected,
                "count": len(selected),
                "info": (
                    f"Passive result: {avg_label} (conf={avg_conf:.3f}), "
                    f"flash_pass={flash_pass}, flash_score={flash_score:.3f}"
                ),
            }
        )
        await asyncio.sleep(1.0)

        for act in selected:
            if act == "BLINK":
                tracker = ActionTracker(act, min_frames=2, min_confidence=0.40)
            else:
                tracker = ActionTracker(act, min_frames=4, min_confidence=0.50)

            await ws.send_json(
                {
                    "type": "challenge_start",
                    "action": act,
                    "duration": CHALLENGE_DURATION,
                }
            )

            print(f"[ACTIVE {conn_id}] Started {act}")
            t0 = time.time()
            passed = False

            while time.time() - t0 < CHALLENGE_DURATION:
                try:
                    msg = await asyncio.wait_for(ws.receive_json(), timeout=1.0)
                except asyncio.TimeoutError:
                    continue
                except Exception as e:
                    if "disconnect" in str(e).lower():
                        print(f"[INFO {conn_id}] Client disconnected during {act}: {e}")
                        raise
                    print(f"[ERROR {conn_id}] Failed to receive frame during {act}: {e}")
                    continue

                if msg.get("type") != "frame":
                    print(
                        f"[WARN {conn_id}] Unexpected msg type during {act}: "
                        f"{msg.get('type')}"
                    )
                    continue

                try:
                    frame_bytes = base64.b64decode(msg["payload"])
                    frame = cv2.imdecode(
                        np.frombuffer(frame_bytes, np.uint8), cv2.IMREAD_COLOR
                    )

                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    lm = landmarks_detector.detect_landmarks(rgb)
                    if lm is None:
                        print(f"[WARN {conn_id}] No face during {act}")
                        continue

                    detected, conf, debug = verify_challenge(frame, lm, act)
                    tracker.update(detected, conf)

                    try:
                        await ws.send_json(
                            {
                                "type": "hint",
                                "phase": "active",
                                "code": f"{act}_pose",
                                "message": (
                                    f"{act} pitch={debug.get('pitch', 0.0):.2f}, "
                                    f"yaw={debug.get('yaw', 0.0):.2f}, "
                                    f"roll={debug.get('roll', 0.0):.2f}"
                                ),
                            }
                        )
                    except Exception:
                        pass

                    print(
                        f"[DEBUG {conn_id}] {act}: detected={detected} conf={conf:.3f}"
                    )
                except Exception as e:
                    print(f"[ERROR {conn_id}] Frame processing failed: {e}")
                    continue

                if tracker.is_confirmed():
                    actions_passed.append(act)
                    passed = True
                    print(
                        f"[ACTIVE {conn_id}] {act} PASSED in "
                        f"{round(time.time() - t0, 2)}s"
                    )
                    break

            await ws.send_json(
                {
                    "type": "challenge_result",
                    "action": act,
                    "status": "passed" if passed else "failed",
                    "time_used": round(time.time() - t0, 2),
                }
            )

        total_actions = len(selected)
        p_active = (
            float(len(actions_passed)) / float(total_actions) if total_actions > 0 else 0.0
        )
        s_active = soft_factor(p_active)
        final_conf_raw = avg_conf * s_flash * s_active
        final_conf = max(0.01, min(1.0, final_conf_raw))
        all_actions_passed = len(actions_passed) == total_actions and total_actions > 0

        
        # if active passes and (flash_pass OR reasonably good flash_score) and p_passive >= 0.30 → REAL
        if all_actions_passed and avg_conf >= PASSIVE_FAKE_THRESHOLD and (
            flash_pass or flash_score >= 0.5
        ):
            final_label = "REAL"
        else:
            final_label = "FAKE"

        await ws.send_json(
            {
                "type": "final_result",
                "label": final_label,
                "confidence": float(final_conf),
                "passed": actions_passed,
                "flash_pass": bool(flash_pass),
                "flash_score": float(flash_score),
                "flash_sequence": flash_sequence,
            }
        )
        print(
            f"[FINAL {conn_id}] label={final_label} "
            f"p_passive={avg_conf:.3f} p_active={p_active:.3f} "
            f"flash_score={flash_score:.3f} s_flash={s_flash:.3f} "
            f"s_active={s_active:.3f} final_conf={final_conf:.3f} "
            f"passed={actions_passed}"
        )

    except Exception as e:
        try:
            await ws.send_json({"type": "error", "detail": str(e)})
        except Exception:
            pass
        print(f"[ERROR {conn_id}]", e)
    finally:
        try:
            await ws.close()
        except Exception:
            pass
        print(f"[CLIENT {conn_id}] Disconnected (/ws/liveness_flash)")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("server_ws:app", host="0.0.0.0", port=6001, reload=True)
