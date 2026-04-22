import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import time
from collections import deque
from pathlib import Path
from urllib.parse import urlparse


def ensure_local_python():
    local_python = Path(__file__).resolve().parent / ".conda" / "bin" / "python"
    if not local_python.exists():
        return

    current_python = Path(sys.executable).resolve()
    if current_python == local_python.resolve():
        return

    spec = importlib.util.find_spec("mediapipe")
    if spec is not None:
        return

    os.execv(str(local_python), [str(local_python), *sys.argv])


ensure_local_python()

cache_dir = Path(".mplcache")
cache_dir.mkdir(exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(cache_dir.resolve()))

import cv2
import mediapipe as mp
import numpy as np


mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles
mp_pose = mp.solutions.pose

LEFT = "left"
RIGHT = "right"

# Put a YouTube URL, direct video URL, or local video path here for testing.
# Leave empty to use the webcam.
SOURCE_PATH = "https://www.youtube.com/shorts/JzfEeZ-WYKE"
PLAYBACK_SPEED = 1.0
VOICE_FEEDBACK_ENABLED = True
VOICE_COOLDOWN_SECONDS = 2.8
VOICE_STABLE_FRAMES = 12


def to_point(landmarks, index):
    landmark = landmarks.landmark[index]
    return np.array([landmark.x, landmark.y], dtype=np.float32)


def visibility(landmarks, index):
    return landmarks.landmark[index].visibility


def angle_deg(a, b, c):
    ba = a - b
    bc = c - b
    denominator = np.linalg.norm(ba) * np.linalg.norm(bc)
    if denominator == 0:
        return 0.0
    cosine = float(np.clip(np.dot(ba, bc) / denominator, -1.0, 1.0))
    return math.degrees(math.acos(cosine))


def torso_tilt_deg(shoulder, hip):
    dx = float(shoulder[0] - hip[0])
    dy = float(hip[1] - shoulder[1])
    if dy == 0:
        return 90.0
    return math.degrees(math.atan2(abs(dx), abs(dy)))


def side_metrics(landmarks, side):
    if side == LEFT:
        shoulder_idx = mp_pose.PoseLandmark.LEFT_SHOULDER.value
        hip_idx = mp_pose.PoseLandmark.LEFT_HIP.value
        knee_idx = mp_pose.PoseLandmark.LEFT_KNEE.value
        ankle_idx = mp_pose.PoseLandmark.LEFT_ANKLE.value
    else:
        shoulder_idx = mp_pose.PoseLandmark.RIGHT_SHOULDER.value
        hip_idx = mp_pose.PoseLandmark.RIGHT_HIP.value
        knee_idx = mp_pose.PoseLandmark.RIGHT_KNEE.value
        ankle_idx = mp_pose.PoseLandmark.RIGHT_ANKLE.value

    shoulder = to_point(landmarks, shoulder_idx)
    hip = to_point(landmarks, hip_idx)
    knee = to_point(landmarks, knee_idx)
    ankle = to_point(landmarks, ankle_idx)
    return {
        "shoulder": shoulder,
        "hip": hip,
        "knee": knee,
        "ankle": ankle,
        "knee_angle": angle_deg(hip, knee, ankle),
        "hip_angle": angle_deg(shoulder, hip, knee),
        "torso_tilt": torso_tilt_deg(shoulder, hip),
        "visibility": (
            visibility(landmarks, shoulder_idx)
            + visibility(landmarks, hip_idx)
            + visibility(landmarks, knee_idx)
            + visibility(landmarks, ankle_idx)
        )
        / 4.0,
    }


def posture_feedback(left_metrics, right_metrics):
    messages = []
    avg_knee_angle = (left_metrics["knee_angle"] + right_metrics["knee_angle"]) / 2.0
    avg_torso_tilt = (left_metrics["torso_tilt"] + right_metrics["torso_tilt"]) / 2.0
    knee_gap = abs(left_metrics["knee"][0] - right_metrics["knee"][0])
    ankle_gap = abs(left_metrics["ankle"][0] - right_metrics["ankle"][0])

    if avg_knee_angle > 110:
        messages.append("Go lower for a full squat")
    if avg_torso_tilt > 32:
        messages.append("Keep your chest up")
    if ankle_gap > 0 and knee_gap / ankle_gap < 0.65:
        messages.append("Push knees outward")
    if abs(left_metrics["knee_angle"] - right_metrics["knee_angle"]) > 14:
        messages.append("Balance left and right sides")

    return messages[:3]


def feedback_to_score(messages):
    score = 100
    penalties = {
        "Go lower for a full squat": 25,
        "Keep your chest up": 20,
        "Push knees outward": 18,
        "Balance left and right sides": 12,
    }
    for message in messages:
        score -= penalties.get(message, 10)
    return max(0, min(score, 100))


def score_to_grade(score):
    if score >= 85:
        return "GOOD"
    if score >= 65:
        return "OK"
    return "FIX"


def message_to_voice(message):
    mapping = {
        "Go lower for a full squat": "조금 더 내려가세요",
        "Keep your chest up": "가슴을 더 세우세요",
        "Push knees outward": "무릎을 바깥으로 밀어주세요",
        "Balance left and right sides": "좌우 균형을 맞춰주세요",
        "Form looks stable": "좋아요 자세를 유지하세요",
        "Great squat": "좋아요 좋은 스쿼트입니다",
    }
    return mapping.get(message, message)


class VoiceCoach:
    def __init__(self, enabled=True, cooldown_seconds=2.8, stable_frames=12):
        self.enabled = enabled and shutil.which("say") is not None
        self.cooldown_seconds = cooldown_seconds
        self.stable_frames = stable_frames
        self.last_spoken_text = ""
        self.last_spoken_at = 0.0
        self.current_candidate = ""
        self.candidate_count = 0
        self.process = None

    def update(self, text):
        if not self.enabled or not text:
            return

        if text == self.current_candidate:
            self.candidate_count += 1
        else:
            self.current_candidate = text
            self.candidate_count = 1

        if self.candidate_count < self.stable_frames:
            return

        now = time.time()
        if text == self.last_spoken_text and now - self.last_spoken_at < self.cooldown_seconds * 1.5:
            return
        if now - self.last_spoken_at < self.cooldown_seconds:
            return

        if self.process and self.process.poll() is None:
            return

        self.process = subprocess.Popen(
            ["/usr/bin/say", text],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        self.last_spoken_text = text
        self.last_spoken_at = now


def draw_panel(image, lines, top_left, width=360, line_height=26):
    x, y = top_left
    panel_height = 18 + line_height * len(lines)
    overlay = image.copy()
    cv2.rectangle(overlay, (x, y), (x + width, y + panel_height), (20, 24, 32), -1)
    cv2.addWeighted(overlay, 0.78, image, 0.22, 0, image)

    for idx, line in enumerate(lines):
        cy = y + 28 + idx * line_height
        cv2.putText(
            image,
            line,
            (x + 14, cy),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (244, 247, 250),
            2 if idx == 0 else 1,
            cv2.LINE_AA,
        )


def draw_progress_bar(image, label, value, max_value, top_left, size):
    x, y = top_left
    width, height = size
    ratio = 0.0 if max_value <= 0 else max(0.0, min(value / max_value, 1.0))

    cv2.putText(
        image,
        label,
        (x, y - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        (230, 230, 230),
        1,
        cv2.LINE_AA,
    )
    cv2.rectangle(image, (x, y), (x + width, y + height), (70, 76, 90), 2)
    cv2.rectangle(image, (x, y), (x + int(width * ratio), y + height), (58, 214, 122), -1)


def is_youtube_url(value):
    parsed = urlparse(value)
    host = parsed.netloc.lower()
    return any(domain in host for domain in ("youtube.com", "youtu.be"))


def choose_stream_url(info):
    if "url" in info and info["url"]:
        return info["url"]

    formats = info.get("formats") or []
    candidates = []
    for fmt in formats:
        stream_url = fmt.get("url")
        if not stream_url:
            continue

        vcodec = fmt.get("vcodec")
        acodec = fmt.get("acodec")
        height = fmt.get("height") or 0
        preference = fmt.get("preference") or 0
        score = (
            1 if vcodec and vcodec != "none" else 0,
            1 if acodec and acodec != "none" else 0,
            preference,
            height,
        )
        candidates.append((score, stream_url))

    if not candidates:
        raise RuntimeError("No playable stream URL found in yt-dlp metadata.")

    candidates.sort(reverse=True)
    return candidates[0][1]


def extract_with_yt_dlp_module(value):
    from yt_dlp import YoutubeDL

    options = {
        "quiet": True,
        "no_warnings": True,
        "format": "best[ext=mp4]/best",
    }
    with YoutubeDL(options) as ydl:
        info = ydl.extract_info(value, download=False)
    return choose_stream_url(info)


def extract_with_yt_dlp_binary(value):
    binary = shutil.which("yt-dlp")
    if binary is None:
        return None

    command = [
        binary,
        "-J",
        "--no-warnings",
        "-f",
        "best[ext=mp4]/best",
        value,
    ]
    completed = subprocess.run(
        command,
        check=True,
        capture_output=True,
        text=True,
    )
    info = json.loads(completed.stdout)
    return choose_stream_url(info)


def resolve_source(value):
    raw_value = value.strip()
    if not raw_value:
        return {"capture_source": 0, "is_webcam": True, "display_name": "Webcam"}

    maybe_local = Path(raw_value)
    if maybe_local.exists():
        return {
            "capture_source": str(maybe_local.resolve()),
            "is_webcam": False,
            "display_name": str(maybe_local.resolve()),
        }

    parsed = urlparse(raw_value)
    if parsed.scheme in ("http", "https") and is_youtube_url(raw_value):
        try:
            stream_url = extract_with_yt_dlp_module(raw_value)
        except ImportError:
            stream_url = extract_with_yt_dlp_binary(raw_value)
            if stream_url is None:
                raise RuntimeError(
                    "YouTube URLs need yt-dlp. Install it with "
                    "`./.conda/bin/python -m pip install yt-dlp`."
                )
        return {
            "capture_source": stream_url,
            "is_webcam": False,
            "display_name": raw_value,
        }

    if parsed.scheme in ("http", "https"):
        return {
            "capture_source": raw_value,
            "is_webcam": False,
            "display_name": raw_value,
        }

    raise RuntimeError(
        "Set SOURCE_PATH to a YouTube URL, direct video URL, local file path, or leave it empty for webcam."
    )


def source_fps(capture, is_webcam):
    if is_webcam:
        return 30.0
    value = capture.get(cv2.CAP_PROP_FPS)
    if value and 1.0 < value < 240.0:
        return float(value)
    return 30.0


def main():
    source = resolve_source(SOURCE_PATH)
    capture = cv2.VideoCapture(source["capture_source"])
    if not capture.isOpened():
        raise RuntimeError(f"Could not open source: {source['display_name']}")

    frame_interval = 1.0 / max(source_fps(capture, source["is_webcam"]) * PLAYBACK_SPEED, 1e-6)
    next_frame_at = time.perf_counter()

    phase = "UP"
    squat_count = 0
    min_knee_angle_in_rep = 180.0
    fps = 0.0
    frame_counter = 0
    fps_started_at = time.time()
    feedback_history = deque(maxlen=6)
    score_history = deque(maxlen=8)
    voice_coach = VoiceCoach(
        enabled=VOICE_FEEDBACK_ENABLED,
        cooldown_seconds=VOICE_COOLDOWN_SECONDS,
        stable_frames=VOICE_STABLE_FRAMES,
    )

    with mp_pose.Pose(
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
        model_complexity=1,
    ) as pose:
        while capture.isOpened():
            ok, frame = capture.read()
            if not ok:
                if source["is_webcam"]:
                    continue
                break

            if source["is_webcam"]:
                frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb_frame.flags.writeable = False
            results = pose.process(rgb_frame)
            rgb_frame.flags.writeable = True

            coach_lines = [
                "Squat Coach",
                "Stand where your full body is visible",
                "Keys: q quit",
            ]

            if results.pose_landmarks:
                mp_drawing.draw_landmarks(
                    frame,
                    results.pose_landmarks,
                    mp_pose.POSE_CONNECTIONS,
                    landmark_drawing_spec=mp_drawing_styles.get_default_pose_landmarks_style(),
                )

                left_metrics = side_metrics(results.pose_landmarks, LEFT)
                right_metrics = side_metrics(results.pose_landmarks, RIGHT)
                pose_visible = min(left_metrics["visibility"], right_metrics["visibility"]) > 0.45

                if pose_visible:
                    avg_knee_angle = (left_metrics["knee_angle"] + right_metrics["knee_angle"]) / 2.0
                    avg_torso_tilt = (left_metrics["torso_tilt"] + right_metrics["torso_tilt"]) / 2.0

                    if phase == "UP":
                        min_knee_angle_in_rep = min(min_knee_angle_in_rep, avg_knee_angle)
                        if avg_knee_angle < 118:
                            phase = "DOWN"
                            min_knee_angle_in_rep = avg_knee_angle
                    else:
                        min_knee_angle_in_rep = min(min_knee_angle_in_rep, avg_knee_angle)
                        if avg_knee_angle > 156:
                            if min_knee_angle_in_rep < 100:
                                squat_count += 1
                            phase = "UP"
                            min_knee_angle_in_rep = 180.0

                    if phase == "DOWN":
                        feedback_history.extend(posture_feedback(left_metrics, right_metrics))

                    unique_feedback = []
                    for message in reversed(feedback_history):
                        if message not in unique_feedback:
                            unique_feedback.append(message)
                    unique_feedback = list(reversed(unique_feedback[-3:]))
                    score = feedback_to_score(unique_feedback)
                    score_history.append(score)
                    avg_score = sum(score_history) / len(score_history)
                    grade = score_to_grade(avg_score)

                    coach_lines = [
                        f"Squat Coach  |  Count: {squat_count}",
                        f"Phase: {phase}  |  Avg knee: {avg_knee_angle:.0f} deg",
                        f"Torso tilt: {avg_torso_tilt:.0f} deg",
                        f"Form score: {avg_score:.0f}  |  Grade: {grade}",
                    ]
                    if unique_feedback:
                        coach_lines.extend(unique_feedback)
                    else:
                        coach_lines.append("Form looks stable")

                    if phase == "DOWN" and unique_feedback:
                        voice_coach.update(message_to_voice(unique_feedback[0]))
                    elif phase == "UP" and avg_score >= 85:
                        voice_coach.update(message_to_voice("Great squat"))

                    depth_score = max(0.0, min((180.0 - avg_knee_angle) / 100.0, 1.0))
                    draw_progress_bar(frame, "Depth", depth_score, 1.0, (22, frame.shape[0] - 88), (260, 22))
                    draw_progress_bar(
                        frame,
                        "Chest",
                        max(0.0, 1.0 - avg_torso_tilt / 45.0),
                        1.0,
                        (22, frame.shape[0] - 42),
                        (260, 22),
                    )
                    draw_progress_bar(
                        frame,
                        "Form",
                        avg_score,
                        100.0,
                        (310, frame.shape[0] - 42),
                        (220, 22),
                    )

                    cv2.putText(
                        frame,
                        f"L knee {left_metrics['knee_angle']:.0f}",
                        (frame.shape[1] - 180, 38),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.62,
                        (255, 255, 255),
                        2,
                        cv2.LINE_AA,
                    )
                    cv2.putText(
                        frame,
                        f"R knee {right_metrics['knee_angle']:.0f}",
                        (frame.shape[1] - 180, 68),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.62,
                        (255, 255, 255),
                        2,
                        cv2.LINE_AA,
                    )
                else:
                    coach_lines = [
                        "Squat Coach",
                        "Move back so hips, knees, and ankles are visible",
                        "Keys: q quit",
                    ]
            else:
                coach_lines = [
                    "Squat Coach",
                    "No pose detected",
                    "Step into frame and keep your body visible",
                ]

            frame_counter += 1
            elapsed = time.time() - fps_started_at
            if elapsed >= 0.5:
                fps = frame_counter / elapsed
                frame_counter = 0
                fps_started_at = time.time()

            coach_lines.append(f"FPS: {fps:.1f}")
            coach_lines.append(
                "Source: webcam" if source["is_webcam"] else f"Source: {source['display_name'][:42]}"
            )
            coach_lines.append(
                "Voice: on" if voice_coach.enabled else "Voice: off"
            )
            draw_panel(frame, coach_lines, (18, 18))

            cv2.imshow("Squat Posture Coach", frame)
            if source["is_webcam"]:
                wait_ms = 1
            else:
                next_frame_at += frame_interval
                wait_seconds = next_frame_at - time.perf_counter()
                if wait_seconds < -frame_interval:
                    next_frame_at = time.perf_counter()
                    wait_seconds = 0.001
                wait_ms = max(1, int(wait_seconds * 1000))
            key = cv2.waitKey(wait_ms) & 0xFF
            if key in (27, ord("q")):
                break

    capture.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
