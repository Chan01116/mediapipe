import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import time
from collections import Counter, deque
from dataclasses import dataclass, field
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
FRONT = "FRONT"
SIDE = "SIDE"

# Put a YouTube URL, direct video URL, or local video path here for testing.
# Leave empty to use the webcam.
SOURCE_PATH = "https://www.youtube.com/shorts/JzfEeZ-WYKE"
PLAYBACK_SPEED = 1.0
VOICE_FEEDBACK_ENABLED = True
VOICE_COOLDOWN_SECONDS = 2.8
VOICE_STABLE_FRAMES = 10
VIEW_MODE_OVERRIDE = "auto"
SET_TARGET_REPS = 10
REP_HISTORY_SIZE = 5
SMOOTHING_FRAMES = 8


def clamp(value, minimum, maximum):
    return max(minimum, min(value, maximum))


def average(values, default=0.0):
    return sum(values) / len(values) if values else default


def stddev(values, default=0.0):
    if len(values) < 2:
        return default
    return float(np.std(np.array(values, dtype=np.float32)))


def lerp_score(value, good_max, bad_min):
    if value <= good_max:
        return 100.0
    if value >= bad_min:
        return 0.0
    ratio = (bad_min - value) / max(bad_min - good_max, 1e-6)
    return 100.0 * ratio


def inverse_lerp_score(value, good_min, bad_max):
    if value >= good_min:
        return 100.0
    if value <= bad_max:
        return 0.0
    ratio = (value - bad_max) / max(good_min - bad_max, 1e-6)
    return 100.0 * ratio


def score_color(score):
    if score >= 85:
        return (64, 200, 108)
    if score >= 65:
        return (60, 188, 255)
    if score >= 45:
        return (0, 200, 255)
    return (62, 78, 255)


def to_point(landmarks, index):
    landmark = landmarks.landmark[index]
    return np.array([landmark.x, landmark.y], dtype=np.float32)


def to_depth(landmarks, index):
    return float(landmarks.landmark[index].z)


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
        "shoulder_z": to_depth(landmarks, shoulder_idx),
        "hip_z": to_depth(landmarks, hip_idx),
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


def detect_view_mode(left_metrics, right_metrics):
    shoulder_span = abs(left_metrics["shoulder"][0] - right_metrics["shoulder"][0])
    hip_span = abs(left_metrics["hip"][0] - right_metrics["hip"][0])
    depth_gap = abs(left_metrics["shoulder_z"] - right_metrics["shoulder_z"]) + abs(
        left_metrics["hip_z"] - right_metrics["hip_z"]
    )
    if shoulder_span > 0.16 and hip_span > 0.09 and depth_gap < 0.55:
        return FRONT
    return SIDE


def resolve_view_mode(left_metrics, right_metrics):
    override = VIEW_MODE_OVERRIDE.strip().lower()
    if override == "front":
        return FRONT
    if override == "side":
        return SIDE
    return detect_view_mode(left_metrics, right_metrics)


def build_raw_metrics(left_metrics, right_metrics, mode):
    dominant = left_metrics if left_metrics["visibility"] >= right_metrics["visibility"] else right_metrics
    ankle_gap = abs(left_metrics["ankle"][0] - right_metrics["ankle"][0])
    knee_gap = abs(left_metrics["knee"][0] - right_metrics["knee"][0])
    body_center_x = (left_metrics["hip"][0] + right_metrics["hip"][0]) / 2.0

    return {
        "mode": mode,
        "avg_knee_angle": (left_metrics["knee_angle"] + right_metrics["knee_angle"]) / 2.0,
        "avg_torso_tilt": (left_metrics["torso_tilt"] + right_metrics["torso_tilt"]) / 2.0,
        "knee_balance_gap": abs(left_metrics["knee_angle"] - right_metrics["knee_angle"]),
        "knee_gap_ratio": knee_gap / max(ankle_gap, 0.01),
        "side_knee_stack": abs(dominant["knee"][0] - dominant["ankle"][0]),
        "body_center_x": body_center_x,
        "dominant_side": LEFT if dominant is left_metrics else RIGHT,
        "left_knee_angle": left_metrics["knee_angle"],
        "right_knee_angle": right_metrics["knee_angle"],
    }


class FrameSmoother:
    def __init__(self, size):
        self.history = {
            "avg_knee_angle": deque(maxlen=size),
            "avg_torso_tilt": deque(maxlen=size),
            "knee_balance_gap": deque(maxlen=size),
            "knee_gap_ratio": deque(maxlen=size),
            "side_knee_stack": deque(maxlen=size),
            "body_center_x": deque(maxlen=size),
        }

    def update(self, raw_metrics):
        for key in self.history:
            self.history[key].append(float(raw_metrics[key]))

    def smoothed(self, raw_metrics):
        data = dict(raw_metrics)
        for key, values in self.history.items():
            data[key] = average(list(values), raw_metrics[key])
        data["knee_angle_std"] = stddev(self.history["avg_knee_angle"])
        data["torso_tilt_std"] = stddev(self.history["avg_torso_tilt"])
        data["center_shift_std"] = stddev(self.history["body_center_x"])
        return data


@dataclass
class EvaluationResult:
    mode: str
    overall_score: float
    grade: str
    category_scores: dict
    ordered_issues: list
    primary_voice: str
    highlights: dict


@dataclass
class RepReport:
    rep_index: int
    score: float
    grade: str
    mode: str
    issues: list = field(default_factory=list)


class SessionState:
    def __init__(self):
        self.total_reps = 0
        self.good_reps = 0
        self.best_score = 0.0
        self.set_index = 1
        self.set_reps = 0
        self.set_scores = []
        self.all_scores = []
        self.recent_reports = deque(maxlen=REP_HISTORY_SIZE)

    def add_report(self, report):
        self.total_reps += 1
        self.set_reps += 1
        self.best_score = max(self.best_score, report.score)
        self.all_scores.append(report.score)
        self.set_scores.append(report.score)
        if report.grade == "GOOD":
            self.good_reps += 1
        self.recent_reports.appendleft(report)

        completed_set = False
        completed_set_avg = 0.0
        if self.set_reps >= SET_TARGET_REPS:
            completed_set = True
            completed_set_avg = average(self.set_scores, 0.0)
            self.set_index += 1
            self.set_reps = 0
            self.set_scores = []
        return completed_set, completed_set_avg

    @property
    def average_score(self):
        return average(self.all_scores, 0.0)

    @property
    def current_set_average(self):
        return average(self.set_scores, 0.0)


class VoiceCoach:
    def __init__(self, enabled=True, cooldown_seconds=2.8, stable_frames=10):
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


class SquatRepTracker:
    def __init__(self):
        self.phase = "UP"
        self.min_knee_angle = 180.0
        self.score_samples = []
        self.issue_counter = Counter()
        self.mode_counter = Counter()
        self.last_grade = "OK"

    def start_down(self, knee_angle):
        self.phase = "DOWN"
        self.min_knee_angle = knee_angle
        self.score_samples = []
        self.issue_counter = Counter()
        self.mode_counter = Counter()

    def update_down(self, evaluation, knee_angle):
        self.min_knee_angle = min(self.min_knee_angle, knee_angle)
        self.score_samples.append(evaluation.overall_score)
        self.mode_counter[evaluation.mode] += 1
        for issue, _severity in evaluation.ordered_issues[:2]:
            self.issue_counter[issue] += 1

    def finalize(self, next_rep_index):
        score = average(self.score_samples, 0.0)
        grade = score_to_grade(score)
        self.last_grade = grade
        issues = [item for item, _count in self.issue_counter.most_common(3)]
        mode = self.mode_counter.most_common(1)[0][0] if self.mode_counter else FRONT
        report = RepReport(rep_index=next_rep_index, score=score, grade=grade, mode=mode, issues=issues)
        self.phase = "UP"
        self.min_knee_angle = 180.0
        self.score_samples = []
        self.issue_counter = Counter()
        self.mode_counter = Counter()
        return report


def score_to_grade(score):
    if score >= 85:
        return "GOOD"
    if score >= 65:
        return "OK"
    return "FIX"


def issue_voice_text(issue):
    mapping = {
        "Go lower for a full squat": "조금 더 내려가세요",
        "Keep your chest up": "가슴을 더 세우세요",
        "Push knees outward": "무릎을 바깥으로 밀어주세요",
        "Keep knees stacked over mid-foot": "무릎 위치를 발 가운데에 맞춰주세요",
        "Balance left and right sides": "좌우 균형을 맞춰주세요",
        "Move with more control": "조금 더 천천히 안정적으로 움직여주세요",
        "Great squat": "좋아요 좋은 스쿼트입니다",
        "Set complete": "좋아요 한 세트 완료했습니다",
    }
    return mapping.get(issue, issue)


def evaluate_front_view(metrics):
    category_scores = {
        "Depth": lerp_score(metrics["avg_knee_angle"], 98.0, 126.0),
        "Chest": lerp_score(metrics["avg_torso_tilt"], 18.0, 38.0),
        "Knees": max(0.0, 100.0 - abs(metrics["knee_gap_ratio"] - 1.0) * 180.0),
        "Balance": max(0.0, 100.0 - metrics["knee_balance_gap"] * 4.2),
        "Stability": max(
            0.0,
            100.0
            - metrics["knee_angle_std"] * 4.0
            - metrics["torso_tilt_std"] * 3.5
            - metrics["center_shift_std"] * 420.0,
        ),
    }

    issues = []
    if category_scores["Depth"] < 70:
        issues.append(("Go lower for a full squat", 100.0 - category_scores["Depth"]))
    if category_scores["Chest"] < 70:
        issues.append(("Keep your chest up", 100.0 - category_scores["Chest"]))
    if category_scores["Knees"] < 72:
        issues.append(("Push knees outward", 100.0 - category_scores["Knees"]))
    if category_scores["Balance"] < 75:
        issues.append(("Balance left and right sides", 100.0 - category_scores["Balance"]))
    if category_scores["Stability"] < 68:
        issues.append(("Move with more control", 100.0 - category_scores["Stability"]))
    return category_scores, issues


def evaluate_side_view(metrics):
    category_scores = {
        "Depth": lerp_score(metrics["avg_knee_angle"], 98.0, 126.0),
        "Chest": lerp_score(metrics["avg_torso_tilt"], 16.0, 34.0),
        "Knees": lerp_score(metrics["side_knee_stack"], 0.035, 0.12),
        "Balance": max(0.0, 100.0 - metrics["knee_balance_gap"] * 4.0),
        "Stability": max(
            0.0,
            100.0
            - metrics["knee_angle_std"] * 4.0
            - metrics["torso_tilt_std"] * 3.5
            - metrics["center_shift_std"] * 420.0,
        ),
    }

    issues = []
    if category_scores["Depth"] < 70:
        issues.append(("Go lower for a full squat", 100.0 - category_scores["Depth"]))
    if category_scores["Chest"] < 70:
        issues.append(("Keep your chest up", 100.0 - category_scores["Chest"]))
    if category_scores["Knees"] < 72:
        issues.append(("Keep knees stacked over mid-foot", 100.0 - category_scores["Knees"]))
    if category_scores["Balance"] < 75:
        issues.append(("Balance left and right sides", 100.0 - category_scores["Balance"]))
    if category_scores["Stability"] < 68:
        issues.append(("Move with more control", 100.0 - category_scores["Stability"]))
    return category_scores, issues


def evaluate_squat_form(metrics):
    if metrics["mode"] == FRONT:
        category_scores, issues = evaluate_front_view(metrics)
    else:
        category_scores, issues = evaluate_side_view(metrics)

    weighted_score = (
        category_scores["Depth"] * 0.25
        + category_scores["Chest"] * 0.25
        + category_scores["Knees"] * 0.20
        + category_scores["Balance"] * 0.20
        + category_scores["Stability"] * 0.10
    )
    overall_score = clamp(weighted_score, 0.0, 100.0)
    grade = score_to_grade(overall_score)

    ordered_issues = sorted(issues, key=lambda item: item[1], reverse=True)
    primary_voice = issue_voice_text(ordered_issues[0][0]) if ordered_issues else ""
    if not ordered_issues and overall_score >= 88:
        primary_voice = issue_voice_text("Great squat")

    highlights = {
        "knees": score_color(category_scores["Knees"]),
        "chest": score_color(category_scores["Chest"]),
        "depth": score_color(category_scores["Depth"]),
    }
    return EvaluationResult(
        mode=metrics["mode"],
        overall_score=overall_score,
        grade=grade,
        category_scores=category_scores,
        ordered_issues=ordered_issues,
        primary_voice=primary_voice,
        highlights=highlights,
    )


def draw_panel(image, lines, top_left, width=380, line_height=26):
    x, y = top_left
    panel_height = 18 + line_height * len(lines)
    overlay = image.copy()
    cv2.rectangle(overlay, (x, y), (x + width, y + panel_height), (20, 24, 32), -1)
    cv2.addWeighted(overlay, 0.80, image, 0.20, 0, image)

    for idx, line in enumerate(lines):
        cy = y + 28 + idx * line_height
        cv2.putText(
            image,
            line,
            (x + 14, cy),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            (244, 247, 250),
            2 if idx == 0 else 1,
            cv2.LINE_AA,
        )


def draw_progress_bar(image, label, value, max_value, top_left, size):
    x, y = top_left
    width, height = size
    ratio = 0.0 if max_value <= 0 else clamp(value / max_value, 0.0, 1.0)
    bar_color = score_color(ratio * 100.0)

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
    cv2.rectangle(image, (x, y), (x + int(width * ratio), y + height), bar_color, -1)


def draw_metric_cards(image, evaluation):
    x = image.shape[1] - 250
    y = 18
    for label, score in evaluation.category_scores.items():
        draw_progress_bar(image, label, score, 100.0, (x, y + 22), (210, 16))
        y += 46


def draw_recent_reports(image, reports):
    lines = ["Recent Reps"]
    if not reports:
        lines.append("No completed reps yet")
    else:
        for report in list(reports)[:REP_HISTORY_SIZE]:
            issues = ", ".join(report.issues[:2]) if report.issues else "Stable"
            lines.append(f"#{report.rep_index}  {report.grade}  {report.score:.0f}")
            lines.append(f"{report.mode}  |  {issues[:34]}")
    draw_panel(image, lines, (18, 210), width=380, line_height=22)


def draw_highlight_points(image, left_metrics, right_metrics, evaluation):
    for point in (left_metrics["shoulder"], right_metrics["shoulder"]):
        px = int(point[0] * image.shape[1])
        py = int(point[1] * image.shape[0])
        cv2.circle(image, (px, py), 7, evaluation.highlights["chest"], -1)

    for point in (left_metrics["knee"], right_metrics["knee"]):
        px = int(point[0] * image.shape[1])
        py = int(point[1] * image.shape[0])
        cv2.circle(image, (px, py), 8, evaluation.highlights["knees"], -1)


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


def format_issue_text(issues):
    return [issue for issue, _severity in issues[:3]] if issues else ["Form looks stable"]


def main():
    source = resolve_source(SOURCE_PATH)
    capture = cv2.VideoCapture(source["capture_source"])
    if not capture.isOpened():
        raise RuntimeError(f"Could not open source: {source['display_name']}")

    frame_interval = 1.0 / max(source_fps(capture, source["is_webcam"]) * PLAYBACK_SPEED, 1e-6)
    next_frame_at = time.perf_counter()

    fps = 0.0
    frame_counter = 0
    fps_started_at = time.time()

    smoother = FrameSmoother(SMOOTHING_FRAMES)
    rep_tracker = SquatRepTracker()
    session = SessionState()
    voice_coach = VoiceCoach(
        enabled=VOICE_FEEDBACK_ENABLED,
        cooldown_seconds=VOICE_COOLDOWN_SECONDS,
        stable_frames=VOICE_STABLE_FRAMES,
    )
    latest_evaluation = None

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

            coach_lines = [
                f"Squat Coach  |  Reps: {session.total_reps}",
                f"Set {session.set_index}  |  Set reps: {session.set_reps}/{SET_TARGET_REPS}",
                "Keys: q quit, r reset session",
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
                    mode = resolve_view_mode(left_metrics, right_metrics)
                    raw_metrics = build_raw_metrics(left_metrics, right_metrics, mode)
                    smoother.update(raw_metrics)
                    smoothed_metrics = smoother.smoothed(raw_metrics)
                    latest_evaluation = evaluate_squat_form(smoothed_metrics)

                    knee_angle = smoothed_metrics["avg_knee_angle"]
                    if rep_tracker.phase == "UP":
                        if knee_angle < 118:
                            rep_tracker.start_down(knee_angle)
                    else:
                        rep_tracker.update_down(latest_evaluation, knee_angle)
                        if knee_angle > 156:
                            if rep_tracker.min_knee_angle < 106:
                                report = rep_tracker.finalize(session.total_reps + 1)
                                completed_set, completed_set_avg = session.add_report(report)
                                if report.grade == "GOOD":
                                    voice_coach.update(issue_voice_text("Great squat"))
                                if completed_set:
                                    voice_coach.update(
                                        f"{issue_voice_text('Set complete')} 평균 점수 {completed_set_avg:.0f}점 입니다"
                                    )
                            else:
                                rep_tracker.phase = "UP"
                                rep_tracker.min_knee_angle = 180.0
                                rep_tracker.score_samples = []
                                rep_tracker.issue_counter = Counter()
                                rep_tracker.mode_counter = Counter()

                    if rep_tracker.phase == "DOWN":
                        voice_coach.update(latest_evaluation.primary_voice)

                    issue_lines = format_issue_text(latest_evaluation.ordered_issues)
                    coach_lines = [
                        f"Squat Coach  |  Reps: {session.total_reps}",
                        f"Mode: {latest_evaluation.mode}  |  Phase: {rep_tracker.phase}",
                        f"Form score: {latest_evaluation.overall_score:.0f}  |  Grade: {latest_evaluation.grade}",
                        f"Avg knee: {smoothed_metrics['avg_knee_angle']:.0f} deg",
                        f"Torso tilt: {smoothed_metrics['avg_torso_tilt']:.0f} deg",
                    ]
                    coach_lines.extend(issue_lines)
                    coach_lines.append(f"Session avg: {session.average_score:.0f}")

                    draw_progress_bar(
                        frame,
                        "Depth",
                        latest_evaluation.category_scores["Depth"],
                        100.0,
                        (22, frame.shape[0] - 96),
                        (220, 20),
                    )
                    draw_progress_bar(
                        frame,
                        "Chest",
                        latest_evaluation.category_scores["Chest"],
                        100.0,
                        (22, frame.shape[0] - 62),
                        (220, 20),
                    )
                    draw_progress_bar(
                        frame,
                        "Form",
                        latest_evaluation.overall_score,
                        100.0,
                        (22, frame.shape[0] - 28),
                        (220, 20),
                    )
                    draw_metric_cards(frame, latest_evaluation)
                    draw_recent_reports(frame, session.recent_reports)
                    draw_highlight_points(frame, left_metrics, right_metrics, latest_evaluation)

                    cv2.putText(
                        frame,
                        f"L knee {smoothed_metrics['left_knee_angle']:.0f}",
                        (frame.shape[1] - 160, 274),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.58,
                        (255, 255, 255),
                        2,
                        cv2.LINE_AA,
                    )
                    cv2.putText(
                        frame,
                        f"R knee {smoothed_metrics['right_knee_angle']:.0f}",
                        (frame.shape[1] - 160, 302),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.58,
                        (255, 255, 255),
                        2,
                        cv2.LINE_AA,
                    )
                else:
                    coach_lines = [
                        "Squat Coach",
                        "Move back so hips, knees, and ankles are visible",
                        "Keys: q quit, r reset session",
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
            coach_lines.append("Voice: on" if voice_coach.enabled else "Voice: off")
            coach_lines.append(
                "Source: webcam" if source["is_webcam"] else f"Source: {source['display_name'][:38]}"
            )
            draw_panel(frame, coach_lines, (18, 18))

            stat_lines = [
                "Session Stats",
                f"Best score: {session.best_score:.0f}",
                f"Current set avg: {session.current_set_average:.0f}",
                f"Good reps: {session.good_reps}",
                f"View mode: {VIEW_MODE_OVERRIDE.upper() if VIEW_MODE_OVERRIDE != 'auto' else 'AUTO'}",
            ]
            draw_panel(frame, stat_lines, (frame.shape[1] - 280, frame.shape[0] - 180), width=250, line_height=24)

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
            if key == ord("r"):
                smoother = FrameSmoother(SMOOTHING_FRAMES)
                rep_tracker = SquatRepTracker()
                session = SessionState()
                latest_evaluation = None

    capture.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
