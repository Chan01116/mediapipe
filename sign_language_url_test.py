import argparse
import importlib.util
import json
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

import cv2

from sign_language_prototype import (
    LiveClassifier,
    TemplateStore,
    draw_status_box,
    extract_frame_embedding,
    mp,
    mp_drawing,
    mp_holistic,
)

# Put a test video URL or local file path here for quick runs.
# Example:
# SOURCE_PATH = "https://www.youtube.com/watch?v=VIDEO_ID"
# SOURCE_PATH = "/Users/chan/Downloads/test.mp4"
SOURCE_PATH = "https://www.youtube.com/watch?v=0voODX12dPw"
PLAYBACK_SPEED = 1.0
SUBTITLE_HOLD_SECONDS = 1.8


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Run the sign-language prototype against a video URL, local file, "
            "or YouTube URL."
        )
    )
    parser.add_argument(
        "--url",
        default="",
        help="Video URL, local file path, or YouTube URL to test.",
    )
    parser.add_argument(
        "--labels",
        type=str,
        default="sign_1,sign_2,sign_3",
        help="Comma separated sign labels already registered in the templates file.",
    )
    parser.add_argument(
        "--templates",
        type=Path,
        default=Path("sign_templates.json"),
        help="Path to the saved template JSON file.",
    )
    parser.add_argument(
        "--window",
        type=int,
        default=24,
        help="Number of recent frames used for live matching.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.42,
        help="Maximum average distance accepted as a sign match.",
    )
    parser.add_argument(
        "--loop",
        action="store_true",
        help="Loop the source when the video ends.",
    )
    return parser.parse_args()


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

        # Prefer streams that definitely contain video and have a reasonable size.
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


def extract_with_yt_dlp(value):
    try:
        return extract_with_yt_dlp_module(value)
    except ImportError:
        stream_url = extract_with_yt_dlp_binary(value)
        if stream_url is not None:
            return stream_url
        raise RuntimeError(
            "YouTube URLs need yt-dlp. Install it in this environment with "
            "`./.conda/bin/python -m pip install yt-dlp` or install the "
            "`yt-dlp` command, then try again."
        )
    except Exception as exc:
        raise RuntimeError(f"yt-dlp could not resolve the YouTube URL: {exc}") from exc


def resolve_source(value):
    maybe_local = Path(value)
    if maybe_local.exists():
        return str(maybe_local.resolve())

    parsed = urlparse(value)
    if parsed.scheme in ("http", "https") and not is_youtube_url(value):
        return value

    if parsed.scheme in ("http", "https") and is_youtube_url(value):
        return extract_with_yt_dlp(value)

    raise RuntimeError(
        "Unsupported source. Pass a local video path, a direct mp4/m3u8 URL, "
        "or a YouTube URL."
    )


def open_capture(source):
    capture = cv2.VideoCapture(source)
    if capture.isOpened():
        return capture

    raise RuntimeError(
        "Could not open the resolved source. If this is a YouTube URL, "
        "install yt-dlp first. If this is a direct URL, test that the URL "
        "actually points to a playable video stream."
    )


def get_source_fps(capture):
    value = capture.get(cv2.CAP_PROP_FPS)
    if value and value > 1.0 and value < 240.0:
        return float(value)
    return 30.0


def draw_subtitle(frame, text):
    if not text:
        return

    font = cv2.FONT_HERSHEY_DUPLEX
    scale = 0.95
    thickness = 2
    (text_width, text_height), baseline = cv2.getTextSize(text, font, scale, thickness)
    padding_x = 20
    padding_y = 14
    box_width = text_width + padding_x * 2
    box_height = text_height + baseline + padding_y * 2
    x1 = max(16, (frame.shape[1] - box_width) // 2)
    y1 = frame.shape[0] - box_height - 18
    x2 = min(frame.shape[1] - 16, x1 + box_width)
    y2 = min(frame.shape[0] - 18, y1 + box_height)

    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)
    text_x = x1 + padding_x
    text_y = y1 + padding_y + text_height
    cv2.putText(frame, text, (text_x, text_y), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)


def main():
    args = parse_args()
    labels = [label.strip() for label in args.labels.split(",") if label.strip()]
    if not labels:
        raise ValueError("At least one label is required.")

    source_value = args.url.strip() or SOURCE_PATH.strip()
    if not source_value:
        raise RuntimeError(
            "Set SOURCE_PATH in sign_language_url_test.py or pass --url."
        )

    store = TemplateStore(args.templates, labels, args.window)
    classifier = LiveClassifier(store, args.threshold)
    has_templates = any(store.counts().values())

    resolved_source = resolve_source(source_value)
    capture = open_capture(resolved_source)
    source_fps = get_source_fps(capture)
    frame_interval = 1.0 / max(source_fps * PLAYBACK_SPEED, 1e-6)

    live_frames = deque(maxlen=args.window)
    fps = 0.0
    frame_counter = 0
    fps_started_at = cv2.getTickCount()
    subtitle_text = ""
    subtitle_expires_at = 0.0
    next_frame_at = time.perf_counter()

    with mp_holistic.Holistic(
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
        model_complexity=1,
        refine_face_landmarks=False,
    ) as holistic:
        while True:
            ok, frame = capture.read()
            if not ok:
                if args.loop:
                    capture.release()
                    capture = open_capture(resolved_source)
                    source_fps = get_source_fps(capture)
                    frame_interval = 1.0 / max(source_fps * PLAYBACK_SPEED, 1e-6)
                    next_frame_at = time.perf_counter()
                    continue
                break

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb_frame.flags.writeable = False
            results = holistic.process(rgb_frame)
            embedding = extract_frame_embedding(results)
            live_frames.append(embedding)

            predicted_label, best_distance = classifier.predict(list(live_frames))

            mp_drawing.draw_landmarks(
                frame,
                results.pose_landmarks,
                mp_holistic.POSE_CONNECTIONS,
                landmark_drawing_spec=mp.solutions.drawing_styles.get_default_pose_landmarks_style(),
            )
            mp_drawing.draw_landmarks(
                frame,
                results.left_hand_landmarks,
                mp_holistic.HAND_CONNECTIONS,
            )
            mp_drawing.draw_landmarks(
                frame,
                results.right_hand_landmarks,
                mp_holistic.HAND_CONNECTIONS,
            )

            frame_counter += 1
            elapsed_ticks = cv2.getTickCount() - fps_started_at
            elapsed_seconds = elapsed_ticks / cv2.getTickFrequency()
            if elapsed_seconds >= 0.5:
                fps = frame_counter / elapsed_seconds
                fps_started_at = cv2.getTickCount()
                frame_counter = 0

            template_count = sum(store.counts().values())
            lines = [
                f"Source: {source_value[:70]}",
                f"Templates loaded: {template_count}",
                f"Frames in buffer: {len(live_frames)} / {args.window}",
                f"FPS: {fps:.1f}",
            ]

            if not has_templates:
                lines.append("Prediction: disabled (record templates first)")
            elif predicted_label:
                confidence = max(0.0, 1.0 - (best_distance / max(args.threshold, 1e-6)))
                lines.append(f"Prediction: {predicted_label} ({confidence:.2f})")
                subtitle_text = predicted_label
                subtitle_expires_at = time.perf_counter() + SUBTITLE_HOLD_SECONDS
            else:
                distance_text = "--" if best_distance is None else f"{best_distance:.3f}"
                lines.append(f"Prediction: ... (distance {distance_text})")

            lines.append(f"Source FPS: {source_fps:.1f}")
            lines.append("Audio: OpenCV window does not play sound")
            lines.append("Keys: q quit")
            draw_status_box(frame, lines)

            if time.perf_counter() <= subtitle_expires_at:
                draw_subtitle(frame, subtitle_text)

            cv2.imshow("Sign Language URL Test", frame)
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
