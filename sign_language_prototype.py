import argparse
import importlib.util
import json
import os
import sys
import time
from collections import Counter, deque
from pathlib import Path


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
mp_holistic = mp.solutions.holistic

POSE_IDS = [
    mp_holistic.PoseLandmark.LEFT_SHOULDER.value,
    mp_holistic.PoseLandmark.RIGHT_SHOULDER.value,
    mp_holistic.PoseLandmark.LEFT_ELBOW.value,
    mp_holistic.PoseLandmark.RIGHT_ELBOW.value,
    mp_holistic.PoseLandmark.LEFT_WRIST.value,
    mp_holistic.PoseLandmark.RIGHT_WRIST.value,
]
FACE_IDS = [61, 291, 13, 14, 70, 300, 105, 334]
MIN_TEMPLATE_FRAMES = 12


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "MediaPipe based sign-language prototype. "
            "Record a few sign samples and run live matching."
        )
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Camera index passed to OpenCV VideoCapture.",
    )
    parser.add_argument(
        "--labels",
        type=str,
        default="sign_1,sign_2,sign_3",
        help="Comma separated sign labels to register in the prototype.",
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
    return parser.parse_args()


def safe_landmark_triplet(landmarks, index):
    if landmarks is None or index >= len(landmarks.landmark):
        return [0.0, 0.0, 0.0]

    landmark = landmarks.landmark[index]
    return [landmark.x, landmark.y, landmark.z]


def get_origin_and_scale(results):
    pose = results.pose_landmarks
    if pose is None:
        return np.array([0.5, 0.5, 0.0], dtype=np.float32), 1.0

    left = np.array(safe_landmark_triplet(pose, mp_holistic.PoseLandmark.LEFT_SHOULDER.value))
    right = np.array(safe_landmark_triplet(pose, mp_holistic.PoseLandmark.RIGHT_SHOULDER.value))

    shoulder_distance = np.linalg.norm(left[:2] - right[:2])
    scale = float(max(shoulder_distance, 0.05))
    origin = ((left + right) / 2.0).astype(np.float32)
    return origin, scale


def normalize_points(points, origin, scale):
    normalized = []
    for point in points:
        arr = np.array(point, dtype=np.float32)
        arr = (arr - origin) / scale
        normalized.extend(arr.tolist())
    return normalized


def extract_frame_embedding(results):
    origin, scale = get_origin_and_scale(results)

    pose_points = [safe_landmark_triplet(results.pose_landmarks, idx) for idx in POSE_IDS]
    left_hand_points = [safe_landmark_triplet(results.left_hand_landmarks, idx) for idx in range(21)]
    right_hand_points = [safe_landmark_triplet(results.right_hand_landmarks, idx) for idx in range(21)]
    face_points = [safe_landmark_triplet(results.face_landmarks, idx) for idx in FACE_IDS]

    embedding = []
    embedding.extend(normalize_points(pose_points, origin, scale))
    embedding.extend(normalize_points(left_hand_points, origin, scale))
    embedding.extend(normalize_points(right_hand_points, origin, scale))
    embedding.extend(normalize_points(face_points, origin, scale))
    embedding.extend(
        [
            float(results.pose_landmarks is not None),
            float(results.left_hand_landmarks is not None),
            float(results.right_hand_landmarks is not None),
            float(results.face_landmarks is not None),
        ]
    )
    return np.array(embedding, dtype=np.float32)


def resample_sequence(sequence, target_len):
    if not sequence:
        return None

    source = np.array(sequence, dtype=np.float32)
    if len(source) == target_len:
        return source

    if len(source) == 1:
        return np.repeat(source, target_len, axis=0)

    old_positions = np.linspace(0.0, 1.0, len(source))
    new_positions = np.linspace(0.0, 1.0, target_len)
    resampled = np.empty((target_len, source.shape[1]), dtype=np.float32)

    for feature_idx in range(source.shape[1]):
        resampled[:, feature_idx] = np.interp(
            new_positions,
            old_positions,
            source[:, feature_idx],
        )

    return resampled


class TemplateStore:
    def __init__(self, path, labels, target_len):
        self.path = Path(path)
        self.labels = list(labels)
        self.target_len = target_len
        self.templates = {label: [] for label in self.labels}
        self.load()

    def load(self):
        if not self.path.exists():
            return

        data = json.loads(self.path.read_text(encoding="utf-8"))
        loaded_labels = data.get("labels", [])
        for label in loaded_labels:
            if label not in self.labels:
                self.labels.append(label)
                self.templates[label] = []

        for label, templates in data.get("templates", {}).items():
            self.templates.setdefault(label, [])
            self.templates[label] = [
                np.array(template, dtype=np.float32) for template in templates
            ]

    def save(self):
        payload = {
            "labels": self.labels,
            "target_len": self.target_len,
            "templates": {
                label: [template.tolist() for template in templates]
                for label, templates in self.templates.items()
            },
        }
        self.path.write_text(
            json.dumps(payload, ensure_ascii=True, indent=2),
            encoding="utf-8",
        )

    def add_template(self, label, sequence):
        resampled = resample_sequence(sequence, self.target_len)
        if resampled is None:
            return False

        self.templates.setdefault(label, []).append(resampled)
        if label not in self.labels:
            self.labels.append(label)
        self.save()
        return True

    def delete_last(self, label):
        if self.templates.get(label):
            self.templates[label].pop()
            self.save()
            return True
        return False

    def counts(self):
        return {label: len(self.templates.get(label, [])) for label in self.labels}


class LiveClassifier:
    def __init__(self, store, threshold):
        self.store = store
        self.threshold = threshold
        self.history = deque(maxlen=5)

    def predict(self, sequence):
        query = resample_sequence(sequence, self.store.target_len)
        if query is None:
            self.history.clear()
            return None, None

        best_label = None
        best_distance = None
        for label, templates in self.store.templates.items():
            for template in templates:
                distance = float(np.mean(np.abs(query - template)))
                if best_distance is None or distance < best_distance:
                    best_distance = distance
                    best_label = label

        if best_label is None or best_distance is None or best_distance > self.threshold:
            self.history.clear()
            return None, best_distance

        self.history.append(best_label)
        most_common_label, count = Counter(self.history).most_common(1)[0]
        if count < max(2, len(self.history) // 2 + 1):
            return None, best_distance
        return most_common_label, best_distance


def draw_status_box(frame, lines, origin=(12, 18), line_height=22):
    x, y = origin
    width = 0
    for line in lines:
        (line_width, _), _ = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 1)
        width = max(width, line_width)

    height = line_height * len(lines) + 12
    cv2.rectangle(frame, (x - 8, y - 18), (x + width + 12, y + height - 12), (20, 20, 20), -1)
    for index, line in enumerate(lines):
        cy = y + index * line_height
        cv2.putText(frame, line, (x, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (240, 240, 240), 1, cv2.LINE_AA)


def main():
    args = parse_args()
    labels = [label.strip() for label in args.labels.split(",") if label.strip()]
    if not labels:
        raise ValueError("At least one label is required.")

    store = TemplateStore(args.templates, labels, args.window)
    classifier = LiveClassifier(store, args.threshold)

    capture = cv2.VideoCapture(args.camera)
    if not capture.isOpened():
        raise RuntimeError(f"Could not open camera index {args.camera}.")

    active_index = 0
    recording = False
    recording_frames = []
    live_frames = deque(maxlen=args.window)
    fps_started_at = time.time()
    frame_counter = 0
    fps = 0.0

    with mp_holistic.Holistic(
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
        model_complexity=1,
        refine_face_landmarks=False,
    ) as holistic:
        while capture.isOpened():
            ok, frame = capture.read()
            if not ok:
                print("Ignoring empty camera frame.")
                continue

            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb_frame.flags.writeable = False
            results = holistic.process(rgb_frame)
            embedding = extract_frame_embedding(results)
            live_frames.append(embedding)

            if recording:
                recording_frames.append(embedding)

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
            elapsed = time.time() - fps_started_at
            if elapsed >= 0.5:
                fps = frame_counter / elapsed
                fps_started_at = time.time()
                frame_counter = 0

            active_label = store.labels[active_index]
            template_counts = store.counts()
            lines = [
                f"Active label: {active_label} ({template_counts.get(active_label, 0)} templates)",
                "Keys: [ ] switch label, r record, x delete last, q quit",
                f"Mode: {'RECORDING' if recording else 'LIVE'}",
                f"Frames in buffer: {len(live_frames)} / {args.window}",
                f"FPS: {fps:.1f}",
            ]

            if recording:
                lines.append(f"Recording frames: {len(recording_frames)}")
            elif predicted_label:
                confidence = max(0.0, 1.0 - (best_distance / max(args.threshold, 1e-6)))
                lines.append(f"Prediction: {predicted_label} ({confidence:.2f})")
            else:
                distance_text = "--" if best_distance is None else f"{best_distance:.3f}"
                lines.append(f"Prediction: ... (distance {distance_text})")

            draw_status_box(frame, lines)

            if predicted_label:
                cv2.putText(
                    frame,
                    predicted_label,
                    (24, frame.shape[0] - 28),
                    cv2.FONT_HERSHEY_DUPLEX,
                    1.0,
                    (0, 255, 120),
                    2,
                    cv2.LINE_AA,
                )

            cv2.imshow("Sign Language Prototype", frame)
            key = cv2.waitKey(1) & 0xFF

            if key in (27, ord("q")):
                break
            if key in (ord("["), ord(",")):
                active_index = (active_index - 1) % len(store.labels)
            elif key in (ord("]"), ord(".")):
                active_index = (active_index + 1) % len(store.labels)
            elif key == ord("r"):
                if recording:
                    if len(recording_frames) >= MIN_TEMPLATE_FRAMES:
                        store.add_template(active_label, recording_frames)
                        print(f"Saved template for '{active_label}' with {len(recording_frames)} frames.")
                    else:
                        print(
                            f"Recording for '{active_label}' discarded. "
                            f"Need at least {MIN_TEMPLATE_FRAMES} frames."
                        )
                    recording_frames = []
                    recording = False
                else:
                    recording_frames = []
                    recording = True
                    print(f"Recording started for '{active_label}'.")
            elif key == ord("x"):
                deleted = store.delete_last(active_label)
                if deleted:
                    print(f"Deleted last template for '{active_label}'.")
                else:
                    print(f"No template to delete for '{active_label}'.")

    capture.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
