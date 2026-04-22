import importlib.util
import json
import mimetypes
import os
import sys
import threading
import time
from collections import deque
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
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

from sign_language_prototype import LiveClassifier, TemplateStore, extract_frame_embedding, mp_holistic
from sign_language_url_test import extract_with_yt_dlp, is_youtube_url


HOST = "127.0.0.1"
PORT = 8765
SOURCE_PATH = "https://www.youtube.com/watch?v=0voODX12dPw"
LABELS = "sign_1,sign_2,sign_3"
TEMPLATES_PATH = Path("sign_templates.json")
WINDOW_SIZE = 24
THRESHOLD = 0.42
LOOP_VIDEO = True
SUBTITLE_HOLD_SECONDS = 1.8


HTML_PAGE = """<!doctype html>
<html lang="ko">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Sign Language Web Test</title>
  <style>
    :root {
      color-scheme: dark;
      --bg: #0f1720;
      --panel: #17212b;
      --panel-2: #0c131a;
      --text: #f5f7fb;
      --muted: #9db0c2;
      --accent: #37d67a;
      --warn: #f2b94b;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      background:
        radial-gradient(circle at top, rgba(55,214,122,0.14), transparent 30%),
        linear-gradient(180deg, #111923 0%, #0a0f14 100%);
      color: var(--text);
      font-family: "Pretendard", "Noto Sans KR", "Segoe UI", sans-serif;
      min-height: 100vh;
    }
    .page {
      max-width: 1120px;
      margin: 0 auto;
      padding: 28px 20px 36px;
    }
    h1 {
      margin: 0 0 8px;
      font-size: 28px;
      font-weight: 700;
    }
    .intro {
      margin: 0 0 22px;
      color: var(--muted);
      line-height: 1.5;
    }
    .player-shell {
      position: relative;
      overflow: hidden;
      border-radius: 20px;
      background: #000;
      box-shadow: 0 28px 70px rgba(0, 0, 0, 0.35);
    }
    video {
      width: 100%;
      display: block;
      background: #000;
    }
    .subtitle {
      position: absolute;
      left: 50%;
      bottom: 78px;
      transform: translateX(-50%);
      min-width: 220px;
      max-width: calc(100% - 40px);
      padding: 14px 20px;
      border-radius: 14px;
      background: rgba(11, 16, 21, 0.78);
      color: #fff;
      text-align: center;
      font-size: 28px;
      font-weight: 700;
      letter-spacing: -0.01em;
      backdrop-filter: blur(8px);
      opacity: 0;
      transition: opacity 120ms ease;
      pointer-events: none;
    }
    .subtitle.show {
      opacity: 1;
    }
    .meta {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      gap: 14px;
      margin-top: 18px;
    }
    .card {
      background: rgba(23, 33, 43, 0.9);
      border: 1px solid rgba(157, 176, 194, 0.12);
      border-radius: 16px;
      padding: 14px 16px;
    }
    .label {
      color: var(--muted);
      font-size: 12px;
      text-transform: uppercase;
      letter-spacing: 0.08em;
    }
    .value {
      margin-top: 8px;
      font-size: 17px;
      font-weight: 600;
    }
    .value.small {
      font-size: 14px;
      line-height: 1.5;
      font-weight: 500;
    }
    .warn {
      color: var(--warn);
    }
    .ok {
      color: var(--accent);
    }
  </style>
</head>
<body>
  <div class="page">
    <h1>Sign Language Web Test</h1>
    <p class="intro">브라우저가 영상과 오디오를 재생하고, 백엔드는 같은 영상을 분석해서 예측 결과를 자막처럼 얹습니다.</p>

    <div class="player-shell">
      <video id="player" controls playsinline></video>
      <div id="subtitle" class="subtitle"></div>
    </div>

    <div class="meta">
      <div class="card">
        <div class="label">Playback</div>
        <div id="playback" class="value">준비 중</div>
      </div>
      <div class="card">
        <div class="label">Analysis</div>
        <div id="analysis" class="value">대기 중</div>
      </div>
      <div class="card">
        <div class="label">Templates</div>
        <div id="templates" class="value">확인 중</div>
      </div>
      <div class="card">
        <div class="label">Message</div>
        <div id="message" class="value small">초기화 중</div>
      </div>
    </div>
  </div>

  <script>
    const player = document.getElementById("player");
    const subtitleEl = document.getElementById("subtitle");
    const playbackEl = document.getElementById("playback");
    const analysisEl = document.getElementById("analysis");
    const templatesEl = document.getElementById("templates");
    const messageEl = document.getElementById("message");

    let subtitleEvents = [];

    async function loadConfig() {
      const response = await fetch("/api/config");
      const data = await response.json();
      player.src = data.media_url;
      player.loop = data.loop_video;
      playbackEl.textContent = "재생 준비 완료";
      templatesEl.textContent = data.has_templates
        ? `${data.template_count} templates`
        : "없음";
      if (!data.has_templates) {
        templatesEl.className = "value warn";
      } else {
        templatesEl.className = "value ok";
      }
      messageEl.textContent = data.has_templates
        ? "재생을 누르면 분석이 시작됩니다."
        : "템플릿이 없어서 자막 예측은 꺼져 있습니다. 랜드마크/재생 확인용으로는 그대로 쓸 수 있습니다.";
    }

    async function startAnalysis() {
      await fetch("/api/start", { method: "POST" });
    }

    async function pollState() {
      try {
        const response = await fetch("/api/state");
        const data = await response.json();
        subtitleEvents = data.events || [];
        analysisEl.textContent = data.running
          ? `실행 중 · ${data.analysis_fps.toFixed(1)} FPS`
          : "대기 중";
        messageEl.textContent = data.message;
      } catch (error) {
        analysisEl.textContent = "연결 실패";
        messageEl.textContent = String(error);
      }
    }

    function renderSubtitle() {
      const current = player.currentTime || 0;
      const active = subtitleEvents.find((event) => current >= event.start && current <= event.end);
      if (active && active.text) {
        subtitleEl.textContent = active.text;
        subtitleEl.classList.add("show");
      } else {
        subtitleEl.textContent = "";
        subtitleEl.classList.remove("show");
      }
      requestAnimationFrame(renderSubtitle);
    }

    player.addEventListener("play", startAnalysis, { once: true });
    setInterval(pollState, 400);
    loadConfig().then(pollState);
    requestAnimationFrame(renderSubtitle);
  </script>
</body>
</html>
"""


def parse_labels(raw_value):
    labels = [label.strip() for label in raw_value.split(",") if label.strip()]
    if not labels:
        raise ValueError("At least one label is required.")
    return labels


def resolve_source(value):
    maybe_local = Path(value)
    if maybe_local.exists():
        return {
            "kind": "local",
            "capture_source": str(maybe_local.resolve()),
            "browser_source": "/media",
            "display_source": str(maybe_local.resolve()),
        }

    parsed = urlparse(value)
    if parsed.scheme in ("http", "https") and is_youtube_url(value):
        stream_url = extract_with_yt_dlp(value)
        return {
            "kind": "remote",
            "capture_source": stream_url,
            "browser_source": stream_url,
            "display_source": value,
        }

    if parsed.scheme in ("http", "https"):
        return {
            "kind": "remote",
            "capture_source": value,
            "browser_source": value,
            "display_source": value,
        }

    raise RuntimeError(
        "Unsupported source. Set SOURCE_PATH to a local file, a direct video URL, or a YouTube URL."
    )


def guess_content_type(path):
    mime, _ = mimetypes.guess_type(str(path))
    return mime or "application/octet-stream"


class SharedState:
    def __init__(self):
        self.lock = threading.Lock()
        self.events = deque(maxlen=200)
        self.running = False
        self.started = False
        self.stopped = False
        self.message = "재생을 누르면 분석이 시작됩니다."
        self.analysis_fps = 0.0
        self.source_fps = 30.0
        self.has_templates = False
        self.template_count = 0
        self.media_url = ""
        self.source_kind = ""
        self.display_source = ""

    def to_config(self):
        with self.lock:
            return {
                "media_url": self.media_url,
                "loop_video": LOOP_VIDEO,
                "has_templates": self.has_templates,
                "template_count": self.template_count,
            }

    def to_state(self):
        with self.lock:
            return {
                "running": self.running,
                "started": self.started,
                "message": self.message,
                "analysis_fps": self.analysis_fps,
                "events": list(self.events),
            }


class SubtitleAnalyzer:
    def __init__(self, state):
        self.state = state
        self.thread = None
        self.stop_event = threading.Event()
        self.start_lock = threading.Lock()

    def start(self):
        with self.start_lock:
            if self.thread and self.thread.is_alive():
                return

            self.stop_event.clear()
            self.thread = threading.Thread(target=self.run, daemon=True)
            self.thread.start()

    def run(self):
        labels = parse_labels(LABELS)
        store = TemplateStore(TEMPLATES_PATH, labels, WINDOW_SIZE)
        classifier = LiveClassifier(store, THRESHOLD)
        template_count = sum(store.counts().values())

        with self.state.lock:
            self.state.started = True
            self.state.running = True
            self.state.has_templates = template_count > 0
            self.state.template_count = template_count
            self.state.events.clear()
            if template_count == 0:
                self.state.message = "템플릿이 없어서 자막 예측은 꺼져 있습니다."
            else:
                self.state.message = "실시간 자막 분석 중입니다."

        source_info = resolve_source(SOURCE_PATH)
        capture = cv2.VideoCapture(source_info["capture_source"])
        if not capture.isOpened():
            with self.state.lock:
                self.state.running = False
                self.state.message = "영상을 열지 못했습니다."
            return

        source_fps = capture.get(cv2.CAP_PROP_FPS)
        if not source_fps or source_fps <= 1.0 or source_fps >= 240.0:
            source_fps = 30.0
        frame_interval = 1.0 / max(source_fps, 1e-6)

        with self.state.lock:
            self.state.source_fps = source_fps

        live_frames = deque(maxlen=WINDOW_SIZE)
        frame_counter = 0
        fps_started_at = time.perf_counter()
        next_frame_at = time.perf_counter()
        active_event = None
        frame_index = 0

        with mp_holistic.Holistic(
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
            model_complexity=1,
            refine_face_landmarks=False,
        ) as holistic:
            while not self.stop_event.is_set():
                ok, frame = capture.read()
                if not ok:
                    if LOOP_VIDEO:
                        capture.release()
                        capture = cv2.VideoCapture(source_info["capture_source"])
                        frame_index = 0
                        next_frame_at = time.perf_counter()
                        active_event = None
                        with self.state.lock:
                            self.state.events.clear()
                        continue
                    break

                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb_frame.flags.writeable = False
                results = holistic.process(rgb_frame)
                embedding = extract_frame_embedding(results)
                live_frames.append(embedding)

                predicted_label = None
                if template_count > 0:
                    predicted_label, _ = classifier.predict(list(live_frames))

                media_time = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                if media_time <= 0:
                    media_time = frame_index / source_fps
                frame_index += 1

                if predicted_label:
                    with self.state.lock:
                        if active_event and active_event["text"] == predicted_label:
                            active_event["end"] = media_time + SUBTITLE_HOLD_SECONDS
                        else:
                            if active_event is not None:
                                active_event["end"] = media_time
                            active_event = {
                                "start": max(0.0, media_time - 0.08),
                                "end": media_time + SUBTITLE_HOLD_SECONDS,
                                "text": predicted_label,
                            }
                            self.state.events.append(active_event)

                now = time.perf_counter()
                frame_counter += 1
                elapsed = now - fps_started_at
                if elapsed >= 0.5:
                    with self.state.lock:
                        self.state.analysis_fps = frame_counter / elapsed
                    frame_counter = 0
                    fps_started_at = now

                next_frame_at += frame_interval
                wait_seconds = next_frame_at - time.perf_counter()
                if wait_seconds > 0:
                    time.sleep(wait_seconds)
                elif wait_seconds < -frame_interval:
                    next_frame_at = time.perf_counter()

        capture.release()
        with self.state.lock:
            self.state.running = False
            if self.state.message == "실시간 자막 분석 중입니다.":
                self.state.message = "분석이 종료되었습니다."


state = SharedState()
resolved = resolve_source(SOURCE_PATH)
state.media_url = resolved["browser_source"]
state.source_kind = resolved["kind"]
state.display_source = resolved["display_source"]
initial_store = TemplateStore(TEMPLATES_PATH, parse_labels(LABELS), WINDOW_SIZE)
state.template_count = sum(initial_store.counts().values())
state.has_templates = state.template_count > 0
if state.has_templates:
    state.message = "재생을 누르면 실시간 자막 분석이 시작됩니다."
else:
    state.message = "템플릿이 없어서 자막 예측은 꺼져 있습니다. 재생과 오디오는 그대로 확인할 수 있습니다."
analyzer = SubtitleAnalyzer(state)


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/":
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(HTML_PAGE.encode("utf-8"))
            return

        if self.path == "/api/config":
            self.send_json(state.to_config())
            return

        if self.path == "/api/state":
            self.send_json(state.to_state())
            return

        if self.path == "/media" and resolved["kind"] == "local":
            self.serve_local_media(Path(resolved["capture_source"]))
            return

        self.send_error(HTTPStatus.NOT_FOUND, "Not found")

    def do_POST(self):
        if self.path == "/api/start":
            analyzer.start()
            self.send_json({"ok": True})
            return

        self.send_error(HTTPStatus.NOT_FOUND, "Not found")

    def serve_local_media(self, path):
        file_size = path.stat().st_size
        content_type = guess_content_type(path)
        range_header = self.headers.get("Range")

        start = 0
        end = file_size - 1
        status = HTTPStatus.OK

        if range_header:
            units, _, range_value = range_header.partition("=")
            if units == "bytes":
                start_str, _, end_str = range_value.partition("-")
                if start_str:
                    start = int(start_str)
                if end_str:
                    end = int(end_str)
                status = HTTPStatus.PARTIAL_CONTENT

        chunk_size = end - start + 1
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(chunk_size))
        if status == HTTPStatus.PARTIAL_CONTENT:
            self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
        self.end_headers()

        with path.open("rb") as file:
            file.seek(start)
            remaining = chunk_size
            while remaining > 0:
                data = file.read(min(64 * 1024, remaining))
                if not data:
                    break
                self.wfile.write(data)
                remaining -= len(data)

    def send_json(self, payload):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format_string, *args):
        return


def main():
    httpd = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"Open http://{HOST}:{PORT}")
    httpd.serve_forever()


if __name__ == "__main__":
    main()
