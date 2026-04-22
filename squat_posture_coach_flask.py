import importlib.util
import os
import sys
import threading
import time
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

from flask import Flask, Response, jsonify, render_template_string

import cv2

import squat_posture_coach as squat


HOST = "127.0.0.1"
PORT = 5050

HTML = """
<!doctype html>
<html lang="ko">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Squat Coach Web</title>
  <style>
    :root {
      color-scheme: dark;
      --bg: #091018;
      --panel: #121c27;
      --panel-2: #1a2634;
      --text: #edf4fb;
      --muted: #9eb0c3;
      --good: #43c97b;
      --warn: #ffcc4d;
      --bad: #ff6a6a;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      min-height: 100vh;
      color: var(--text);
      font-family: "Pretendard", "Noto Sans KR", "Segoe UI", sans-serif;
      background:
        radial-gradient(circle at top, rgba(67, 201, 123, 0.12), transparent 28%),
        linear-gradient(180deg, #111823 0%, #070b11 100%);
    }
    .page {
      max-width: 1280px;
      margin: 0 auto;
      padding: 24px 20px 32px;
    }
    h1 {
      margin: 0 0 8px;
      font-size: 30px;
      font-weight: 800;
    }
    .intro {
      margin: 0 0 20px;
      color: var(--muted);
      line-height: 1.5;
    }
    .layout {
      display: grid;
      grid-template-columns: minmax(0, 1.55fr) minmax(320px, 0.9fr);
      gap: 18px;
    }
    .panel {
      background: rgba(18, 28, 39, 0.92);
      border: 1px solid rgba(255, 255, 255, 0.06);
      border-radius: 20px;
      overflow: hidden;
      box-shadow: 0 18px 48px rgba(0, 0, 0, 0.28);
    }
    .panel-body {
      padding: 18px;
    }
    .stream {
      width: 100%;
      display: block;
      background: #000;
    }
    .grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 12px;
      margin-bottom: 14px;
    }
    .stat {
      background: var(--panel-2);
      border-radius: 16px;
      padding: 14px;
    }
    .label {
      color: var(--muted);
      font-size: 12px;
      text-transform: uppercase;
      letter-spacing: 0.08em;
    }
    .value {
      margin-top: 8px;
      font-size: 26px;
      font-weight: 800;
    }
    .small {
      font-size: 15px;
      font-weight: 600;
    }
    .issues, .reports {
      margin: 0;
      padding-left: 18px;
      color: var(--text);
      line-height: 1.6;
    }
    .issues li, .reports li {
      margin: 4px 0;
    }
    .good { color: var(--good); }
    .warn { color: var(--warn); }
    .bad { color: var(--bad); }
    .footer {
      margin-top: 10px;
      color: var(--muted);
      font-size: 13px;
    }
    .score-list {
      display: grid;
      gap: 10px;
    }
    .score-row {
      display: grid;
      gap: 6px;
    }
    .score-head {
      display: flex;
      justify-content: space-between;
      font-size: 13px;
      color: var(--text);
    }
    .bar {
      height: 12px;
      border-radius: 999px;
      background: rgba(255, 255, 255, 0.08);
      overflow: hidden;
    }
    .bar > span {
      display: block;
      height: 100%;
      width: 0%;
      background: linear-gradient(90deg, #45d07a 0%, #31b8ff 100%);
      transition: width 150ms ease;
    }
    @media (max-width: 980px) {
      .layout { grid-template-columns: 1fr; }
    }
  </style>
</head>
<body>
  <div class="page">
    <h1>Squat Posture Coach</h1>
    <p class="intro">브라우저에서 실시간 스쿼트 코칭 화면을 보고, 오른쪽 패널에서 점수와 반복 리포트를 확인할 수 있습니다.</p>
    <div class="layout">
      <div class="panel">
        <img class="stream" src="/video_feed" alt="video feed">
      </div>
      <div class="panel">
        <div class="panel-body">
          <div class="grid">
            <div class="stat">
              <div class="label">Total Reps</div>
              <div id="reps" class="value">0</div>
            </div>
            <div class="stat">
              <div class="label">Form Score</div>
              <div id="score" class="value">0</div>
            </div>
            <div class="stat">
              <div class="label">Grade</div>
              <div id="grade" class="value small">WAIT</div>
            </div>
            <div class="stat">
              <div class="label">Mode</div>
              <div id="mode" class="value small">AUTO</div>
            </div>
          </div>

          <div class="stat" style="margin-bottom: 12px;">
            <div class="label">Category Scores</div>
            <div id="category-scores" class="score-list" style="margin-top: 12px;"></div>
          </div>

          <div class="stat" style="margin-bottom: 12px;">
            <div class="label">Current Feedback</div>
            <ul id="issues" class="issues"></ul>
          </div>

          <div class="stat" style="margin-bottom: 12px;">
            <div class="label">Recent Reps</div>
            <ul id="reports" class="reports"></ul>
          </div>

          <div class="stat">
            <div class="label">Session</div>
            <div id="session" class="small">연결 중...</div>
          </div>
          <div class="footer">소스는 서버 쪽 `SOURCE_PATH` 또는 웹캠을 사용합니다.</div>
        </div>
      </div>
    </div>
  </div>

  <script>
    function setText(id, value, klass) {
      const el = document.getElementById(id);
      el.textContent = value;
      if (klass) el.className = klass;
    }

    async function refresh() {
      try {
        const response = await fetch('/api/state');
        const data = await response.json();

        setText('reps', data.total_reps);
        setText('score', Math.round(data.form_score || 0));
        let gradeClass = 'value small';
        if (data.grade === 'GOOD') gradeClass += ' good';
        else if (data.grade === 'OK') gradeClass += ' warn';
        else if (data.grade === 'FIX') gradeClass += ' bad';
        setText('grade', data.grade || 'WAIT', gradeClass);
        setText('mode', data.mode || 'AUTO', 'value small');

        const categories = document.getElementById('category-scores');
        categories.innerHTML = '';
        const categoryScores = data.category_scores || {};
        Object.entries(categoryScores).forEach(([label, score]) => {
          const row = document.createElement('div');
          row.className = 'score-row';
          const head = document.createElement('div');
          head.className = 'score-head';
          const name = document.createElement('span');
          name.textContent = label;
          const value = document.createElement('span');
          value.textContent = `${Math.round(score)}점`;
          head.appendChild(name);
          head.appendChild(value);
          const bar = document.createElement('div');
          bar.className = 'bar';
          const fill = document.createElement('span');
          fill.style.width = `${Math.max(0, Math.min(score, 100))}%`;
          bar.appendChild(fill);
          row.appendChild(head);
          row.appendChild(bar);
          categories.appendChild(row);
        });

        const issues = document.getElementById('issues');
        issues.innerHTML = '';
        (data.issues || ['분석 대기 중']).forEach((item) => {
          const li = document.createElement('li');
          li.textContent = item;
          issues.appendChild(li);
        });

        const reports = document.getElementById('reports');
        reports.innerHTML = '';
        if ((data.recent_reports || []).length === 0) {
          const li = document.createElement('li');
          li.textContent = '아직 완료된 반복이 없습니다.';
          reports.appendChild(li);
        } else {
          data.recent_reports.forEach((item) => {
            const li = document.createElement('li');
            li.textContent = `#${item.rep_index} · ${item.grade} · ${Math.round(item.score)}점 · ${item.mode}`;
            reports.appendChild(li);
          });
        }

        setText(
          'session',
          `세트 ${data.set_index} | 현재 세트 ${data.set_reps}회 | 세션 평균 ${Math.round(data.session_avg || 0)}점 | 최고 ${Math.round(data.best_score || 0)}점 | 상태 ${data.phase || 'UP'} | FPS ${Math.round(data.fps || 0)}`,
          'small'
        );
      } catch (error) {
        setText('session', `상태 조회 실패: ${error}`, 'small');
      }
    }

    refresh();
    setInterval(refresh, 350);
  </script>
</body>
</html>
"""


class SharedState:
    def __init__(self):
        self.lock = threading.Lock()
        self.total_reps = 0
        self.form_score = 0.0
        self.grade = "WAIT"
        self.mode = "AUTO"
        self.issues = ["분석 대기 중"]
        self.category_scores = {}
        self.recent_reports = []
        self.set_index = 1
        self.set_reps = 0
        self.session_avg = 0.0
        self.best_score = 0.0
        self.phase = "UP"
        self.source = ""
        self.voice_enabled = False
        self.fps = 0.0

    def snapshot(self):
        with self.lock:
            return {
                "total_reps": self.total_reps,
                "form_score": self.form_score,
                "grade": self.grade,
                "mode": self.mode,
                "issues": list(self.issues),
                "category_scores": dict(self.category_scores),
                "recent_reports": list(self.recent_reports),
                "set_index": self.set_index,
                "set_reps": self.set_reps,
                "session_avg": self.session_avg,
                "best_score": self.best_score,
                "phase": self.phase,
                "source": self.source,
                "voice_enabled": self.voice_enabled,
                "fps": self.fps,
            }


app = Flask(__name__)
state = SharedState()


def update_state(session, evaluation):
    with state.lock:
        state.total_reps = session.total_reps
        if evaluation is not None:
            state.form_score = evaluation.overall_score
            state.grade = evaluation.grade
            state.mode = evaluation.mode
            state.issues = squat.format_issue_text(evaluation.ordered_issues)
            state.category_scores = evaluation.category_scores
        state.recent_reports = [
            {
                "rep_index": report.rep_index,
                "score": report.score,
                "grade": report.grade,
                "mode": report.mode,
            }
            for report in list(session.recent_reports)
        ]
        state.set_index = session.set_index
        state.set_reps = session.set_reps
        state.session_avg = session.average_score
        state.best_score = session.best_score


def generate_frames():
    source = squat.resolve_source(squat.SOURCE_PATH)
    capture = cv2.VideoCapture(source["capture_source"])
    if not capture.isOpened():
        raise RuntimeError(f"Could not open source: {source['display_name']}")

    frame_interval = 1.0 / max(squat.source_fps(capture, source["is_webcam"]) * squat.PLAYBACK_SPEED, 1e-6)
    next_frame_at = time.perf_counter()
    fps = 0.0
    frame_counter = 0
    fps_started_at = time.time()

    smoother = squat.FrameSmoother(squat.SMOOTHING_FRAMES)
    rep_tracker = squat.SquatRepTracker()
    session = squat.SessionState()
    voice_coach = squat.VoiceCoach(
        enabled=squat.VOICE_FEEDBACK_ENABLED,
        cooldown_seconds=squat.VOICE_COOLDOWN_SECONDS,
        stable_frames=squat.VOICE_STABLE_FRAMES,
    )
    with state.lock:
        state.source = source["display_name"]
        state.voice_enabled = voice_coach.enabled
    latest_evaluation = None

    with squat.mp_pose.Pose(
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

            if results.pose_landmarks:
                squat.mp_drawing.draw_landmarks(
                    frame,
                    results.pose_landmarks,
                    squat.mp_pose.POSE_CONNECTIONS,
                    landmark_drawing_spec=squat.mp_drawing_styles.get_default_pose_landmarks_style(),
                )

                left_metrics = squat.side_metrics(results.pose_landmarks, squat.LEFT)
                right_metrics = squat.side_metrics(results.pose_landmarks, squat.RIGHT)
                pose_visible = min(left_metrics["visibility"], right_metrics["visibility"]) > 0.45

                if pose_visible:
                    mode = squat.resolve_view_mode(left_metrics, right_metrics)
                    raw_metrics = squat.build_raw_metrics(left_metrics, right_metrics, mode)
                    smoother.update(raw_metrics)
                    smoothed_metrics = smoother.smoothed(raw_metrics)
                    latest_evaluation = squat.evaluate_squat_form(smoothed_metrics)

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
                                    voice_coach.update(squat.issue_voice_text("Great squat"))
                                if completed_set:
                                    voice_coach.update(
                                        f"{squat.issue_voice_text('Set complete')} 평균 점수 {completed_set_avg:.0f}점 입니다"
                                    )
                            else:
                                rep_tracker.phase = "UP"
                                rep_tracker.min_knee_angle = 180.0
                                rep_tracker.score_samples = []
                                rep_tracker.issue_counter.clear()
                                rep_tracker.mode_counter.clear()

                    if rep_tracker.phase == "DOWN":
                        voice_coach.update(latest_evaluation.primary_voice)
                    squat.draw_highlight_points(frame, left_metrics, right_metrics, latest_evaluation)

            frame_counter += 1
            elapsed = time.time() - fps_started_at
            if elapsed >= 0.5:
                fps = frame_counter / elapsed
                frame_counter = 0
                fps_started_at = time.time()

            with state.lock:
                state.phase = rep_tracker.phase
                state.fps = fps

            update_state(session, latest_evaluation)

            success, buffer = cv2.imencode(".jpg", frame)
            if not success:
                continue

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"
            )

            if not source["is_webcam"]:
                next_frame_at += frame_interval
                wait_seconds = next_frame_at - time.perf_counter()
                if wait_seconds > 0:
                    time.sleep(wait_seconds)
                elif wait_seconds < -frame_interval:
                    next_frame_at = time.perf_counter()

    capture.release()


@app.route("/")
def index():
    return render_template_string(HTML)


@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/state")
def api_state():
    return jsonify(state.snapshot())


def main():
    print(f"Open http://{HOST}:{PORT}")
    app.run(host=HOST, port=PORT, debug=False, threaded=True)


if __name__ == "__main__":
    main()
