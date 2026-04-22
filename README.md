# MediaPipe 실습 프로젝트

이 폴더에는 `MediaPipe`와 `OpenCV`를 사용해 만든 소규모 컴퓨터 비전 프로토타입들이 들어 있습니다.

## 포함된 프로젝트

- `pose_detection.py`
  - 기본적인 MediaPipe 자세 인식 예제입니다.
- `clap_detection.py`
  - 손 랜드마크를 이용한 박수 / 손가락 접촉 감지 실험입니다.
- `throwing_deterction.py`
  - 넘어짐 또는 쓰러짐과 비슷한 자세를 감지하는 간단한 프로토타입입니다.
- `sign_language_prototype.py`
  - 웹캠 입력 기반 템플릿 방식 수어 프로토타입입니다.
- `sign_language_url_test.py`
  - 로컬 영상, 직접 영상 URL, 유튜브 영상을 이용해 수어 프로토타입을 테스트하는 스크립트입니다.
- `sign_language_web_test.py`
  - 브라우저에서 자막 오버레이와 함께 수어 테스트를 볼 수 있는 웹 기반 스크립트입니다.
- `squat_posture_coach.py`
  - 실시간 스쿼트 자세 교정, 점수화, 음성 피드백을 제공하는 프로토타입입니다.

## 메인 데모

이 폴더에서 포트폴리오용으로 가장 중심이 되는 데모는 `squat_posture_coach.py`입니다.

주요 기능:

- MediaPipe Pose 기반 실시간 전신 추적
- 스쿼트 반복 횟수 카운트
- 깊이, 상체 각도, 무릎 정렬, 좌우 균형 피드백
- `GOOD / OK / FIX` 형태의 자세 점수 표시
- macOS 기본 `say` 명령을 이용한 음성 코칭
- `SOURCE_PATH`를 이용한 웹캠 / 로컬 영상 / 유튜브 영상 테스트

## 실행 방법

아래처럼 이 폴더로 이동한 뒤 실행하면 됩니다.

```bash
cd /Users/chan/mediapipe
python squat_posture_coach.py
```

웹캠 대신 영상을 사용해 테스트하려면 `squat_posture_coach.py` 안의 `SOURCE_PATH` 값을 수정하면 됩니다.

예시:

```python
SOURCE_PATH = ""
```

웹캠 사용

```python
SOURCE_PATH = "https://www.youtube.com/watch?v=VIDEO_ID"
```

유튜브 영상 사용

```python
SOURCE_PATH = "/Users/chan/Downloads/test.mp4"
```

로컬 영상 파일 사용

## 참고 사항

- 이 폴더의 스크립트들은 로컬 환경에 `MediaPipe`와 `OpenCV`가 설치되어 있어야 합니다.
- macOS에서는 웹캠 사용 시 카메라 권한 허용이 필요할 수 있습니다.
- 일부 스크립트는 캐시 파일이나 로컬 템플릿 파일을 생성할 수 있으며, 이런 파일들은 `.gitignore`로 제외되어 있습니다.
