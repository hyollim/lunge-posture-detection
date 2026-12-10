# 런지 자세 탐지 (Lunge Posture Detection)

모바일 영상에서 YOLOv5와 MediaPipe를 이용해 런지 운동의 자세 단계를 분류하는 시스템

- 분류 단계: L0 시작 자세, L1 타겟 자세, L2 과정 자세
- KSC 2023 발표 연구의 방법을 바탕으로 재구성한 구현

## Key Results

| 평가 항목 | 연구 결과 |
|---|---:|
| 런지 3단계 분류 Accuracy (논문) | **87.46%** |
| 타겟 자세 L1 Recall (논문) | **81.11%** |
| 촬영 방향 판별 Accuracy (방향 판별 실험) | **95.9%** |

## Role

- 영상 수집과 동작 구간별 라벨링, 프레임 추출 및 데이터 증강
- MoveNet과 MediaPipe 비교 및 YOLOv5를 이용한 사람 영역 검출
- 관절 좌표 정규화와 입력 특성 설계
- 어깨와 엉덩이 좌표를 이용한 촬영 방향 판별 알고리즘 개발
- 자세 분류 모델 학습 및 LIME을 이용한 주요 관절 특성 분석
- MediaPipe와 ML Kit의 좌표 차이 분석 및 모델 재학습
- 실험 결과 분석과 제1저자 논문 작성

## Architecture & Pipeline

![상단은 영상 추론, 하단은 원본 영상 단위로 분리한 오프라인 학습 흐름](assets/architecture.png)

### 영상 추론

1. OpenCV로 초당 10프레임을 목표로 영상 샘플링
2. YOLOv5로 검출한 사람 영역에 20px 여백 추가
3. MediaPipe에서 추출한 관절 33점의 좌표를 원본 영상의 픽셀 좌표로 변환
4. 어깨와 엉덩이 좌표의 비율로 촬영 방향 판별
5. 정면 프레임의 관절 좌표를 ReLU6 MLP에 입력해 자세 단계 분류

### 모델 학습

- 원본 영상 ID를 기준으로 학습 데이터와 평가 데이터 분리 (공개 코드)
- 학습 영상에 데이터 증강을 적용하고 관절 좌표 재추출
- 좌표 정규화 및 입력 특성 구성
- 분류 모델 학습과 성능 평가

[프레임별 처리 도식](assets/video-flow.png) | [데이터와 모델 입력 형식](docs/DATA.md)

![합성 관절 도식으로 표시한 시작 자세 L0, 타겟 자세 L1, 과정 자세 L2](assets/phases.png)

## Technical Challenges

| 문제 | 해결 방법 | 결과 |
|---|---|---|
| 측면 영상의 무릎 각도만으로 정면 영상의 자세 단계 구분이 어려움 | 동작 구간별로 라벨을 지정하고 MoveNet과 MediaPipe를 비교 | 관절 좌표를 활용한 3단계 자세 분류 방식 설계 |
| 배경과 주변 인물로 인한 관절 추정 오류 | YOLOv5로 사람 영역을 검출하고 20px의 여백을 추가한 영상을 관절 추정에 사용 | L1 Recall 72.8% → 81.11% (논문 비교 결과) |
| 촬영 방향과 이미지 종횡비에 따른 좌표 비율 변화 | 픽셀 좌표로 환산한 어깨 폭과 어깨-엉덩이 중점 사이의 세로 거리 비율로 정면과 측면 구분 | 방향 판별 실험에서 정면 91.9%, 측면 99.5% 분류 정확도 |

### 모바일 환경 적용 실험

- 기존 분류기에 ML Kit 좌표를 입력할 때 L2로 예측이 집중되는 문제 발생
- 두 SDK의 좌표 체계와 입력 순서를 비교하고 ML Kit에서 추출한 좌표로 모델 재학습

[촬영 방향 판별 도식](assets/direction.png) | [LIME 분석 및 모바일 연동 실험](docs/FOLLOW_UP.md)

## Model Performance

| KSC 2023 비교 모델 | Accuracy | L1 Recall |
|---|---:|---:|
| CNN | 39.5% | 21.3% |
| 랜드마크 좌표 | 87.1% | 72.8% |
| 객체 검출 + CNN | 44.3% | 17.3% |
| 객체 검출 + 랜드마크 좌표 | **87.46%** | **81.11%** |

![KSC 2023의 네 가지 모델에 대한 Accuracy 및 L1 Recall 비교](assets/paper-comparison.png)

## Tech Stack

| 단계 | 도구 |
|---|---|
| 영상 프레임 추출과 증강 | OpenCV, Albumentations |
| 사람 영역 검출과 관절 추출 | YOLOv5 ONNX, OpenCV DNN, MediaPipe Tasks |
| 자세 분류 모델 학습과 결과 해석 | Python 3.12, NumPy, TensorFlow/Keras, scikit-learn, LIME |

## Getting Started

### 학습 및 추론 예제

가상 관절 좌표를 사용한 실행 예제

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m lunge demo --out run/demo
python -m lunge predict --model run/demo/synthetic-model.npz \
  --data run/demo/synthetic-test.jsonl
python -m unittest discover -s tests -v
```

[추론 예시](assets/synthetic-inference.png) | [실행 및 테스트 가이드](docs/VERIFICATION.md)

### 로컬 영상

필요한 모델 파일

- YOLOv5 COCO ONNX 모델
- MediaPipe Pose Landmarker `.task` 파일
- 학습한 분류 모델 체크포인트 (`.npz`)

```bash
python -m pip install -r requirements-vision.txt
python -m lunge video video.mp4 --yolo yolov5-coco.onnx \
  --pose-model pose-landmarker.task --classifier run/model.npz \
  --output run/video-predictions.jsonl
```

[좌표 JSONL 학습과 입력 형식](docs/DATA.md)

## Project Structure

```text
lunge/     영상 처리, 자세 분류 모델과 실행 CLI
tests/     좌표 변환, 방향 판별, 데이터 분할과 분류 검증
assets/    시스템 도식과 논문 성능 그래프
docs/      데이터 형식, 후속 실험, 실행 및 테스트 가이드
scripts/   시각 자료 생성
```

## Publication & References

**모바일 환경 기반 런지 운동 자세 탐지 시스템 개발**

- 한국소프트웨어종합학술대회(KSC), 2023
- 제1저자

- [데이터와 모델 입력 형식](docs/DATA.md)
- [추가 실험](docs/FOLLOW_UP.md)
- [실행 및 테스트 가이드](docs/VERIFICATION.md)
