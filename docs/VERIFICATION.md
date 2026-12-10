# 실행 및 테스트 가이드

## 실행 환경

Linux x86-64 CPU, Python 3.12.14

| 라이브러리 | 버전 |
|---|---|
| TensorFlow CPU | 2.19.1 |
| OpenCV | 4.11.0 |
| MediaPipe | 0.10.32 |
| Albumentations | 2.0.8 |
| LIME | 0.2.0.1 |

## 학습 및 추론 예제

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m lunge demo --out run/demo
python -m lunge predict --model run/demo/synthetic-model.npz \
  --data run/demo/synthetic-test.jsonl
```

가상 관절 좌표 432개를 원본 영상 ID 기준으로 학습 324개와 평가 108개로 분리해 실행. 논문의 연구 참여자 데이터와 별개의 기능 검증용 예제.

## LIME 분석 및 이미지 증강

```bash
python -m pip install -r requirements-analysis.txt
python -m lunge explain --model run/demo/synthetic-model.npz \
  --data run/demo/synthetic-test.jsonl --background run/demo/synthetic-training.jsonl
PYTHONPATH=. python scripts/render_figures.py --predictions run/demo/predictions.json

python3.12 -m venv .venv-augment
.venv-augment/bin/python -m pip install -r requirements-augment.txt
.venv-augment/bin/python -m lunge augment training-frame.png run/augmented.png --seed 1
```

MediaPipe와 Albumentations의 OpenCV 의존성 충돌을 방지하기 위해 이미지 증강은 별도 가상환경에서 실행.

## 테스트

```bash
python -m unittest discover -s tests -v
.venv-augment/bin/python -m unittest discover -s tests -p test_augmentation.py -v
```

기본 환경 테스트 16개 및 별도 증강 환경 테스트 1개 통과.

| 항목 | 검증 내용 |
|---|---|
| 관절 좌표 | 픽셀 환산, 방향 판별, 위치와 크기에 대한 정규화 |
| 데이터 분할 | 원본 영상 단위 분리, 상충 라벨 및 프레임 해시 검사 |
| 모델 | 입력 차원, 클래스 순서, 체크포인트 저장 및 재로딩 |
| 영상 전처리 | 프레임 추출, 객체 검출 출력 처리, 좌표 복원 |
| 증강 및 해석 | 고정 seed 기반 이미지 증강, LIME 설명 생성 |

실제 YOLOv5와 MediaPipe 모델 파일을 연결한 전체 영상 추론 및 macOS 실행은 미검증. 논문 최종 실험의 재현 성능과 별도 구분.

## 외부 라이브러리 및 모델

외부 도구의 이용 조건은 해당 프로젝트 및 사용 모델의 라이선스 참고. YOLOv5 코드와 모델 가중치, MediaPipe 모델 파일은 별도 준비.

[TensorFlow](https://github.com/tensorflow/tensorflow/blob/master/LICENSE) | [MediaPipe](https://github.com/google-ai-edge/mediapipe/blob/master/LICENSE) | [OpenCV](https://github.com/opencv/opencv/blob/4.x/LICENSE) | [Albumentations](https://github.com/albumentations-team/albumentations/blob/main/LICENSE) | [LIME](https://github.com/marcotcr/lime/blob/master/LICENSE) | [YOLOv5](https://github.com/ultralytics/yolov5/blob/master/LICENSE)
