# 데이터와 모델 입력 형식

## 학습 데이터

프레임별 정답 라벨과 MediaPipe 관절 좌표를 UTF-8 JSONL 형식으로 구성. `demo` 명령으로 예제 데이터(`synthetic-poses.jsonl`) 생성.

| 필드 | 설명 |
|---|---|
| `origin_video_id` | 구간 추출 및 증강 전의 원본 영상 ID |
| `origin_frame` | 원본 영상의 프레임 번호. 증강 프레임에도 동일 번호 사용 |
| `label` | L0 시작 자세, L1 타겟 자세, L2 과정 자세 |
| `width`, `height` | 영상의 가로 및 세로 크기 |
| `space` | `normalized`(비율 좌표) 또는 `pixel`(픽셀 좌표) |
| `landmarks` | MediaPipe 인덱스 순서의 33개 x/y 좌표 |
| `source_frame_sha256` | 선택 항목. 증강 전 프레임의 SHA-256 해시 |

## 관절 좌표 및 입력 특성

| 레이아웃 | 관절 구성 |
|---|---|
| `toe16` | 양쪽 어깨, 무릎, 발목, 발가락 |
| `heel16` | 양쪽 어깨, 무릎, 발목, 발뒤꿈치 |
| `hip-toe20` | `toe16`에 양쪽 엉덩이 좌표 추가 |

관절마다 왼쪽 x/y, 오른쪽 x/y 순서로 입력 구성. 실제 엉덩이 좌표(23번, 24번)의 중점을 기준으로 정규화. 출력 클래스 순서: 0=L0, 1=L1, 2=L2.

## 모델 학습

```bash
python -m lunge train approved-poses.jsonl --layout toe16 \
  --model run/approved-model.npz --report run/approved-eval.json
```

원본 영상 단위로 학습 및 평가 데이터를 분리하고 두 집합에 세 클래스가 모두 포함되도록 구성. 동일 원본 프레임의 상충 라벨과 다른 영상 ID의 동일 프레임 해시 검사. 동일 참여자의 여러 영상이나 재인코딩된 영상의 중복 여부는 별도 확인 필요.

## 영상 추론

YOLOv5 COCO ONNX 모델(고정 입력 640×640, 원시 출력 `[1,N,85]`)과 MediaPipe Pose Landmarker 모델 파일 필요. 통합 NMS 출력 및 YOLOv8 형식은 지원 범위에서 제외.

추론 결과는 프레임 번호, 시간, 분류 여부와 정면 프레임의 클래스별 확률을 JSONL로 저장.
