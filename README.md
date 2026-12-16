# 6-DOF Robot Arm Assistant — Qwen3-VL + RealSense + UI

조립 설명서 이미지와 RealSense D435i의 현재 RGB Observation을 Fine-tuned Qwen3-VL에 입력해, 인식된 부품 목록을 웹 UI 체크박스로 표시하는 프로젝트입니다.

> **현재 범위:** `Manual 업로드 → RealSense 1프레임 촬영/ROI → VLM 추론 → detected_parts JSON → UI 부품 선택 → 요청 JSON 저장`  
> **미연결:** Task Manager, ACT 정책 추론, 6-DOF Robot Arm 실제 제어. UI에 `ACT not connected`가 표시되는 것은 현재 버전에서는 정상입니다.

## 1. 시스템 흐름

```text
Browser UI (http://127.0.0.1:8000)
  └─ Manual 이미지 업로드 → [다음]
       └─ Python server.py
            ├─ 업로드된 Manual
            └─ RealSense D435i RGB 1프레임 (현재 Observation)
                 └─ ROI Crop
            └─ infer.py: Qwen3-VL-4B-Instruct + PEFT LoRA Adapter
                 └─ {"detected_parts": ["조이스틱 모듈", ...]}
                      └─ UI 체크박스 자동 표시
                           └─ [선택 확인]
                                └─ outputs/parts_request_latest.json
                                     └─ [추후] Task Manager → ACT → Robot SDK
```

UI는 VLM 출력에 포함된 부품명만 보여줍니다. 실시간 영상 스트리밍을 계속 추론하는 구조가 아니라, **[다음] 클릭 시 Observation 1장을 촬영**합니다. VLM은 부품 좌표, 관절 명령, ACT 동작을 생성하지 않습니다.

## 2. 저장소에 포함할 파일

다음은 현재 사용 중인 `VLM_6DOF_Integrated` 폴더를 기준으로 한 구성입니다. 실제 프런트엔드 파일/폴더명은 기존 프로젝트를 유지하세요.

```text
VLM_6DOF_Integrated/
├── server.py                 # UI HTTP API + 분석 작업
├── infer.py                  # Qwen3-VL 로딩, LoRA, RealSense 촬영 및 ROI
├── test_infer.py             # Manual + Observation 오프라인 추론
├── config.json               # 모델/카메라/ROI 설정
├── requirements-vlm.txt      # 프로젝트 Python 의존성
├── [기존 HTML/CSS/JS 정적 파일 및 기타 코드]
├── models/
│   └── final_adapter/        # 팀원이 학습한 LoRA 및 processor/tokenizer 파일
│       ├── adapter_config.json
│       ├── adapter_model.safetensors  # 127MB — Git LFS 권장
│       └── ...
├── README.md
├── .gitignore
├── .gitattributes             # Git LFS 설정 시 생성
├── outputs/                   # 런타임 결과물 (Git 업로드 제외)
└── uploads/                   # 사용자 업로드 파일 (Git 업로드 제외)
```

**필수:** `server.py`, `infer.py`, `test_infer.py`, `config.json`, `requirements-vlm.txt`, 기존 UI 소스 전체, **`final_adapter/` 전체**. 팀원 ZIP에 있는 checkpoints/optimizer/training history/라벨 데이터는 *시연 실행만* 하는 PC에는 필요하지 않습니다. 기본 Qwen 모델 전체(~8.9GB)는 GitHub에 올리지 않고 첫 실행 시 Hugging Face에서 내려받습니다.

## 3. 실제 로봇 PC 환경 준비 (Ubuntu + NVIDIA GPU)

필요 조건: NVIDIA GPU/CUDA 드라이버, Python 3.11을 제공하는 Conda/Miniforge, RealSense D435i, 인터넷(기본 모델 최초 다운로드 시). 노트북에서 확인된 Python 패키지 구성은 `torch 2.11.0+cu128`, `transformers 4.57.6`, `peft 0.22.0`, `bitsandbytes 0.51.0`, `accelerate 1.16.0`, `pyrealsense2 2.59.2.11152`입니다. 다른 PC의 드라이버·GPU에 따라 호환성이 달라질 수 있습니다.

```bash
# 저장소 받은 후
cd ~/VLM_6DOF_Integrated   # 실제 clone 경로로 변경
conda create -n vlm-ui python=3.11 -y
conda activate vlm-ui

# NVIDIA 드라이버/CUDA와 맞는 PyTorch wheel 사용 (현재 검증된 환경은 cu128)
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-vlm.txt

python -c "import torch; print('CUDA:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')"
```

첫 실행에는 Hugging Face의 `Qwen/Qwen3-VL-4B-Instruct` 체크포인트(총 약 8.9GB)를 다운로드할 수 있습니다. **Ollama에 설치한 모델과 PEFT LoRA Adapter는 직접 합쳐서 사용하지 않습니다.**

## 4. 이식 후 `config.json` 경로 설정

`config.json` 예시:

```json
{
  "model_id": "Qwen/Qwen3-VL-4B-Instruct",
  "adapter_path": "/home/USER/VLM_6DOF_Integrated/models/final_adapter",
  "observation_file": null,
  "roi": [6, 12, 998, 708],
  "manual_max_edge": 1400,
  "observation_max_edge": 800,
  "max_new_tokens": 256
}
```

`adapter_path`의 `USER`와 프로젝트 경로는 **로봇 PC의 실제 경로로 수정**합니다. 또는 프로젝트 폴더에서 다음 명령으로 절대 경로를 자동 기록할 수 있습니다.

```bash
python - <<'PY'
import json
from pathlib import Path
p = Path('config.json')
cfg = json.loads(p.read_text(encoding='utf-8'))
cfg['adapter_path'] = str((Path.cwd() / 'models/final_adapter').resolve())
cfg['observation_file'] = None
cfg['roi'] = [6, 12, 998, 708]
p.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
print('Adapter:', cfg['adapter_path'])
PY
```

`observation_file: null`은 RealSense 촬영을 의미하며, `"null"`(문자열)이 아닙니다. 카메라 없이 저장된 이미지로 시험하려면 `observation_file`에 이미지의 실제 경로를 지정합니다.

### RealSense 촬영 프로파일 (중요)

데이터 수집 당시: RGB **1280×720**, FPS **30**, ROI `(x,y,w,h)=(6,12,998,708)`; 캡처 로직은 `image[y:y+h, x:x+w]`였습니다. 현재 테스트 PC에서 `1280×720 BGR8 30FPS`는 지원되지 않았고, **1280×720 BGR8 15FPS**가 지원됨을 확인했습니다. 그러므로 `infer.py`의 `capture_realsense()`에서 다음으로 설정합니다.

```python
conf.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 15)
```

잘라낸 이미지 크기는 **998×708**입니다. `config.json`의 `"roi": [6,12,998,708]`은 `[x,y,width,height]` 형식입니다. `[x1,y1,x2,y2]`로 해석하면 안 됩니다. **로봇 PC에서도 지원 스트림 프로파일과 카메라 점유 상태를 재확인하세요.**

카메라 확인:

```bash
python - <<'PY'
import pyrealsense2 as rs
ctx = rs.context()
for dev in ctx.query_devices():
    print(dev.get_info(rs.camera_info.name))
    print('S/N:', dev.get_info(rs.camera_info.serial_number))
    for sensor in dev.query_sensors():
        for p in sensor.get_stream_profiles():
            if p.stream_type() == rs.stream.color:
                v = p.as_video_stream_profile()
                if v.width() == 1280 and v.height() == 720 and p.format() == rs.format.bgr8:
                    print('1280x720 BGR8:', p.fps(), 'FPS')
PY
```

## 5. 실행/시연

### 5-1. 사전 추론 확인 (저장된 두 이미지)

```bash
conda activate vlm-ui
cd ~/VLM_6DOF_Integrated  # 실제 경로
python test_infer.py --manual /absolute/path/manual_001.png --observation /absolute/path/obs_0001.png
```

성공 시 `detected_parts` JSON이 출력됩니다. 테스트 이미지 파일은 업로드하지 않아도 되지만, 시연 대비용 샘플을 별도로 보관하면 좋습니다.

### 5-2. RealSense + UI 실행

```bash
conda activate vlm-ui
cd ~/VLM_6DOF_Integrated  # 실제 경로
python server.py
```

서버가 실행 중인 PC의 브라우저에서 **http://127.0.0.1:8000** 접속. 터미널은 종료하지 마세요.

1. 설명서 이미지 업로드
2. **[다음]** 클릭 → RealSense RGB 1프레임 촬영 → ROI → Fine-tuned VLM 추론
3. `detected_parts`에 있는 이름들이 UI 체크박스로 표시되는지 확인
4. 필요한 부품 선택 후 **[선택 확인]**
5. `outputs/parts_request_latest.json` 확인 (현재는 로봇 미동작)

```bash
cat outputs/vlm_result_latest.json
cat outputs/parts_request_latest.json
curl -s http://127.0.0.1:8000/api/state | python -m json.tool
```

`POST /api/vlm-result`는 이미 생성된 JSON을 서버로 직접 전달해 UI만 시험할 때 사용하는 개발용 엔드포인트입니다. 일반 시연은 UI에서 설명서를 업로드하는 흐름으로 진행합니다.

## 6. 확인된 범위와 남은 검증

- **확인됨:** 저장된 이미지 2장으로 Fine-tuned Qwen3-VL + LoRA 추론 성공, `detected_parts` 7종 반환, JSON 직접 POST (`ok: true`, `recognized: 7`), UI 서버 동작.
- **확인됨:** RealSense D435i 장치 연결, 640×480 RGB 촬영, 1280×720 BGR8의 15/10/6FPS 지원 프로파일 확인.
- **추가 검증 필요:** **RealSense로 촬영한 현재 Observation을 이용해 UI에 부품 체크박스가 끝까지 정상 표시되는지.** 이전 테스트에서 분석 완료 표시와 0종 UI가 함께 나타난 화면이 있었음. 실제 기기 PC에서 VLM 출력, `outputs/vlm_result_latest.json`, `/api/state`, 브라우저 화면을 함께 확인할 것.
- **미구현:** Task Manager / ACT / 실제 로봇 명령. UI 배너의 `ACT not connected`는 정상적인 현 버전 상태입니다.

## 7. 문제 해결

| 증상 | 확인 사항 |
|---|---|
| `RuntimeError: Couldn't resolve requests` | Python HTTP requests 문제가 아니라 RealSense 스트림 설정 오류. `infer.py`에서 `1280,720,bgr8,15` 확인, 다른 카메라 프로세스 종료, USB 3.x 연결 및 지원 프로파일 재확인. |
| UI가 `분석 완료`인데 부품이 0종 | `cat outputs/vlm_result_latest.json` 및 `curl -s http://127.0.0.1:8000/api/state` 비교. JSON 출력이 비었는지, 서버 상태가 전달됐는지 확인. |
| `ACT not connected` | 현재 예상된 상태. ACT 실행 코드는 아직 연결되지 않았음. |
| `curl: (7) Failed to connect` | `python server.py` 실행 터미널을 `Ctrl+C`로 종료했는지 확인. |
| GPU 메모리 부족 | 4-bit LoRA 로딩 여부와 동시 GPU 프로세스, `observation_max_edge` 및 `manual_max_edge` 검토. |
| Adapter 로딩 실패 | `adapter_config.json`, `adapter_model.safetensors` 및 processor/tokenizer 파일, 기본 모델 ID 일치 여부 확인. |

## 8. 추후 ACT 통합 계획 (현재 미구현)

이번 시연에서 ACT가 담당할 고정 순서 동작은 **조이스틱 모듈 → 2채널 릴레이 모듈 → 서보모터를 각각 집어서 접시에 놓기**입니다. 예정된 방식은 **3부품 연속 Pick & Place를 1 Episode로 기록하고 약 100 Episodes 수집한 뒤, 단일 ACT 정책으로 학습**하는 것입니다. 아직 성능이나 로봇 구동은 검증되지 않았습니다.

```text
UI [선택 확인]
    ↓ selected_parts
Backend
    ↓
[추후] Task Manager
    ↓ 선택 부품이 지원되는 3종 조합인지 검사
[추후] 단일 ACT Executor
    ↓ 카메라 관측 + 로봇 상태 → Action Chunk
[추후] Robot SDK / 안전 제한
    ↓
6-DOF Robot Arm → 접시
    ↓
[추후] 작업 완료/실패 상태 UI 전달
```

- UI에 7종이 표시될 수 있어도 **실제로 ACT가 지원할 조합은 3종 고정**입니다. 임의의 부품 조합/순서를 지원한다고 설명하지 마세요.
- VLM은 부품 이름만 출력하고 **좌표나 로봇 제어 Action을 생성하지 않습니다.**
- 단일 연속 ACT 실행의 특성상 작업 단계 전환, 물체 미끄러짐, 완료 검증이 위험 요소입니다. 첫 시험은 로봇 동작 안전 제한과 수동 중단 기능을 갖춰서 진행합니다.

## 9. GitHub 업로드: Git LFS 필수 고려

GitHub 일반 Git 파일은 100MB를 넘으면 push가 차단됩니다. `adapter_model.safetensors`가 약 **127MiB**이므로 Git LFS 또는 별도 모델 배포 수단이 필요합니다. 이 문서의 `prepare_github_repo.sh`는 원본 프로젝트를 새 폴더로 복사하고 팀원 Adapter 전체를 포함합니다. **GitHub 저장소 생성/푸시는 사용자가 직접** 해야 합니다.

```bash
# 원본 노트북에서
bash prepare_github_repo.sh
cd ~/VLM_6DOF_GitHub

# git-lfs 설치 필요 (Ubuntu: sudo apt install git-lfs)
git init
git lfs install
git lfs track 'models/final_adapter/*.safetensors'
git add .gitattributes

git add .
git status
git commit -m 'Add RealSense Qwen3-VL UI inference system'

git branch -M main
git remote add origin https://github.com/USERNAME/REPOSITORY.git
git push -u origin main
```

Git LFS 저장/전송 할당량과 저장소 공개 범위를 확인하세요. 팀원 학습 결과 및 설명서 이미지에 대한 공개 권한도 확인해야 합니다. 기본 모델 원본 및 `qlora_training/checkpoints/`의 훈련 중간 결과는 업로드할 필요가 없습니다. **로봇 PC에서 Git LFS를 설치하고 `git lfs pull`로 Adapter 실파일이 내려왔는지 확인하세요.**

## 10. 로봇 PC에서 인수인계 체크리스트

- [ ] 프로젝트 소스 전체와 `models/final_adapter/` 복원 (`adapter_model.safetensors` 실제 크기 확인)
- [ ] `config.json`의 Adapter 경로를 **로봇 PC의 절대경로**로 변경
- [ ] NVIDIA / PyTorch CUDA `True` 확인
- [ ] D435i 장치와 지원 RGB 프로파일 확인
- [ ] `infer.py`: 1280×720 BGR8 15FPS / `config.json`: ROI `[6,12,998,708]`
- [ ] `test_infer.py` 저장 이미지 추론 성공
- [ ] `python server.py` 및 `http://127.0.0.1:8000` 접속
- [ ] **실제 RealSense 촬영 → VLM JSON → UI 부품 표시 검증**
- [ ] 선택 확인 후 `parts_request_latest.json` 파일 확인
- [ ] ACT 연동 전까지 실제 로봇 제어는 수행하지 않음
