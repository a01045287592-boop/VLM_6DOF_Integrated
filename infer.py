"""Two-image Qwen3-VL + PEFT adapter inference. CUDA required for default 4-bit mode."""
import gc
import json
import re
from pathlib import Path

PROMPT = '''당신은 조립 작업을 지원하는 로봇의 시각 인식 시스템입니다.
첫 번째 이미지는 글로 된 조립 설명서(Manual)입니다. 별도 부품 목록이 없어도 STEP 문장 전체에서 필요한 부품명을 파악하세요.
두 번째 이미지는 RealSense가 촬영한 현재 작업 환경(Observation)입니다.
설명서에 언급된 부품 중 현재 작업 환경에서 실제로 확인되는 부품명만 선택하세요.
설명서에 등장해도 Observation에 없다면 제외하고, Observation에 있어도 설명서에 등장하지 않으면 제외하세요.
로봇팔과 작업대는 부품이 아닙니다. 존재하지 않는 부품을 추측하지 마세요.
Manual에 사용된 부품명 표기를 그대로 사용하고, 처음 언급된 순서대로 중복 없이 출력하세요.
부품 위치, 좌표, 수량 및 이유는 출력하지 마세요.
다음 JSON만 출력하세요: {"detected_parts": ["부품명"]}
매칭되는 부품이 없으면 {"detected_parts": []} 입니다.'''


def parse_parts(raw):
    raw = raw.strip()
    # Some checkpoints still add markdown/code fences; parse the object only.
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r'\{[\s\S]*\}', raw)
        if not match:
            raise ValueError(f'모델이 JSON을 출력하지 않았습니다: {raw[:450]}')
        obj = json.loads(match.group())
    if not isinstance(obj, dict) or not isinstance(obj.get('detected_parts'), list):
        raise ValueError(f'detected_parts 배열이 없습니다: {raw[:450]}')
    parts = obj['detected_parts']
    if len(parts) > 60 or any(not isinstance(x, str) or not 0 < len(x.strip()) <= 80 for x in parts):
        raise ValueError('detected_parts 항목 형식이 잘못됐습니다.')
    return {'detected_parts': list(dict.fromkeys(x.strip() for x in parts))}


class VLM:
    def __init__(self, config):
        self.cfg = config
        self.model = None
        self.processor = None

    def load(self):
        if self.model is not None:
            return
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration, BitsAndBytesConfig
        from peft import PeftModel
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA GPU를 찾지 못했습니다. torch CUDA 버전을 확인하세요.')
        adapter = Path(self.cfg['adapter_path']).expanduser()
        if not (adapter / 'adapter_config.json').is_file():
            raise FileNotFoundError(f'LoRA Adapter 없음: {adapter}/adapter_config.json')
        if not list(adapter.glob('adapter_model.*')):
            raise FileNotFoundError(f'Adapter 가중치 없음: {adapter}/adapter_model.safetensors')
        print('[VLM] Loading base model and adapter (first call may download model files)...', flush=True)
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type='nf4',
            bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
        base = Qwen3VLForConditionalGeneration.from_pretrained(
            self.cfg.get('model_id', 'Qwen/Qwen3-VL-4B-Instruct'),
            quantization_config=quant_config, device_map={'': 0},
            torch_dtype=torch.float16, attn_implementation='sdpa')
        self.model = PeftModel.from_pretrained(base, str(adapter), is_trainable=False)
        self.model.eval()
        self.model.config.use_cache = True
        # Prefer the processor saved by the team if present, otherwise the base processor.
        source = str(adapter) if (adapter / 'preprocessor_config.json').exists() else self.cfg.get('model_id', 'Qwen/Qwen3-VL-4B-Instruct')
        self.processor = AutoProcessor.from_pretrained(source)
        print('[VLM] Model + adapter ready', flush=True)

    def predict(self, manual_file, observation_file):
        import torch
        from PIL import Image
        self.load()
        with Image.open(manual_file) as img:
            manual = img.convert('RGB')
        with Image.open(observation_file) as img:
            observation = img.convert('RGB')
        def resize(im, limit):
            if max(im.size) > limit:
                im.thumbnail((limit, limit), Image.Resampling.LANCZOS)
            return im
        manual = resize(manual, int(self.cfg.get('manual_max_edge', 1400)))
        observation = resize(observation, int(self.cfg.get('observation_max_edge', 800)))
        messages = [{'role': 'user', 'content': [
            {'type': 'text', 'text': 'Image 1 (Manual):'},
            {'type': 'image', 'image': manual},
            {'type': 'text', 'text': 'Image 2 (Observation):'},
            {'type': 'image', 'image': observation},
            {'type': 'text', 'text': self.cfg.get('prompt', PROMPT)},
        ]}]
        inputs = self.processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors='pt')
        inputs = inputs.to(self.model.device)
        with torch.inference_mode():
            ids = self.model.generate(**inputs,
                max_new_tokens=int(self.cfg.get('max_new_tokens', 256)),
                do_sample=False)
        new_tokens = ids[0][inputs['input_ids'].shape[-1]:]
        raw = self.processor.decode(new_tokens, skip_special_tokens=True)
        print('[VLM] Raw:', raw, flush=True)
        result = parse_parts(raw)
        del inputs, ids
        gc.collect()
        torch.cuda.empty_cache()
        return result, raw


def capture_realsense(dst, cfg):
    import numpy as np
    import cv2
    import pyrealsense2 as rs
    pipeline = rs.pipeline()
    conf = rs.config()
    conf.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 15)
    pipeline.start(conf)
    try:
        # Let auto-exposure stabilize; avoid immediately returning a dark frame.
        frame = None
        for _ in range(25):
            frame = pipeline.wait_for_frames(timeout_ms=10000).get_color_frame()
        if not frame:
            raise RuntimeError('RealSense RGB frame not available')
        rgb = np.asanyarray(frame.get_data()).copy()
        roi = cfg.get('roi')
        if roi is not None:
            x, y, w, h = map(int, roi)
            if x < 0 or y < 0 or w <= 0 or h <= 0 or x + w > rgb.shape[1] or y + h > rgb.shape[0]:
                raise ValueError(f'Invalid ROI: {roi}, frame={rgb.shape}')
            rgb = rgb[y:y+h, x:x+w]
        if not cv2.imwrite(str(dst), rgb):
            raise RuntimeError('카메라 이미지 저장 실패')
    finally:
        pipeline.stop()


def get_observation(dst, cfg):
    source = cfg.get('observation_file')
    if source:
        from shutil import copy2
        src = Path(source).expanduser().resolve()
        if not src.is_file():
            raise FileNotFoundError(f'테스트 Observation 파일 없음: {src}')
        copy2(src, dst)
        return 'file'
    capture_realsense(dst, cfg)
    return 'realsense'
