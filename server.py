#!/usr/bin/env python3
"""RaccoonBot 3-stage UI local prototype. No Ollama/RealSense/ACT connected."""
import json
import os
import threading
import traceback
import time
from datetime import datetime
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / 'config.json'
from infer import VLM, get_observation
MODEL_HOLDER = {}

UPLOADS = ROOT / 'uploads'
OUTPUTS = ROOT / 'outputs'
UPLOADS.mkdir(exist_ok=True)
OUTPUTS.mkdir(exist_ok=True)
LOCK = threading.RLock()
STATE = {'revision': 0, 'manual_filename': None, 'manual_uploaded': False, 'result': {'detected_parts': []}, 'request': None, 'robot_status': 'idle', 'vlm_status': 'idle', 'vlm_error': None, 'observation_source': None}
SAMPLE = {'detected_parts': ['서보모터', '조이스틱 모듈', '브레드보드', '나사', '냉각 팬', '건전지 홀더', '2채널 릴레이 모듈']}

class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)

    def json_response(self, code, obj):
        raw = json.dumps(obj, ensure_ascii=False).encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Length', str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == '/api/state':
            with LOCK:
                return self.json_response(200, dict(STATE))
        if path == '/api/health':
            return self.json_response(200, {'ok': True, 'mode': 'peft-adapter', 'vlm_connected': True, 'robot_connected': False})
        # Strict allowlist: do not publish adapter paths, uploaded manuals, config or private files.
        if path in ('/', '/index.html'):
            return super().do_GET()
        return self.json_response(404, {'error': 'not found'})

    def do_POST(self):
        path = urlsplit(self.path).path
        try:
            length = int(self.headers.get('Content-Length', '0'))
            if length <= 0 or length > 12_000_000:
                raise ValueError('전송 크기는 12MB 이하여야 합니다.')
            raw = self.rfile.read(length)
            if path == '/api/analyze':
                with LOCK:
                    if not STATE['manual_uploaded'] or not STATE.get('manual_path'):
                        raise ValueError('먼저 설명서 이미지를 업로드하세요.')
                    if STATE['vlm_status'] == 'analyzing':
                        raise ValueError('이미 분석 중입니다.')
                    STATE['vlm_status'] = 'analyzing'
                    STATE['vlm_error'] = None
                    STATE['result'] = {'detected_parts': []}
                    STATE['revision'] += 1
                    token = STATE['revision']
                    manual = STATE['manual_path']
                threading.Thread(target=analyze_worker, args=(manual, token), daemon=True).start()
                return self.json_response(202, {'ok': True, 'status': 'analyzing'})
            if path == '/api/manual':
                ct = self.headers.get('Content-Type', '').split(';')[0].strip().lower()
                ext = {'image/png': '.png', 'image/jpeg': '.jpg', 'image/webp': '.webp'}.get(ct)
                if not ext:
                    raise ValueError('PNG, JPG, WEBP 이미지만 업로드할 수 있습니다.')
                valid = (ext == '.png' and raw.startswith(b'\x89PNG\r\n\x1a\n')) or (ext == '.jpg' and raw.startswith(b'\xff\xd8\xff')) or (ext == '.webp' and raw[0:4] == b'RIFF' and raw[8:12] == b'WEBP')
                if not valid: raise ValueError('이미지 파일 내용이 올바르지 않습니다.')
                original = self.headers.get('X-Filename', 'manual')
                safe = ''.join(c for c in original if c.isalnum() or c in '._-')[:80] or 'manual'
                target = UPLOADS / ('manual_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f') + ext)
                target.write_bytes(raw)
                with LOCK:
                    STATE.update(manual_filename=safe, manual_path=str(target), manual_uploaded=True, result={'detected_parts': []}, robot_status='idle', request=None, vlm_status='idle', vlm_error=None)
                    STATE['revision'] += 1
                return self.json_response(200, {'ok': True, 'filename': safe, 'stored_as': target.name, 'vlm_executed': False})
            if path not in ('/api/vlm-result', '/api/demo-result', '/api/request', '/api/reset', '/api/demo-finish'):
                return self.json_response(404, {'error':'not found'})
            payload = json.loads(raw.decode('utf-8'))
            if path == '/api/demo-result':
                payload = SAMPLE
            if path == '/api/reset':
                with LOCK:
                    STATE.update(manual_filename=None, manual_path=None, manual_uploaded=False, result={'detected_parts': []}, request=None, robot_status='idle', vlm_status='idle', vlm_error=None)
                    STATE['revision'] += 1
                return self.json_response(200, {'ok': True})
            if path in ('/api/vlm-result', '/api/demo-result'):
                parts = normalize(payload)
                with LOCK:
                    STATE['result'] = {'detected_parts': parts}
                    STATE['revision'] += 1
                    STATE['robot_status'] = 'idle'
                    STATE['vlm_status'] = 'ready'
                    STATE['request'] = None
                    rev = STATE['revision']
                return self.json_response(200, {'ok': True, 'revision': rev, 'recognized': len(parts), 'demo': path == '/api/demo-result'})
            if path == '/api/request':
                parts = payload.get('selected_parts') if isinstance(payload, dict) else None
                if not isinstance(parts, list) or not parts or not all(isinstance(x, str) and x.strip() for x in parts):
                    raise ValueError('선택한 부품명이 필요합니다.')
                with LOCK:
                    recognized = set(STATE['result']['detected_parts'])
                    if any(x not in recognized for x in parts):
                        raise ValueError('현재 인식된 부품만 요청할 수 있습니다.')
                    request = {'command': 'SUPPLY_PARTS', 'selected_parts': list(dict.fromkeys(parts)), 'created_at': datetime.now().isoformat(timespec='seconds'), 'robot_executed': False}
                    STATE['request'] = request
                    STATE['robot_status'] = 'waiting_for_robot'
                    STATE['revision'] += 1
                    (OUTPUTS / 'parts_request_latest.json').write_text(json.dumps(request, ensure_ascii=False, indent=2), encoding='utf-8')
                return self.json_response(200, {'ok': True, 'request': request, 'robot_executed': False})
            if path == '/api/demo-finish':
                with LOCK:
                    if not STATE['request']: raise ValueError('요청이 없습니다.')
                    STATE['robot_status'] = 'demo_completed'
                    STATE['revision'] += 1
                return self.json_response(200, {'ok': True, 'robot_executed': False})
        except (ValueError, UnicodeError, json.JSONDecodeError) as e:
            return self.json_response(400, {'error': str(e)})

def normalize(payload):
    if not isinstance(payload, dict): raise ValueError('JSON 객체가 필요합니다.')
    keys = ('detected_parts', 'matched_parts', 'parts', 'objects', 'available_parts')
    arr = next((payload[k] for k in keys if isinstance(payload.get(k), list)), None)
    if arr is None: raise ValueError('detected_parts 배열이 없습니다.')
    if len(arr) > 100: raise ValueError('한 번에 100개 이상은 사용할 수 없습니다.')
    parts = []
    for item in arr:
        if isinstance(item, str): name = item.strip()
        elif isinstance(item, dict):
            if any(item.get(k) is False for k in ('detected', 'present', 'exists', 'found', 'matched')): continue
            name = str(item.get('name') or item.get('part') or item.get('label') or item.get('part_name') or '').strip()
        else: continue
        if name and len(name) <= 100 and name not in parts: parts.append(name)
    return parts

def analyze_worker(manual_file, token):
    try:
        cfg = json.loads(CONFIG_PATH.read_text(encoding='utf-8'))
        observation = UPLOADS / ('observation_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '.png')
        source = get_observation(observation, cfg)
        if 'model' not in MODEL_HOLDER:
            MODEL_HOLDER['model'] = VLM(cfg)
        result, raw = MODEL_HOLDER['model'].predict(manual_file, observation)
        (OUTPUTS / 'vlm_result_latest.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
        (OUTPUTS / 'vlm_raw_latest.txt').write_text(raw, encoding='utf-8')
        with LOCK:
            # Do not publish stale inference if a different manual was uploaded.
            if STATE.get('manual_path') != manual_file:
                return
            STATE['result'] = result
            STATE['vlm_status'] = 'ready'
            STATE['observation_source'] = source
            STATE['revision'] += 1
        print('[VLM] Detected:', result['detected_parts'], flush=True)
    except Exception as exc:
        traceback.print_exc()
        with LOCK:
            if STATE.get('manual_path') == manual_file:
                STATE['vlm_status'] = 'analysis_failed'
                STATE['vlm_error'] = str(exc)
                STATE['revision'] += 1


if __name__ == '__main__':
    port = int(os.environ.get('PORT', '8000'))
    server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    print(f'6-DOF Robot Arm UI: http://127.0.0.1:{port}')
    print('VLM -> UI: POST /api/vlm-result')
    print('Fine-tuned Qwen3-VL + camera/file observation enabled. ACT not connected.')
    try: server.serve_forever()
    except KeyboardInterrupt: pass
    finally: server.server_close()
