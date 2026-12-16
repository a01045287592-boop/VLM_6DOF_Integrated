import argparse
import json
from pathlib import Path
from infer import VLM

p = argparse.ArgumentParser(description='Test Qwen3-VL + LoRA on two image files')
p.add_argument('--manual', required=True)
p.add_argument('--observation', required=True)
p.add_argument('--config', default='config.json')
a = p.parse_args()
config = json.loads(Path(a.config).read_text(encoding='utf-8'))
result, raw = VLM(config).predict(a.manual, a.observation)
print(json.dumps(result, ensure_ascii=False, indent=2))
Path('outputs').mkdir(exist_ok=True)
Path('outputs/vlm_result_latest.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
