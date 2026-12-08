from dataclasses import asdict
from pathlib import Path
import hashlib
import json
from .model import Config
from .paths import ROOT, DATA, RESULTS
from .utils.repro_manifest import build_manifest


def make_manifest():
    audit = json.loads((RESULTS / 'validation.json').read_text(encoding='utf-8'))
    params = asdict(Config())
    params.update(window_selected_on_january=audit['window'],
                  load_forecast='same_weekday_mean', bootstrap_seed=20260911,
                  bootstrap_samples=2000, block_days=7)
    inputs = sorted(DATA.rglob('*.xlsx'))
    obj = build_manifest(inputs, 20260911, params, 'python run.py',
                         ['numpy', 'pandas', 'scipy', 'matplotlib', 'openpyxl'])
    for item in obj['input_files']:
        item['path'] = Path(item['path']).relative_to(ROOT).as_posix()
    code = [ROOT / 'run.py', *sorted((ROOT / 'src').rglob('*.py'))]
    obj['code_sha256'] = {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in code}
    obj['result_sha256'] = {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(RESULTS.glob('*.csv'))}
    obj['run_seconds'] = audit['runtime_seconds']
    (RESULTS / '复现清单.json').write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')
