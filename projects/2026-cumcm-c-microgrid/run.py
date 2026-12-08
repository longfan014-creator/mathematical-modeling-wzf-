"""Run the complete calculation with: python run.py"""
import argparse
import importlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent


def check():
    missing = []
    for name in ('numpy', 'pandas', 'scipy', 'matplotlib', 'openpyxl'):
        try:
            importlib.import_module(name)
        except ImportError:
            missing.append(name)
    if missing:
        raise RuntimeError('Missing packages: ' + ', '.join(missing) +
                           '\nInstall once: python -m pip install -r requirements.txt')
    files = [ROOT / 'data' / f'附件{i}.xlsx' for i in range(1, 5)]
    files += [ROOT / 'data/附件5' / f'{name}.xlsx'
              for name in ('result1', 'result2', 'result3', 'result4-2', 'result4-3')]
    files += [ROOT / 'assets/fonts/FandolHei-Regular.otf']
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(f'Missing bundled file: {path.relative_to(ROOT)}')
    print('CHECK PASS', flush=True)


def execute(command):
    check()
    if command == 'check':
        from src.forecast import load_inputs
        data = load_inputs()
        print({key: list(value.shape) for key, value in data.items()}, flush=True)
        return
    from src.paths import RESULTS
    RESULTS.mkdir(exist_ok=True)
    status = RESULTS / 'run_status.json'
    started = time.time()
    def report(state, **extra):
        status.write_text(json.dumps({'status': state, 'command': command,
                                     'elapsed_seconds': round(time.time() - started, 2),
                                     **extra}, ensure_ascii=False, indent=2), encoding='utf-8')
    report('running')
    try:
        if command in ('all', 'solve'):
            (RESULTS / 'smoke_summary.json').unlink(missing_ok=True)
        if command in ('all', 'solve', 'smoke'):
            from src.solver import main
            print('[1/4] Solving models and exporting workbooks...', flush=True)
            main(smoke=command == 'smoke')
        if command in ('all', 'solve', 'export'):
            from src.template_export import export_saved
            export_saved()
        if command in ('all', 'solve', 'validate', 'export'):
            from src.validation import validate
            print('[2/4] Validating balances, fees and workbooks...', flush=True)
            validate(RESULTS)
        if command in ('all', 'plot'):
            from src.visualization import make_figures
            print('[3/4] Exporting figures...', flush=True)
            make_figures()
        if command != 'smoke':
            from src.manifest import make_manifest
            print('[4/4] Writing reproducibility manifest...', flush=True)
            make_manifest()
        report('complete' if command == 'all' else 'partial_complete')
        print('DONE: results/ (figures: results/figures/)', flush=True)
    except Exception as exc:
        report('failed', error=str(exc))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', nargs='?', default='all',
                        choices=('all', 'check', 'smoke', 'solve', 'plot', 'validate', 'export'))
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix='microgrid_mpl_') as cache:
        os.environ['MPLCONFIGDIR'] = cache
        os.environ['MPLBACKEND'] = 'Agg'
        execute(args.command)


if __name__ == '__main__':
    main()
