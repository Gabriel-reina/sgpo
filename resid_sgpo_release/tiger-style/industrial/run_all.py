import argparse, concurrent.futures, json, subprocess, sys
from pathlib import Path
from runtime import ROOT, METHODS, SEEDS, CONFIG

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--selection', type=Path)
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    selected = json.loads(args.selection.read_text()) if args.selection else CONFIG['selected_coefficients']

    def execute(seed, method):
        dest = output / f'seed{seed}-{method}'
        command = [sys.executable, str(ROOT / 'train.py'), '--method', method, '--seed', str(seed), '--output', str(dest), '--evaluate-test']
        value = selected.get(method)
        if isinstance(value, dict):
            value = value['value']
        if value is not None:
            command += ['--coefficient', str(value)]
        with (output / f'seed{seed}-{method}.log').open('w') as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        return f'{seed}-{method}'
    completed = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(execute, seed, method) for seed in SEEDS for method in METHODS]
        for future in concurrent.futures.as_completed(futures):
            completed.append(future.result())
            (output / 'status.json').write_text(json.dumps(dict(completed=completed, total=30), indent=2))
    (output / 'DONE').write_text('completed\n')
if __name__ == '__main__':
    main()
