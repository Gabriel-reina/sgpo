import argparse, concurrent.futures, json, subprocess, sys
from pathlib import Path
from runtime import ROOT, CONFIG

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)

    def execute(method, value):
        name = method + '-' + str(value).replace('.', 'p')
        dest = output / name
        command = [sys.executable, str(ROOT / 'train.py'), '--method', method, '--seed', '42', '--coefficient', str(value), '--output', str(dest)]
        with (output / (name + '.log')).open('w') as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        records = json.loads((dest / 'valid-checkpoints.json').read_text())
        record = next((r for r in records if r['step'] == 600))
        return dict(method=method, value=value, step=600, validation_score=record['metrics']['exact']['all']['NDCG@10'], validation_metrics=record['metrics'])
    rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(execute, method, value) for (method, values) in CONFIG['search_grids'].items() for value in values]
        for future in concurrent.futures.as_completed(futures):
            rows.append(future.result())
            (output / 'validation_search.json').write_text(json.dumps(rows, indent=2))
    selected = {}
    for method in CONFIG['search_grids']:
        candidates = [r for r in rows if r['method'] == method]
        best = max((r['validation_score'] for r in candidates))
        tied = [r for r in candidates if best - r['validation_score'] <= 1e-12]
        chosen = min(tied, key=lambda r: (r['value'] != CONFIG['search_tie_preferences'][method], r['value']))
        selected[method] = dict(value=chosen['value'], validation_score=chosen['validation_score'])
    (output / 'selected_parameters.json').write_text(json.dumps(selected, indent=2))
    (output / 'DONE').write_text('completed\n')
if __name__ == '__main__':
    main()
