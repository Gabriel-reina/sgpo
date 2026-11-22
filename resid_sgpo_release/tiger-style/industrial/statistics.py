import argparse, json
from pathlib import Path
import numpy as np
from scipy.stats import ttest_rel
from runtime import ROOT, METHODS, SEEDS, CONFIG

def summarize(data):
    summary = {}
    tests = {}
    for metric in ['Recall', 'NDCG', 'MRR']:
        for k in [5, 10, 20]:
            key = f'{metric}@{k}'
            arrays = {m: np.array([data[str(s)][m][key] for s in SEEDS]) for m in METHODS}
            summary[key] = {m: dict(mean=float(a.mean()), std=float(a.std(ddof=1))) for (m, a) in arrays.items()}
            ordered = sorted(METHODS, key=lambda m: summary[key][m]['mean'], reverse=True)
            (best, runner) = ordered[:2]
            (t, p) = ttest_rel(arrays[best], arrays[runner])
            tests[key] = dict(best=best, runner_up=runner, t=float(t), p=float(p), significant=bool(p < 0.05), n_seeds=len(SEEDS), df=len(SEEDS) - 1, n_test_requests=CONFIG['test_requests'], mean_paired_difference=float(np.mean(arrays[best] - arrays[runner])))
    return dict(per_seed=data, summary=summary, paired_tests=tests, seeds=SEEDS, requests=CONFIG['test_requests'], split='TEST', step=600, matching='exact', evaluation_beam=20)

def markdown(result):
    lines = ['# ' + CONFIG['display_name'] + ' six-method comparison', '', 'Seeds42–46; actual600step; TEST overall; evaluation beam20; exact matching. HR is percent; NDCG and MRR are raw values. Best values are bold.']
    for seed in SEEDS:
        data = result['per_seed'][str(seed)]
        lines += ['', f'## Seed{seed}', '', '| Method / metric | @5 | @10 | @20 |', '|---|---:|---:|---:|']
        for metric in ['Recall', 'NDCG', 'MRR']:
            for method in METHODS:
                cells = []
                for k in [5, 10, 20]:
                    key = f'{metric}@{k}'
                    value = data[method][key]
                    text = f'{value * 100:.4f}' if metric == 'Recall' else f'{value:.6f}'
                    if value == max((data[m][key] for m in METHODS)):
                        text = '**' + text + '**'
                    cells.append(text)
                lines.append('| ' + method.upper().replace('_', '-') + ' / ' + ('HR (%)' if metric == 'Recall' else metric) + ' | ' + ' | '.join(cells) + ' |')
    lines += ['', '## Mean ± sample standard deviation', '', '| Metric | ' + ' | '.join((m.upper().replace('_', '-') for m in METHODS)) + ' |', '|---|' + '---:|' * len(METHODS)]
    for (key, values) in result['summary'].items():
        cells = []
        for method in METHODS:
            value = values[method]
            scale = 100 if key.startswith('Recall') else 1
            text = f"{value['mean'] * scale:.6f} ± {value['std'] * scale:.6f}"
            if value['mean'] == max((x['mean'] for x in values.values())):
                text = '**' + text + '**'
            cells.append(text)
        lines.append('| ' + key.replace('Recall', 'HR (%)') + ' | ' + ' | '.join(cells) + ' |')
    lines += ['', '## Paired significance', '', 'Two-sided paired t over five RL seeds, df4; best mean versus runner-up; unadjusted p<0.05. Each seed is evaluated on the same ' + str(CONFIG['test_requests']) + ' test requests.', '', '| Metric | Best | Runner-up | t | p | p<0.05 |', '|---|---|---|---:|---:|---|']
    for (key, test) in result['paired_tests'].items():
        lines.append(f"| {key.replace('Recall', 'HR')} | {test['best'].upper()} | {test['runner_up'].upper().replace('_', '-')} | {test['t']:.6f} | {test['p']:.8f} | {('Yes' if test['significant'] else 'No')} |")
    return '\n'.join(lines) + '\n'

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--runs', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    if args.runs:
        data = {}
        for seed in SEEDS:
            data[str(seed)] = {}
            for method in METHODS:
                metrics = json.loads((args.runs / f'seed{seed}-{method}/test-final600.json').read_text())
                data[str(seed)][method] = metrics['exact']['all']
    else:
        raw = json.loads((ROOT / 'references/expected_metrics.json').read_text())['per_seed']
        data = {str(s): {m: raw[str(s)][m]['exact']['all'] for m in METHODS} for s in SEEDS}
    result = summarize(data)
    (args.output / 'statistics.json').write_text(json.dumps(result, indent=2))
    (args.output / 'results.md').write_text(markdown(result))
    print('Saved five-seed statistics', flush=True)
if __name__ == '__main__':
    main()
