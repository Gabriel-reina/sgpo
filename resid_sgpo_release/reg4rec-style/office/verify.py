import json
import numpy as np
import torch
from runtime import ROOT, METHODS, CONFIG
from statistics import summarize

def main():
    assert len(list((ROOT / 'checkpoints').rglob('*.pt'))) == 7
    assert not any(((ROOT / 'checkpoints' / f'seed{s}').exists() for s in [43, 44, 45, 46]))
    expected = json.loads((ROOT / 'references/expected_metrics.json').read_text())
    for method in METHODS:
        state = torch.load(ROOT / f'checkpoints/seed42/{method}.pt', map_location='cpu', weights_only=True)
        assert state['step'] == 600 and state['config']['levels'] == 6 and (state['config']['code_size'] == 16)
        with np.load(ROOT / f'references/seed42/{method}/test-ranks.npz') as archive:
            for matching in ['exact', 'mask0-3']:
                ranks = archive[matching].astype(float)
                assert len(ranks) == CONFIG['test_requests']
                for k in [5, 10, 20]:
                    good = (ranks > 0) & (ranks <= k)
                    safe = np.maximum(ranks, 1)
                    scores = {f'Recall@{k}': float(good.mean()), f'NDCG@{k}': float(np.where(good, 1 / np.log2(safe + 1), 0).mean()), f'MRR@{k}': float(np.where(good, 1 / safe, 0).mean())}
                    for (metric, value) in scores.items():
                        assert abs(value - expected['per_seed']['42'][method][matching]['all'][metric]) < 1e-12
    raw = {s: {m: values['exact']['all'] for (m, values) in methods.items()} for (s, methods) in expected['per_seed'].items()}
    actual = summarize(raw)
    saved = json.loads((ROOT / 'references/statistics.json').read_text())
    for (key, values) in actual['summary'].items():
        for (method, fields) in values.items():
            for (field, value) in fields.items():
                assert abs(value - saved['summary'][key][method][field]) < 1e-12
    for (key, test) in actual['paired_tests'].items():
        assert abs(test['t'] - saved['paired_tests'][key]['t']) < 1e-12
        assert abs(test['p'] - saved['paired_tests'][key]['p']) < 1e-12
    search = json.loads((ROOT / 'references/validation_search.json').read_text())
    selected = json.loads((ROOT / 'references/selected_parameters.json').read_text())
    for (method, grid) in CONFIG['search_grids'].items():
        rows = [r for r in search if r['method'] == method]
        assert len(rows) == 6 and sorted((r['value'] for r in rows)) == sorted(grid)
        for row in rows:
            assert abs(row['validation_score'] - row['validation_metrics']['exact']['all']['NDCG@10']) < 1e-12
        best = max((r['validation_score'] for r in rows))
        tied = [r for r in rows if best - r['validation_score'] <= 1e-12]
        chosen = min(tied, key=lambda r: (r['value'] != CONFIG['search_tie_preferences'][method], r['value']))
        assert chosen['value'] == selected[method]['value'] == CONFIG['selected_coefficients'][method]
    print('Verified seven checkpoints, 24 validation trials, selected parameters and five-seed TEST statistics.')
if __name__ == '__main__':
    main()
