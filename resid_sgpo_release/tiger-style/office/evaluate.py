import argparse, json
from pathlib import Path
import numpy as np
import torch
from runtime import ROOT, METHODS, load_checkpoint
from resid_gr.metrics import report

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--all', action='store_true')
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--split', choices=['valid', 'test'], default='test')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.all == bool(args.checkpoint):
        parser.error('Choose --all or --checkpoint')
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=False)
    jobs = [(method, ROOT / f'checkpoints/seed42/{method}.pt') for method in METHODS] if args.all else [('checkpoint', args.checkpoint)]
    expected = json.loads((ROOT / 'references/expected_metrics.json').read_text())['per_seed']['42']
    results = {}
    for (method, checkpoint) in jobs:
        (model, splits, sids, frequency, groups, trie, audit) = load_checkpoint(checkpoint)
        (metrics, ranks) = report(model, splits[args.split], sids, trie, groups, return_ranks=True)
        if args.all and args.split == 'test':
            reference = expected[method]
            for (matching, group_metrics) in metrics.items():
                for (group, values) in group_metrics.items():
                    for (key, value) in values.items():
                        want = reference[matching][group][key]
                        if abs(value - want) > 1e-12:
                            raise AssertionError(f'{method}/{matching}/{group}/{key}: {value} != {want}')
        results[f'42-{method}'] = metrics
        np.savez_compressed(args.output / f'{method}-ranks.npz', **ranks)
        (args.output / 'metrics.json').write_text(json.dumps(results, indent=2))
        print(f'Completed {method}', flush=True)
    (args.output / 'DONE').write_text('completed\n')
if __name__ == '__main__':
    main()
