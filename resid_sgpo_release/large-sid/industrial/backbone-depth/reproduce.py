import argparse
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parent
reg4rec = root.parent / 'REG4Rec'
coefficients = {'grpo': None, 'gspo': None, 'grpo_s': 0.1, 'gtpo': 0.25,
                'aepo': 0.5, 'sapo': 1.05, 'sgpo': 1.5}
parser = argparse.ArgumentParser()
parser.add_argument('--depth', type=int, choices=(4, 6), required=True)
parser.add_argument('--method', choices=('pretrain', *coefficients), required=True)
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--train', action='store_true')
args = parser.parse_args()
if args.train and args.method == 'pretrain':
    parser.error('--train requires an RL method')
weights = root / 'checkpoints' / f'depth-{args.depth}'
data = reg4rec / 'inputs/data'
code = reg4rec / 'fair-search-v1/code'
if args.train:
    lr = {4: '2e-5', 6: '6.1237e-6'}[args.depth]
    training_code = code if args.method == 'sapo' else reg4rec / 'main/code'
    command = [training_code / 'train_final.py', '--method', args.method, '--seed', '44',
               '--positions', '8', '--checkpoint', weights / 'pretrain.pt', '--data', data,
               '--output', args.output, '--lr', lr, '--kl', '0.01', '--clip', '0.05',
               '--interval', '64', '--evaluate-test']
    coefficient = coefficients[args.method]
    if coefficient is not None:
        command += ['--coefficient', coefficient]
else:
    command = [code / 'eval_test.py', weights / f'{args.method}.pt', data, args.output]
subprocess.run([sys.executable, *map(str, command)], check=True)
