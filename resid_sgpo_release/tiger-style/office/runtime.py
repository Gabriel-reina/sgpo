from pathlib import Path
import json
import torch
from resid_gr.model import GenerativeRecommender, ModelConfig
from resid_gr.data import load_data
from resid_gr.retrieval import SIDTrie
ROOT = Path(__file__).resolve().parent
CONFIG = json.loads((ROOT / 'config.json').read_text())
DATASET = CONFIG['dataset']
METHODS = CONFIG['methods']
SEEDS = CONFIG['seeds']

def load_checkpoint(checkpoint):
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    config = ModelConfig(**state['config'])
    (splits, sids, frequency, groups, audit) = load_data(ROOT / 'data', DATASET, config.max_history, config.code_size, split_dir=ROOT.parents[1] / 'data' / ROOT.name)
    model = GenerativeRecommender(config).eval()
    model.load_state_dict(state['model'])
    sids = prepare_data(splits, sids)
    return (model, splits, sids, frequency, groups, SIDTrie(sids, config.code_size), audit)

def prepare_data(splits, sids):
    assert all((len(code) == 5 and code[-1] == 256 for code in sids.values()))
    for data in splits.values():
        data.targets = data.targets[:, :4].contiguous()
    return {item: code[:4] for (item, code) in sids.items()}
