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
    return (model, splits, sids, frequency, groups, SIDTrie(sids, config.code_size), audit)
