from pathlib import Path
import json
import torch
from resid_gr.model import GenerativeRecommender, ModelConfig
from resid_gr.data import load_data
from resid_gr.retrieval import SIDTrie
ROOT = Path(__file__).resolve().parent
RELEASE_ROOT = ROOT.parents[2]
SID_ROOT = RELEASE_ROOT / ROOT.parent.name / ROOT.name / 'data'
SPLIT_ROOT = RELEASE_ROOT / 'data' / ROOT.name
BASE_CHECKPOINT = RELEASE_ROOT / ROOT.parent.name / ROOT.name / 'checkpoints/base/gr.pt'
CONFIG = json.loads((ROOT / 'config.json').read_text())
DATASET = CONFIG['dataset']
METHODS = CONFIG['methods']
SEEDS = CONFIG['seeds']

def load_checkpoint(checkpoint):
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    config = ModelConfig(**state['config'])
    (splits, sids, frequency, groups, audit) = load_data(SID_ROOT, DATASET, config.max_history, config.code_size, split_dir=SPLIT_ROOT)
    model = GenerativeRecommender(config).eval()
    model.load_state_dict(state['model'])
    return (model, splits, sids, frequency, groups, SIDTrie(sids, config.code_size), audit)
