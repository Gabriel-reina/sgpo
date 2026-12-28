import json
import sys
from pathlib import Path

import torch

from runtime import DATASET
from resid_gr.data import load_data
from resid_gr.metrics import report
from resid_gr.model import GenerativeRecommender, ModelConfig
from resid_gr.retrieval import SIDTrie

torch.set_num_threads(1)
checkpoint, data, output = map(Path, sys.argv[1:])
state = torch.load(checkpoint, map_location='cpu', weights_only=True)
config = ModelConfig(**state['config'])
model = GenerativeRecommender(config).eval()
model.load_state_dict(state['model'])
splits, sids, _, groups, _ = load_data(data, DATASET, config.max_history, config.code_size, split_dir=data)
with output.open('x') as f:
    json.dump(report(model, splits['test'], sids, SIDTrie(sids, config.code_size), groups), f, indent=2)
