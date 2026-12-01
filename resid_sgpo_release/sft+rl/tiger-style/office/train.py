import argparse, copy, hashlib, json, math
from pathlib import Path
import numpy as np
import torch
from runtime import ROOT, DATASET, METHODS, SEEDS, CONFIG, SID_ROOT, SPLIT_ROOT, BASE_CHECKPOINT, prepare_data
from resid_gr.model import GenerativeRecommender, ModelConfig
from resid_gr.data import load_data
from resid_gr.retrieval import SIDTrie
from resid_gr.evaluate import validation_loss
from resid_gr.metrics import report
from objectives import objective
from rollout import sample_paths

def main(args):
    threads = 4 if args.method in ['grpo', 'gspo', 'sgpo'] else 1
    torch.set_num_threads(threads)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    coefficient = CONFIG['selected_coefficients'].get(args.method) if args.coefficient is None else args.coefficient
    if args.method in ['grpo', 'gspo'] and args.coefficient is not None:
        raise ValueError('This method has no coefficient')
    if coefficient is not None and (not math.isfinite(coefficient) or coefficient < (1 if args.method == 'sgpo' else 0)):
        raise ValueError('Invalid method coefficient')
    checkpoint = BASE_CHECKPOINT
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    config = ModelConfig(**state['config'])
    (splits, sids, frequency, groups, audit) = load_data(SID_ROOT, DATASET, config.max_history, config.code_size, split_dir=SPLIT_ROOT)
    sids = prepare_data(splits, sids)
    torch.manual_seed(args.seed)
    model = GenerativeRecommender(config)
    model.load_state_dict(state['model'])
    model.eval()
    reference = copy.deepcopy(model).eval()
    trie = SIDTrie(sids, config.code_size)
    steps = 600
    batch = 32
    rollouts = 8
    settings = json.loads((ROOT / 'config.json').read_text())
    settings.update(coefficient=coefficient, evaluate_test=args.evaluate_test, method=args.method, seed=args.seed, threads=threads, checkpoint=str(BASE_CHECKPOINT.relative_to(RELEASE_ROOT)), checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(), audit=audit)
    (output / 'settings.json').write_text(json.dumps(settings, indent=2))
    order = torch.randperm(len(splits['train']), generator=torch.Generator().manual_seed(args.seed))
    torch.manual_seed(args.seed)
    model.load_state_dict(state['model'])
    model.eval()
    sampling_generator = torch.Generator().manual_seed(args.seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-05, weight_decay=0)
    records = []
    (output / 'valid-checkpoints.json').write_text(json.dumps(records, indent=2))
    with (output / f'{args.method}.jsonl').open('w', buffering=1) as log:
        for step in range(steps):
            warm = min(1.0, (step + 1) / 20)
            decay = 0.5 * (1 + math.cos(math.pi * max(0, step - 20) / max(1, steps - 20)))
            optimizer.param_groups[0]['lr'] = 1e-05 * warm * decay
            indices = order[step * batch:(step + 1) * batch]
            history = splits['train'].history[indices]
            target = splits['train'].targets[indices]
            with torch.no_grad():
                paths = sample_paths(model, history, rollouts, sampling_generator)
                hh = history.repeat_interleave(rollouts, 0)
                tokens = paths.flatten(0, 1)
                old_logits = model(hh, tokens)
                old = old_logits.log_softmax(-1).gather(-1, tokens.unsqueeze(-1)).squeeze(-1).reshape(batch, rollouts, -1)
                correct = paths == target[:, None]
                reward = (correct[:, :, :3].float().sum(-1) + correct.all(-1).float()) / 4.0
                advantage = (reward - reward.mean(1, keepdim=True)) / (reward.std(1, keepdim=True, unbiased=False) + 1e-06)
                reference_logp = reference(hh, tokens).log_softmax(-1)
            logits = model(hh, tokens)
            logp = logits.log_softmax(-1)
            lp = logp.gather(-1, tokens.unsqueeze(-1)).squeeze(-1).reshape(batch, rollouts, -1)
            entropy = -(logp.exp() * logp).sum(-1).reshape(batch, rollouts, -1) if args.method in ['gtpo', 'grpo_s', 'aepo'] else None
            policy_loss = objective(lp, old, advantage, args.method, step, steps, entropy, coefficient)
            kl = (logp.exp() * (logp - reference_logp)).sum(-1).mean()
            sft_logits = model(history, target)
            sft_loss = torch.nn.functional.cross_entropy(sft_logits.reshape(-1, config.code_size), target.reshape(-1))
            loss = sft_loss + 1.0 * policy_loss + 0.001 * kl
            assert torch.isfinite(loss)
            optimizer.zero_grad()
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()
            entry = dict(step=step + 1, sft_loss=sft_loss.item(), policy_loss=policy_loss.item(), rl_weight=1.0, loss=loss.item(), reward=reward.mean().item(), kl=kl.item(), grad_norm=float(grad_norm), nonconstant_groups=int((reward.std(1) > 0).sum()))
            if step + 1 == steps:
                metrics = report(model, splits['valid'], sids, trie, groups)
                nll = validation_loss(model, splits['valid'], 128, 'cpu')
                records.append(dict(step=step + 1, metrics=metrics, nll=nll))
                (output / 'valid-checkpoints.json').write_text(json.dumps(records, indent=2))
                entry['valid_nll'] = nll
                if args.seed == 42:
                    torch.save(dict(model=model.state_dict(), config=state['config'], step=step + 1), output / f'{args.method}-step{step + 1}.pt')
            log.write(json.dumps(entry) + '\n')
            if (step + 1) % 10 == 0:
                print(args.method, entry, flush=True)
    if args.evaluate_test:
        test_metrics = report(model, splits['test'], sids, trie, groups)
        (output / 'test-final600.json').write_text(json.dumps(test_metrics, indent=2))
    (output / 'DONE').write_text('completed\n')
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--method', choices=METHODS, required=True)
    parser.add_argument('--seed', type=int, choices=SEEDS, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--coefficient', type=float)
    parser.add_argument('--evaluate-test', action='store_true')
    main(parser.parse_args())
