import torch
from runtime import CONFIG
from entropy_objectives import entropy_objective

def objective(lp, old, adv, method, step, steps, entropy=None, coefficient=None):
    if coefficient is None:
        coefficient = CONFIG['selected_coefficients'].get(method)
    if method in ['gtpo', 'grpo_s', 'aepo']:
        return entropy_objective(lp, old, adv, entropy, method, coefficient)
    ratio = (lp - old).mean(-1).exp()
    if method == 'grpo':
        token_ratio = (lp - old).exp()
        token_adv = adv.unsqueeze(-1)
        return -torch.minimum(token_ratio * token_adv, token_ratio.clamp(0.9, 1.1) * token_adv).mean()
    if method == 'gspo':
        return -torch.minimum(ratio * adv, ratio.clamp(0.9, 1.1) * adv).mean()
    if method != 'sgpo':
        raise ValueError(method)
    u = lp.detach() - lp.detach().mean(-1, keepdim=True)
    c = 1 + (coefficient - 1) * max(0, 1 - step / steps)
    lam = adv.abs().unsqueeze(-1) * torch.sqrt((c - 1) / (u.square().mean(-1, keepdim=True) + 1e-08))
    at = adv.unsqueeze(-1) + adv.sign().unsqueeze(-1) * lam * u
    eff = ratio.detach().unsqueeze(-1) * (lp - lp.detach()).exp()
    return -torch.minimum(eff * at, eff.clamp(0.9, 1.1) * at).mean()
