import torch
from runtime import CONFIG
from entropy_objectives import entropy_objective, token_advantages

def objective(lp, old, adv, method, step, steps, entropy=None, coefficient=None):
    if coefficient is None:
        coefficient = CONFIG['selected_coefficients'].get(method)
    if method in ['grpo_s', 'gtpo', 'aepo']:
        assert lp.shape[-1] == 4 and entropy.shape[-1] == 4
        semantic_adv = token_advantages(adv, entropy[..., :3], method, coefficient).expand_as(lp[..., :3])
        shaped = torch.cat([semantic_adv, adv.detach().unsqueeze(-1)], dim=-1)
        token_ratio = (lp - old).exp()
        return -torch.minimum(token_ratio * shaped, token_ratio.clamp(0.9, 1.1) * shaped).mean()
    ratio = (lp - old).mean(-1).exp()
    if method == 'grpo':
        token_ratio = (lp - old).exp()
        token_adv = adv.unsqueeze(-1)
        return -torch.minimum(token_ratio * token_adv, token_ratio.clamp(0.9, 1.1) * token_adv).mean()
    if method == 'gspo':
        return -torch.minimum(ratio * adv, ratio.clamp(0.9, 1.1) * adv).mean()
    if method != 'sgpo':
        raise ValueError(method)
    assert lp.shape[-1] == 4
    semantic_lp = lp[..., :3].detach()
    u = semantic_lp - semantic_lp.mean(-1, keepdim=True)
    c = 1 + (coefficient - 1) * max(0, 1 - step / steps)
    lam = adv.abs().unsqueeze(-1) * torch.sqrt((c - 1) / (u.square().mean(-1, keepdim=True) + 1e-08))
    semantic_adv = adv.unsqueeze(-1) + adv.sign().unsqueeze(-1) * lam * u
    at = torch.cat([semantic_adv, adv.unsqueeze(-1)], dim=-1)
    eff = ratio.detach().unsqueeze(-1) * (lp - lp.detach()).exp()
    return -torch.minimum(eff * at, eff.clamp(0.9, 1.1) * at).mean()
