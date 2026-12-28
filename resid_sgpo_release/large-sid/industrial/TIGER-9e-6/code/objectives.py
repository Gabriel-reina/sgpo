import torch
from runtime import CONFIG
from entropy_objectives import entropy_objective, token_advantages

def objective(lp, old, adv, method, step, steps, entropy=None, coefficient=None, clip=0.1, ablation=None):
    if coefficient is None:
        coefficient = CONFIG['selected_coefficients'].get(method)
    if method == 'sapo':
        token_ratio = (lp - old).exp()
        token_advantage = adv.unsqueeze(-1)
        tau = torch.where(token_advantage > 0, 1., coefficient)
        return -((4 / tau) * torch.sigmoid(tau * (token_ratio - 1)) * token_advantage).mean()
    if method in ['grpo_s', 'gtpo', 'aepo']:
        assert lp.shape[-1] == 4 and entropy.shape[-1] == 4
        semantic_adv = token_advantages(adv, entropy[..., :3], method, coefficient).expand_as(lp[..., :3])
        shaped = torch.cat([semantic_adv, adv.detach().unsqueeze(-1)], dim=-1)
        token_ratio = (lp - old).exp()
        return -torch.minimum(token_ratio * shaped, token_ratio.clamp(1 - clip, 1 + clip) * shaped).mean()
    ratio = (lp - old).mean(-1).exp()
    if method == 'grpo':
        token_ratio = (lp - old).exp()
        token_adv = adv.unsqueeze(-1)
        return -torch.minimum(token_ratio * token_adv, token_ratio.clamp(1 - clip, 1 + clip) * token_adv).mean()
    if method == 'gspo':
        return -torch.minimum(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv).mean()
    if method != 'sgpo':
        raise ValueError(method)
    assert lp.shape[-1] == 4
    semantic_lp = lp[..., :3].detach()
    if ablation == "with_entropy":
        semantic_lp = entropy[..., :3].detach()
    u = semantic_lp - semantic_lp.mean(-1, keepdim=True)
    c = 1 + (coefficient - 1) * max(0, 1 - step / steps)
    if ablation == "without_annealing":
        c = coefficient
    lam = adv.abs().unsqueeze(-1) * torch.sqrt((c - 1) / (u.square().mean(-1, keepdim=True) + 1e-08))
    if ablation == "without_stability":
        lam = torch.ones_like(lam)
    semantic_adv = adv.unsqueeze(-1) + adv.sign().unsqueeze(-1) * lam * u
    if ablation == "without_exploitation":
        semantic_adv = torch.where(adv.unsqueeze(-1) > 0, adv.unsqueeze(-1), semantic_adv)
    if ablation == "without_exploration":
        semantic_adv = torch.where(adv.unsqueeze(-1) < 0, adv.unsqueeze(-1), semantic_adv)
    at = torch.cat([semantic_adv, adv.unsqueeze(-1)], dim=-1)
    eff = ratio.detach().unsqueeze(-1) * (lp - lp.detach()).exp()
    if ablation == "without_sequence_ratio":
        eff = (lp - old).exp()
    return -torch.minimum(eff * at, eff.clamp(1 - clip, 1 + clip) * at).mean()
