import torch

def token_advantages(adv, entropy, method, alpha=None):
    alpha = (0.3 if method == 'aepo' else 0.5) if alpha is None else alpha
    h = entropy.detach()
    a = adv.detach().unsqueeze(-1)
    if method == 'aepo':
        z = (h - h.mean()) / (h.std() + 0.0001)
        shaped = a * (1 + alpha * z)
    elif method in ['gtpo', 'grpo_s']:
        if method == 'grpo_s':
            h = h.mean(-1, keepdim=True)
        positive = (a > 0).to(h.dtype)
        negative = (a <= 0).to(h.dtype)
        npositive = positive.sum(1, keepdim=True)
        nnegative = negative.sum(1, keepdim=True)
        positive_h_sum = (h * positive).sum(1, keepdim=True)
        inverse = h.clamp_min(1e-08).reciprocal()
        negative_inverse_sum = (inverse * negative).sum(1, keepdim=True)
        plus = (a + alpha * h / (positive_h_sum + 1e-08) * npositive) * positive
        minus = (-1.0 - alpha * inverse / (negative_inverse_sum + 1e-08) * nnegative) * negative
        shaped = plus + minus
    else:
        raise ValueError(method)
    informative = (adv.detach().abs().sum(1, keepdim=True) > 0).unsqueeze(-1)
    return (shaped * informative).detach()

def entropy_objective(lp, old, adv, entropy, method, alpha=None, clip=0.1):
    sequence_ratio = (lp - old).mean(-1).exp()
    shaped = token_advantages(adv, entropy, method, alpha)
    effective_ratio = sequence_ratio.detach().unsqueeze(-1) * (lp-lp.detach()).exp()
    return -torch.minimum(effective_ratio * shaped, effective_ratio.clamp(1-clip,1+clip) * shaped).mean()
