import torch

@torch.no_grad()
def sample_paths(model, h, rollouts, generator):
    hh = h.repeat_interleave(rollouts, 0)
    (memory, padding) = model.encode(hh)
    prefix = torch.empty((len(hh), 0), dtype=torch.long, device=h.device)
    for position in range(model.config.levels):
        probabilities = model.decode(memory, padding, prefix)[:, -1].softmax(-1)
        token = torch.multinomial(probabilities, 1, generator=generator)
        prefix = torch.cat([prefix, token], dim=1)
    return prefix.reshape(len(h), rollouts, -1)
