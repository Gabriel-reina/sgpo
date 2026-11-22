import sys, unittest
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from objectives import objective
from entropy_objectives import token_advantages
from rollout import sample_paths

class Objectives(unittest.TestCase):

    def test_zero_information_group(self):
        for method in ['grpo', 'gspo', 'sgpo', 'gtpo', 'grpo_s', 'aepo']:
            lp = torch.zeros(2, 8, 6, requires_grad=True)
            entropy = torch.ones_like(lp)
            loss = objective(lp, lp.detach(), torch.zeros(2, 8), method, 0, 600, entropy)
            loss.backward()
            self.assertEqual(float(lp.grad.abs().sum()), 0.0)

    def test_gspo_sequence_ratio(self):
        lp = torch.tensor([[[-0.3, -1.8], [-1.0, -0.2]]], requires_grad=True)
        old = lp.detach() - 0.02
        adv = torch.tensor([[1.0, -1.0]])
        ratio = (lp - old).mean(-1).exp()
        expected = -torch.minimum(ratio * adv, ratio.clamp(0.9, 1.1) * adv).mean()
        torch.testing.assert_close(objective(lp, old, adv, 'gspo', 0, 600), expected)

    def test_sgpo_token_gradient(self):
        lp = torch.tensor([[[-0.3, -1.8], [-1.0, -0.2]]], requires_grad=True)
        objective(lp, lp.detach(), torch.tensor([[1.0, -1.0]]), 'sgpo', 0, 600).backward()
        self.assertTrue(torch.isfinite(lp.grad).all())
        self.assertFalse(torch.equal(lp.grad[:, :, 0], lp.grad[:, :, 1]))

    def test_detached_entropy(self):
        entropy = torch.rand(2, 8, 6, requires_grad=True)
        for method in ['gtpo', 'grpo_s', 'aepo']:
            shaped = token_advantages(torch.randn(2, 8), entropy, method)
            self.assertFalse(shaped.requires_grad)

    def test_sampling_uses_model_probabilities(self):

        class Config:
            levels = 6

        class Model:
            config = Config()

            def encode(self, h):
                return (h, None)

            def decode(self, memory, padding, prefix):
                logits = torch.full((len(prefix), len(prefix[0]) + 1, 16), -torch.inf)
                logits[:, :, 9] = 0
                return logits
        history = torch.zeros((2, 10, 6), dtype=torch.long)
        paths = sample_paths(Model(), history, 8, torch.Generator().manual_seed(42))
        self.assertEqual(tuple(paths.shape), (2, 8, 6))
        self.assertTrue((paths == 9).all())

    def test_sgpo_horizon_tracks_total_steps(self):
        lp = torch.tensor([[[-0.3, -1.8], [-1.0, -0.2]]], requires_grad=True)
        old = lp.detach()
        adv = torch.tensor([[1.0, -1.0]])
        objective(lp, old, adv, 'sgpo', 300, 600, coefficient=4.0).backward()
        midway = lp.grad.clone()
        lp.grad = None
        objective(lp, old, adv, 'sgpo', 600, 600, coefficient=4.0).backward()
        self.assertFalse(torch.equal(midway, lp.grad))

    def test_entropy_coefficients_are_applied(self):
        lp = torch.tensor([[[-0.3, -1.8], [-1.0, -0.2]]], requires_grad=True)
        adv = torch.tensor([[1.0, -1.0]])
        entropy = torch.tensor([[[0.2, 1.5], [1.2, 0.3]]])
        a = objective(lp, lp.detach(), adv, 'aepo', 0, 600, entropy, coefficient=0.0)
        b = objective(lp, lp.detach(), adv, 'grpo', 0, 600)
        torch.testing.assert_close(torch.autograd.grad(a, lp, retain_graph=True)[0], torch.autograd.grad(b, lp)[0])
if __name__ == '__main__':
    unittest.main()
