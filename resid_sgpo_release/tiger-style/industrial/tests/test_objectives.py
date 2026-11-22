import sys, unittest
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from objectives import objective
from runtime import CONFIG

class Objectives(unittest.TestCase):

    def test_all_objectives_zero_information(self):
        for m in CONFIG['methods']:
            x = torch.randn(2, 8, 4, requires_grad=True)
            e = torch.rand_like(x)
            objective(x, x.detach(), torch.zeros(2, 8), m, 0, 600, e).backward()
            self.assertEqual(float(x.grad.abs().sum()), 0.0)

    def test_suffix_raw_advantage_all_search_settings(self):
        adv = torch.tensor([[1.0, -0.4, 0.4, -1.0]])
        for (method, grid) in CONFIG['search_grids'].items():
            for coef in grid:
                x = torch.randn(1, 4, 4, requires_grad=True)
                e = torch.rand_like(x) + 0.1
                objective(x, x.detach(), adv, method, 0, 600, e, coef).backward()
                torch.testing.assert_close(x.grad[..., 3], -adv / x.numel())

    def test_entropy_suffix_does_not_affect_semantic_shaping(self):
        adv = torch.tensor([[1.0, -0.4, 0.4, -1.0]])
        for m in ['grpo_s', 'gtpo', 'aepo']:
            x = torch.randn(1, 4, 4, requires_grad=True)
            h = torch.rand_like(x) + 0.1
            a = objective(x, x.detach(), adv, m, 0, 600, h, coefficient=0.5)
            g = torch.autograd.grad(a, x)[0]
            h2 = h.clone()
            h2[..., 3] += 50
            b = objective(x, x.detach(), adv, m, 0, 600, h2, coefficient=0.5)
            torch.testing.assert_close(g, torch.autograd.grad(b, x)[0])

    def test_sgpo_suffix_confidence_excluded(self):
        adv = torch.tensor([[1.0, -0.4, 0.4, -1.0]])
        x = torch.randn(1, 4, 4, requires_grad=True)
        objective(x, x.detach(), adv, 'sgpo', 0, 600, coefficient=3).backward()
        g = x.grad.clone()
        y = x.detach().clone()
        y[..., 3] += 30
        y.requires_grad_()
        objective(y, y.detach(), adv, 'sgpo', 0, 600, coefficient=3).backward()
        torch.testing.assert_close(g, y.grad)

    def test_sgpo_c1_has_unmodified_advantage(self):
        adv = torch.randn(2, 8)
        x = torch.randn(2, 8, 4, requires_grad=True)
        objective(x, x.detach(), adv, 'sgpo', 0, 600, coefficient=1).backward()
        torch.testing.assert_close(x.grad, -adv.unsqueeze(-1).expand_as(x) / x.numel())

    def test_gated_reward_cases(self):
        c = torch.tensor([[0, 0, 0, 1], [1, 0, 0, 1], [1, 1, 0, 1], [1, 1, 1, 0], [1, 1, 1, 1]], dtype=torch.bool)
        r = (c[:, :3].float().sum(-1) + c.all(-1).float()) / 4
        self.assertEqual(r.tolist(), [0.0, 0.25, 0.5, 0.75, 1.0])
if __name__ == '__main__':
    unittest.main()
