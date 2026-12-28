"""Small synthetic CPU checks. No downloads or optimisation."""
import unittest
import torch

from src.attacks import Attack, objective, perturb, scores
from src.detection import rates
from src.evaluation import minimum
from src.models import CNN, GBY, GBZ, ScaledGBZ
from src.variants import build_model


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.x = torch.rand(2, 1, 28, 28)
        self.y = torch.tensor([1, 9])

    def test_models(self):
        variants = [build_model(k, 1, 28, 10, sigma=.1) for k in ("cnn", "gbz", "dbx", "dfx")]
        for m in [CNN(), GBY(), GBZ(), *variants]:
            s = scores(m.eval(), self.x, 2)
            self.assertEqual(tuple(s.shape), (2, 10))
            self.assertTrue(torch.isfinite(s).all())
            if hasattr(m, "loss"):
                value = m.loss(self.x, self.y)
                if isinstance(value, dict):
                    value = value["loss"]
                self.assertTrue(torch.isfinite(value))

    def test_scale_identity(self):
        a, b = GBZ(), ScaledGBZ(obs_std=2**-.5)
        b.load_state_dict(a.state_dict())
        torch.manual_seed(17)
        left = scores(a, self.x, 2)
        torch.manual_seed(17)
        torch.testing.assert_close(left, scores(b, self.x, 2))

    def test_objective_and_bounds(self):
        logits = torch.tensor([[2., 1., 0.], [1., 3., 5.]])
        self.assertEqual(objective(logits, torch.tensor([0, 1]), "margin").item(), 1.)
        m = CNN()
        for spec in (Attack("FGSM"), Attack(steps=2), Attack(steps=2, eot=2, loss="margin")):
            xa = perturb(m, self.x, self.y, .1, spec)
            self.assertLessEqual((xa-self.x).abs().max().item(), .100001)
            self.assertTrue(((xa >= 0) & (xa <= 1)).all())
            self.assertTrue(torch.equal(self.x, perturb(m, self.x, self.y, 0, spec)))

    def test_kl_row_alignment(self):
        s = torch.tensor([[0., 0.], [10., -10.]])
        t = dict(reference=torch.full((2, 2), .5), kl=torch.ones(2))
        row, = rates(s, t, False, torch.tensor([False, True]))
        self.assertEqual(row["rate"], 100.)

    def test_first_success(self):
        y = torch.tensor([0, 0])
        clean = torch.eye(2)
        result = {.1: {"scores": torch.eye(2).flip(0)}, .5: {"scores": torch.ones(2, 2)}}
        all_rows, correct = minimum(result, y, clean)
        self.assertAlmostEqual(all_rows["mean"], .35)
        self.assertAlmostEqual(correct["mean"], .1)

    def test_eot_averages_before_sign(self):
        class Draws(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.slopes = iter([4., -1., -1.])

            def forward(self, x):
                score = x.flatten(1).sum(1) * next(self.slopes)
                return torch.stack((torch.zeros_like(score), score), dim=1)

        # The mean slope is positive, while a majority of individual signs is negative.
        x = torch.full((1, 1, 2, 2), .5)
        spec = Attack(steps=1, alpha=.1, random_start=False, loss="margin", eot=3)
        result = perturb(Draws(), x, torch.tensor([0]), .1, spec)
        torch.testing.assert_close(result, x + .1)
