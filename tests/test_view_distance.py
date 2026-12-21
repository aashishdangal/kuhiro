import torch

from src.features.view_distance import far_probability


def test_far_probability_sums_first_prompts():
    assert abs(far_probability(torch.tensor([0.0, 0.0, 0.0, 0.0]), 2) - 0.5) < 1e-6
    assert far_probability(torch.tensor([10.0, 10.0, -10.0, -10.0]), 2) > 0.99
    assert far_probability(torch.tensor([-10.0, -10.0, 10.0, 10.0]), 2) < 0.01
