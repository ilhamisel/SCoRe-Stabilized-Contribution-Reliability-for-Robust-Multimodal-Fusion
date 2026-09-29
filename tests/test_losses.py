"""Properties the contribution objectives are supposed to have."""
from __future__ import annotations

import torch

from score import (EMATeacher, contribution_targets, kl_matching_loss,
                   mse_matching_loss, pairwise_ranking_loss)
from score.contribution import normalised_targets
from score.model import SCoReModel


def test_kl_is_zero_at_a_perfect_match():
    avail = torch.ones(4, 3)
    t = torch.softmax(torch.randn(4, 3), dim=-1)
    assert float(kl_matching_loss(t, t, avail)) < 1e-6


def test_matching_losses_ignore_absent_modalities():
    avail = torch.tensor([[1.0, 1.0, 0.0]])
    w = torch.tensor([[0.5, 0.5, 0.0]])
    t = torch.tensor([[0.5, 0.5, 0.0]])
    bad = torch.tensor([[0.5, 0.5, 9.0]])
    assert torch.allclose(kl_matching_loss(w, t, avail),
                          kl_matching_loss(w, bad, avail))
    assert torch.allclose(mse_matching_loss(w, t, avail),
                          mse_matching_loss(w, bad, avail))


def test_targets_are_distributions_over_available_modalities():
    phi = torch.randn(5, 3)
    avail = torch.tensor([[1.0, 1.0, 0.0]]).repeat(5, 1)
    t = contribution_targets(phi, avail, 0.5)
    assert torch.allclose(t.sum(-1), torch.ones(5), atol=1e-6)
    assert float(t[:, 2].abs().max()) < 1e-6
    n = normalised_targets(phi.clamp_min(0.0), avail)
    assert torch.allclose(n.sum(-1), torch.ones(5), atol=1e-5)


def test_ranking_drops_ties_and_rewards_the_right_order():
    avail = torch.ones(1, 3)
    phi = torch.tensor([[1.0, 0.5, 0.0]])
    right = torch.tensor([[3.0, 1.0, -2.0]])
    wrong = torch.tensor([[-2.0, 1.0, 3.0]])
    assert float(pairwise_ranking_loss(right, phi, avail)) < \
           float(pairwise_ranking_loss(wrong, phi, avail))

    tied = torch.tensor([[1.0, 1.0, 1.0]])
    assert float(pairwise_ranking_loss(wrong, tied, avail, epsilon=1e-3)) == 0.0


def test_ema_teacher_tracks_without_gradient():
    dims = {"text": 6, "audio": 5, "visual": 4}
    torch.manual_seed(0)
    student = SCoReModel(dims, d_model=8, n_layers=1, n_heads=2, dropout=0.0,
                         max_len=8, gate_kwargs={"hidden": 4})
    teacher = EMATeacher(student, beta=0.5)
    assert all(not p.requires_grad for p in teacher.model.parameters())

    with torch.no_grad():
        for p in student.parameters():
            p.add_(1.0)
    before = [p.clone() for p in teacher.model.parameters()]
    teacher.update(student)
    moved = [float((a - b).abs().max())
             for a, b in zip(teacher.model.parameters(), before)]
    assert max(moved) > 0.0

    teacher.reset_to(student)
    for tp, sp in zip(teacher.model.parameters(), student.parameters()):
        assert torch.allclose(tp, sp)
