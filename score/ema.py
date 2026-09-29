"""Exponential moving average teacher.

The target a self-supervised gate is trained towards is produced by the very
network being trained, which can chase its own tail: the contribution estimate
moves because the student moved, the gate follows it, and the estimate moves
again.  Averaging the weights gives a slower-moving reference to measure
contributions with.

The teacher is never optimised and never receives gradient.  Its parameters are
a running average of the student's and its outputs are computed under
``no_grad``.
"""
from __future__ import annotations

import copy

import torch


class EMATeacher:
    """A weight-space moving average of the student network."""

    def __init__(self, model: torch.nn.Module, beta: float = 0.999) -> None:
        self.beta = float(beta)
        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, student: torch.nn.Module) -> None:
        for tp, sp in zip(self.model.parameters(), student.parameters()):
            tp.mul_(self.beta).add_(sp.detach(), alpha=1.0 - self.beta)

    @torch.no_grad()
    def reset_to(self, student: torch.nn.Module) -> None:
        """Re-seed the average from the student's current weights.

        Needed when the teacher is activated part-way through training: an
        average that was never updated still holds the random initialisation,
        and coalition predictions from an untrained network are worse than no
        teacher at all.
        """
        for tp, sp in zip(self.model.parameters(), student.parameters()):
            tp.copy_(sp.detach())
        for tb, sb in zip(self.model.buffers(), student.buffers()):
            tb.copy_(sb.detach())

    def to(self, device) -> "EMATeacher":
        self.model.to(device)
        return self

    def state_dict(self):
        return self.model.state_dict()

    def load_state_dict(self, state) -> None:
        self.model.load_state_dict(state)
