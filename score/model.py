"""The assembled SCoRe model.

One class covers every configuration compared in the paper:

* ``multimodal`` -- one encoder per modality, per-modality predictive heads and
  the contribution gate (SCoRe);
* ``early``      -- features concatenated per time step, one shared encoder;
* ``unimodal``   -- one encoder and one head (text-only, audio-only, ...).

Sharing one class keeps the comparison honest: capacity, optimiser, schedule
and augmentation are identical, and only the fusion block changes.
"""
from __future__ import annotations

from typing import Dict, Mapping, NamedTuple, Optional, Sequence

import torch
import torch.nn as nn

from .encoders import ModalityEncoder
from .gate import ContributionGate, FusionContext
from .heads import PredictiveHead, uncertainty_features
from .layers import sequence_quality

#: Default tri-modal stream set.
MODALITIES = ("text", "audio", "visual")


class ModelOutput(NamedTuple):
    mu: torch.Tensor
    logvar: torch.Tensor
    logits: torch.Tensor
    mod_mu: Optional[torch.Tensor]
    mod_logvar: Optional[torch.Tensor]
    mod_logits: Optional[torch.Tensor]
    weights: Optional[torch.Tensor]
    aux: Dict[str, torch.Tensor]


class SCoReModel(nn.Module):
    def __init__(
        self,
        dims: Mapping[str, int],
        mode: str = "multimodal",
        modality: str = "text",
        d_model: int = 128,
        n_layers: int = 2,
        n_heads: int = 4,
        dropout: float = 0.1,
        n_classes: int = 7,
        encoder_kind: str = "transformer",
        max_len: int = 128,
        gate_kwargs: Optional[Mapping[str, object]] = None,
        modalities: Sequence[str] = MODALITIES,
        task: str = "regression",
    ) -> None:
        super().__init__()
        self.mode = mode
        self.modality = modality
        self.n_classes = n_classes
        self.modalities = tuple(modalities)
        self.task = task
        n_mod = len(self.modalities)
        gate_kwargs = dict(gate_kwargs or {})
        gate_kwargs.setdefault("dropout", dropout)

        enc_kw = dict(d_model=d_model, n_layers=n_layers, n_heads=n_heads,
                      dropout=dropout, kind=encoder_kind, max_len=max_len)
        if mode == "unimodal":
            self.encoders = nn.ModuleDict(
                {modality: ModalityEncoder(dims[modality], **enc_kw)})
            self.fusion = None
        elif mode == "early":
            total = sum(dims[m] for m in self.modalities)
            self.encoders = nn.ModuleDict({"joint": ModalityEncoder(total, **enc_kw)})
            self.fusion = None
        elif mode == "multimodal":
            self.encoders = nn.ModuleDict(
                {m: ModalityEncoder(dims[m], **enc_kw) for m in self.modalities})
            self.mod_heads = nn.ModuleDict(
                {m: PredictiveHead(d_model, d_model, n_classes, dropout)
                 for m in self.modalities})
            self.fusion = ContributionGate(d_model, n_mod, **gate_kwargs)
        else:
            raise ValueError(f"unknown mode: {mode}")
        self.head = PredictiveHead(d_model, d_model, n_classes, dropout)

    @property
    def produces_modality_predictions(self) -> bool:
        return self.mode == "multimodal"

    def frame_mask(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """Guard against zero-length samples by keeping the last step valid, so
        attention never sees a fully masked sequence."""
        mask = batch["frame_mask"]
        empty = mask.sum(dim=1) < 0.5
        if empty.any():
            mask = mask.clone()
            mask[empty, -1] = 1.0
        return mask

    def forward(
        self,
        batch: Mapping[str, torch.Tensor],
        avail_override: Optional[torch.Tensor] = None,
    ) -> ModelOutput:
        mask = self.frame_mask(batch)
        avail = batch["avail"] if avail_override is None else avail_override

        if self.mode == "unimodal":
            j = self.modalities.index(self.modality)
            x = batch[self.modality] * avail[:, j : j + 1, None]
            _, z = self.encoders[self.modality](x, mask)
            o = self.head(z)
            return ModelOutput(o.mu, o.logvar, o.logits, None, None, None, None,
                               {"z": z})

        if self.mode == "early":
            x = torch.cat([batch[m] * avail[:, i : i + 1, None]
                           for i, m in enumerate(self.modalities)], dim=-1)
            _, z = self.encoders["joint"](x, mask)
            o = self.head(z)
            return ModelOutput(o.mu, o.logvar, o.logits, None, None, None, None,
                               {"z": z})

        hs, zs, mus, lvs, lgs, uncs, quals = [], [], [], [], [], [], []
        for i, m in enumerate(self.modalities):
            a = avail[:, i : i + 1]
            x = batch[m] * a.unsqueeze(-1)
            h, z = self.encoders[m](x, mask)
            # Masking after encoding makes an unavailable stream contribute
            # exactly zero, which is what lets the coalition evaluator re-use a
            # single encoder pass across coalitions.
            z = z * a
            h = h * a.unsqueeze(-1)
            o = self.mod_heads[m](z)
            hs.append(h)
            zs.append(z)
            mus.append(o.mu)
            lvs.append(o.logvar)
            lgs.append(o.logits)
            uncs.append(uncertainty_features(o, self.task))
            quals.append(sequence_quality(x, mask))

        ctx = FusionContext(
            z=torch.stack(zs, dim=1), h=torch.stack(hs, dim=1), frame_mask=mask,
            avail=avail, unc=torch.stack(uncs, dim=1),
            qual=torch.stack(quals, dim=1), mod_mu=torch.stack(mus, dim=1),
            mod_logvar=torch.stack(lvs, dim=1), mod_logits=torch.stack(lgs, dim=1),
        )
        fout = self.fusion(ctx)
        aux = dict(fout.aux)
        aux["z_mod"] = ctx.z
        aux["z"] = fout.z
        out = self.head(fout.z)
        return ModelOutput(out.mu, out.logvar, out.logits, ctx.mod_mu,
                           ctx.mod_logvar, ctx.mod_logits, fout.weights, aux)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def enable_mc_dropout(model: nn.Module) -> None:
    """Put only the dropout layers back into train mode (MC-dropout inference)."""
    model.eval()
    for m in model.modules():
        if isinstance(m, (nn.Dropout, nn.Dropout1d, nn.Dropout2d)):
            m.train()
