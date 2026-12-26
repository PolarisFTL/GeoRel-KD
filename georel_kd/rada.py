"""Retrieval-Anchored Distributional Alignment (GeoRel-KD, Eqs. 6–9)."""

import torch
from torch import distributed as dist
from torch import nn
from torch.nn import functional as F
from torchvision.ops import box_convert, roi_align


def masked_kl(projected, references, valid, tau=0.07):
    """Average over valid GT instances globally, including ranks with none."""
    references = F.normalize(references.detach().float(), dim=-1)
    student = F.normalize(projected.float(), dim=-1)
    teacher = references[:, 0]
    qt = F.softmax(torch.einsum("nd,nkd->nk", teacher, references) / tau, dim=1)
    log_qs = F.log_softmax(torch.einsum("nd,nkd->nk", student, references) / tau, dim=1)
    kl = F.kl_div(log_qs, qt, reduction="none").sum(dim=1)
    denominator = valid.sum().detach().float()
    world = 1
    if dist.is_available() and dist.is_initialized():
        world = dist.get_world_size()
        dist.all_reduce(denominator)
    # DDP averages gradients. Each rank contributes its share of the global sum.
    return (kl * valid.float()).sum() * (world / denominator.clamp_min(1))


class RADA(nn.Module):
    """Training-only projection from stride-16 P4 to the teacher sphere."""

    def __init__(self, tau=0.07):
        super().__init__()
        if tau <= 0:
            raise ValueError("The relation temperature must be positive.")
        self.tau = tau
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(20261024)
            self.projector = nn.Sequential(
                nn.Linear(256, 384), nn.GELU(), nn.Linear(384, 384)
            )

    def forward(self, p4, targets):
        with torch.autocast(p4.device.type, enabled=False):
            height, width = p4.shape[-2:]
            scale = p4.new_tensor([width, height, width, height], dtype=torch.float32)
            boxes = [
                box_convert(t["boxes"].float(), "cxcywh", "xyxy") * scale
                for t in targets
            ]
            features = roi_align(
                p4.float(), boxes, output_size=(3, 3), spatial_scale=1.0,
                sampling_ratio=-1, aligned=True
            ).mean((-2, -1))
            projected = self.projector(features)
            refs = torch.cat([t["references"] for t in targets])
            valid = torch.cat([t["valid"] for t in targets])
            return masked_kl(projected, refs, valid, self.tau)


class TrainingStudent(nn.Module):
    """Keep the detector's original forward and parameter keys intact."""

    def __init__(self, detector, tau=0.07):
        super().__init__()
        self.detector = detector
        self.rada = RADA(tau)

    def forward(self, images, targets):
        maps = []
        hook = self.detector.encoder.register_forward_hook(
            lambda module, inputs, outputs: maps.append(outputs[1])
        )
        try:
            outputs = self.detector(images, targets)
        finally:
            hook.remove()
        p4, = maps
        if p4.shape[1:] != (256, images.size(-2) // 16, images.size(-1) // 16):
            raise ValueError(f"Unexpected P4 shape {tuple(p4.shape)}.")
        return outputs, self.rada(p4, targets)
