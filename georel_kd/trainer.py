"""Single-device and torchrun training for GeoRel-KD."""

import argparse
import copy
import hashlib
import math
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import yaml
from torch import nn
from torch.utils.data import DataLoader, DistributedSampler

from .awdd import TrainingScenes
from .detector import build_detector, load_weights
from .rada import TrainingStudent


from .protocols import BANDS, CONFIGS


class FeatureBank:
    """Keep the bank in the main process, outside DataLoader workers."""

    def __init__(self, path, dataset, band, root):
        with np.load(path, allow_pickle=False) as data:
            digest = hashlib.sha256((root / "annotations/train.json").read_bytes()).hexdigest()
            if (str(data["dataset"]) != dataset or str(data["band"]) != (band or "")
                    or str(data["annotations_sha256"]) != digest):
                raise ValueError("The bank does not match this dataset, band or train.json.")
            ids = data["ann_ids"].tolist()
            self.row = {int(ann_id): i for i, ann_id in enumerate(ids)}
            self.valid = torch.from_numpy(data["valid"]).bool()
            self.refs = torch.from_numpy(data["references"]).float()
        n = len(ids)
        if len(self.row) != n or self.valid.shape != (n,) or self.refs.shape != (n, 5, 384):
            raise ValueError("Expected unique annotation IDs and five 384-D anchors per row.")
        if not self.valid.any():
            raise ValueError("No instances meet the retrieval quotas in this bank.")

    def attach(self, target):
        rows = torch.tensor([self.row[k] for k in target.pop("ann_ids")], dtype=torch.long)
        target["valid"] = self.valid[rows]
        target["references"] = self.refs[rows]


def collate(batch):
    images, targets = zip(*batch)
    return torch.stack(images), list(targets)


def adamw(model, cfg):
    groups = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        lr = cfg["backbone_lr"] if "backbone." in name else cfg["lr"]
        if "rada.projector." in name:
            lr = cfg.get("projector_lr", 0.0002)
        # Bias tensors and normalization layers use zero weight decay.
        decay = 0.0 if name.endswith(".bias") or param.ndim == 1 else cfg["weight_decay"]
        groups.setdefault((float(lr), float(decay)), []).append(param)
    return torch.optim.AdamW(
        [{"params": params, "lr": lr, "weight_decay": decay}
         for (lr, decay), params in groups.items()], betas=(0.9, 0.999)
    )


def update_ema(ema, detector, decay):
    with torch.no_grad():
        current = detector.state_dict()
        for name, value in ema.state_dict().items():
            if value.is_floating_point():
                value.mul_(decay).add_(current[name], alpha=1 - decay)


def save_ema(path, ema, epoch):
    temp = path.with_suffix(".tmp")
    torch.save({"model": ema.state_dict(), "epoch": epoch}, temp)
    temp.replace(path)



def transfer_coco(model, path):
    """Allow only class-specific heads and fixed-size evaluation grids to reset."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    if "ema" in state:
        state = state["ema"]["module"]
    else:
        state = state.get("model", state)
    if not any("score_head" in k and k.endswith("weight") and v.shape[0] == 80
               for k, v in state.items()):
        raise ValueError("--pretrained expects an 80-class D-FINE-S state.")
    heads = ("decoder.enc_score_head.", "decoder.dec_score_head.",
             "decoder.pre_score_head.", "decoder.denoising_class_embed.")
    current = model.state_dict()
    unexpected = set(state) - set(current)
    if unexpected:
        raise ValueError(f"Unexpected COCO keys: {sorted(unexpected)}")
    reset = []
    for key, value in current.items():
        if key in state and state[key].shape == value.shape:
            current[key] = state[key]
        elif key.startswith(heads) or key in ("decoder.anchors", "decoder.valid_mask"):
            reset.append(key)
        else:
            raise ValueError(f"Missing or incompatible shared COCO tensor: {key}")
    model.load_state_dict(current, strict=True)
    print("COCO transfer reset", reset, flush=True)


def train_stage(dataset, args, cfg, device, world, bank, finetune=False):
    rank = dist.get_rank() if world > 1 else 0
    cuda = device.type == "cuda"
    epochs = cfg["distill_epochs"] if finetune else cfg["epochs"]
    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    scenes = TrainingScenes(args.data_root, dataset, cfg)
    sampler = DistributedSampler(scenes, world, rank, shuffle=True, seed=seed)
    loader = DataLoader(scenes, batch_size=cfg["batch_size"] // world,
                        sampler=sampler, num_workers=args.workers, pin_memory=cuda,
                        collate_fn=collate, generator=torch.Generator().manual_seed(4200 + seed))
    if not len(loader):
        raise ValueError("Empty training data.")
    detector, criterion, _ = build_detector(cfg)
    if args.pretrained:
        transfer_coco(detector, args.pretrained)
    elif args.weights:
        load_weights(detector, args.weights)
    if world > 1 and cuda:
        detector = nn.SyncBatchNorm.convert_sync_batchnorm(detector)
    detector.to(device)
    criterion.to(device).train()
    student = detector if bank is None else TrainingStudent(detector, cfg["tau"]).to(device)
    if finetune:
        cfg = {**cfg, **cfg["distillation_optimizer"]}
    optimizer = adamw(student, cfg)
    base_lrs = [group["lr"] for group in optimizer.param_groups]
    warmup = cfg.get("warmup_steps", 200 if dataset == "cad_add" else 500)
    milestones = cfg.get("milestones", [12] if dataset == "cad_add" else [35, 45])
    if finetune:
        milestones = cfg.get("distill_milestones", [7, 9])
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=milestones, gamma=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=cuda, init_scale=1024.0)
    if world > 1:
        student = nn.parallel.DistributedDataParallel(
            student, device_ids=[device.index] if cuda else None, find_unused_parameters=True
        )
    ema = copy.deepcopy(detector).eval().requires_grad_(False) if rank == 0 else None
    name = "last" if bank is not None else "detector"
    updates = skipped = 0
    for epoch in range(epochs):
        scenes.epoch = epoch
        sampler.set_epoch(epoch)
        student.train()
        ramp = min(1.0, (epoch + 1) / cfg["relation_warmup_epochs"])
        for step, (images, targets) in enumerate(loader):
            if updates < warmup:
                for base, group in zip(base_lrs, optimizer.param_groups):
                    group["lr"] = base * (updates + 1) / warmup
            images = images.to(device, non_blocking=cuda)
            for target in targets:
                if bank is None:
                    target.pop("ann_ids")
                else:
                    bank.attach(target)
                for key, value in target.items():
                    target[key] = value.to(device, non_blocking=cuda)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=cuda):
                if bank is None:
                    outputs = student(images, targets)
                    relation = images.new_zeros(())
                else:
                    outputs, relation = student(images, targets)
            native = criterion(outputs, targets, epoch=epoch, step=step,
                               global_step=updates, epoch_step=len(loader))
            loss = sum(native.values()) + cfg["relation_weight"] * ramp * relation
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite training loss at epoch {epoch + 1}, step {step}")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(student.parameters(), cfg["clip_max_norm"],
                                     error_if_nonfinite=not cuda)
            before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            skipped += int(scaler.get_scale() < before)
            updates += 1
            if rank == 0:
                update_ema(ema, detector, 0.9999 * (1 - math.exp(-updates / 1000)))
                if step % 50 == 0 or step + 1 == len(loader):
                    print(f"Epoch {epoch + 1}/{epochs} step {step + 1}/{len(loader)} "
                          f"loss={loss.item():.5f} relation={relation.item():.5f} "
                          f"AMP skips={skipped}", flush=True)
        if updates >= warmup:
            scheduler.step()
        if rank == 0:
            save_ema(args.output_dir / f"{name}_ema.pth", ema, epoch + 1)
            if args.save_every > 0 and (epoch + 1) % args.save_every == 0:
                save_ema(args.output_dir / f"{name}_ema_{epoch + 1:03}.pth", ema, epoch + 1)
    if world > 1:
        dist.barrier()


def main(dataset):
    parser = argparse.ArgumentParser(description=f"Train GeoRel-KD on {dataset}.")
    parser.add_argument("--config", type=Path,
                        default=Path(__file__).resolve().parents[1] / "configs" / CONFIGS[dataset])
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--bank", type=Path, help="Feature bank for this dataset and band (.npz)")
    init = parser.add_mutually_exclusive_group()
    init.add_argument("--pretrained", type=Path, help="Transfer an 80-class D-FINE-S COCO model")
    init.add_argument("--weights", type=Path, help="Strictly matched initial detector checkpoint")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, help="Override detector training duration")
    parser.add_argument("--batch-size", type=int, help="Global batch size across ranks")
    parser.add_argument("--workers", type=int, default=2, help="DataLoader workers per rank")
    parser.add_argument("--device", choices=("cpu", "cuda"),
                        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--save-every", type=int, default=0,
                        help="Save additional EMA snapshots every N epochs (0 disables)")
    if dataset == "ms_awd":
        parser.add_argument("--band", required=True, choices=BANDS)
        parser.add_argument("--stage", choices=("full", "detector", "distill"), default="full")
        parser.add_argument("--distill-epochs", type=int, help="Override distillation duration")
    else:
        parser.set_defaults(stage="full", band=None, distill_epochs=None)
    args = parser.parse_args()
    if args.stage != "detector" and args.bank is None:
        parser.error("Distillation requires --bank")
    if args.stage == "distill" and args.weights is None:
        parser.error("A separate distillation run requires the preceding detector's --weights")
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if cfg["dataset"] != dataset:
        parser.error("The dataset and configuration must agree")
    for key in ("epochs", "batch_size", "distill_epochs"):
        if getattr(args, key) is not None:
            cfg[key] = getattr(args, key)
    world = int(os.environ.get("WORLD_SIZE", 1))
    if cfg["batch_size"] <= 0 or cfg["batch_size"] % world:
        parser.error("--batch-size must be positive and divisible by WORLD_SIZE")
    if min(cfg["epochs"], cfg.get("distill_epochs", 10)) < 1:
        parser.error("Epoch counts must be positive")
    device = torch.device(args.device)
    if device.type == "cuda":
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
        torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    try:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        if args.band:
            args.data_root = args.data_root / args.band
        bank = None
        if args.stage != "detector":
            bank = FeatureBank(args.bank, dataset, args.band, args.data_root)
        if dataset == "ms_awd":
            if args.stage != "distill":
                train_stage(dataset, args, cfg, device, world, None)
                args.pretrained = None
                args.weights = args.output_dir / "detector_ema.pth"
            if args.stage != "detector":
                train_stage(dataset, args, cfg, device, world, bank, finetune=True)
        else:
            train_stage(dataset, args, cfg, device, world, bank)
    finally:
        if world > 1:
            dist.destroy_process_group()
