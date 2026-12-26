"""D-FINE-S construction and strict, teacher-free checkpoint loading."""
from copy import deepcopy
from pathlib import Path
import sys

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party" / "D-FINE"))
from dfine_native.dfine import DFINE
from dfine_native.dfine_criterion import DFINECriterion
from dfine_native.dfine_decoder import DFINETransformer
from dfine_native.hgnetv2 import HGNetv2
from dfine_native.hybrid_encoder import HybridEncoder
from dfine_native.matcher import HungarianMatcher
from dfine_native.postprocessor import DFINEPostProcessor


def build_detector(config):
    """Return unwrapped student, native criterion and original-size postprocessor."""
    d = deepcopy(config["detector"])
    size = [config["input_size"]] * 2
    n = config["num_classes"]
    backbone = HGNetv2(**d["HGNetv2"])
    encoder = HybridEncoder(eval_spatial_size=size, **d["HybridEncoder"])
    decoder = DFINETransformer(num_classes=n, eval_spatial_size=size, **d["DFINETransformer"])
    student = DFINE(backbone, encoder, decoder)
    losses = d["DFINECriterion"]
    match = losses.pop("matcher")
    if match.pop("type") != "HungarianMatcher":
        raise ValueError("Expected HungarianMatcher")
    matcher = HungarianMatcher(use_focal_loss=True, **match)
    criterion = DFINECriterion(matcher=matcher, num_classes=n, **losses)
    post = DFINEPostProcessor(num_classes=n, use_focal_loss=True, **d["DFINEPostProcessor"])
    return student, criterion, post


def load_weights(model, path):
    """Load the student exactly, including geometry buffers. Never discard keys."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    state = ckpt.get("model", ckpt)
    return model.load_state_dict(state, strict=True)


def load_inference(config_path, weights, device="cpu"):
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    model, _, post = build_detector(cfg)
    load_weights(model, weights)
    return model.to(device).eval(), post.to(device).eval(), cfg
