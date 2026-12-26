"""Frozen DINOv3 ViT-S/16 teacher. Only used to construct the train bank."""
import math

import numpy as np
from PIL import Image
import torch
from torch.nn.functional import normalize

from .gfa import patch_content_weights, pool_patch_tokens, fuse_features


def load_teacher(path, device):
    import timm

    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    state = {}
    for name, tensor in ckpt.items():
        if name in ("mask_token", "rope_embed.periods"):
            continue  # unmasked crops and timm's generated rotary encoding
        if name.endswith(("attn.qkv.bias", "attn.qkv.bias_mask")):
            if name.endswith(".bias") and torch.count_nonzero(tensor):
                raise ValueError("This conversion requires a bias-free ViT-S/16 checkpoint")
            continue
        key = (name.replace("storage_tokens", "reg_token")
                   .replace(".ls1.gamma", ".gamma_1").replace(".ls2.gamma", ".gamma_2"))
        state[key] = tensor
    model = timm.create_model("vit_small_patch16_dinov3", pretrained=False, num_classes=0)
    model.load_state_dict(state, strict=True)
    return model.requires_grad_(False).eval().to(device)


def crop_tokens_input(image, box):
    """Crop a COCO xywh box, retaining the exact content extent after square padding."""
    x, y, w, h = box
    left, top = max(0, math.floor(x)), max(0, math.floor(y))
    right, bottom = min(image.width, math.ceil(x+w)), min(image.height, math.ceil(y+h))
    if right <= left or bottom <= top:
        raise ValueError(f"Empty teacher crop {box}")
    view = image.crop((left, top, right, bottom))
    side = max(view.size)
    dx, dy = (side-view.width)//2, (side-view.height)//2
    square = Image.new("RGB", (side, side), (124, 116, 104))
    square.paste(view, (dx, dy))
    pixels = np.array(square.resize((224, 224), Image.Resampling.BICUBIC), dtype=np.float32)
    x = torch.from_numpy(pixels / 255).permute(2, 0, 1)
    x = (x - x.new_tensor([.485, .456, .406])[:, None, None]) / x.new_tensor(
        [.229, .224, .225])[:, None, None]
    content = [v * 224 / side for v in (dx, dy, dx+view.width, dy+view.height)]
    return x, patch_content_weights(content).reshape(-1)


@torch.inference_mode()
def extract(model, root, images, annotations, dataset, batch_size, device):
    """One clean GT crop per training instance. Ignore four register tokens."""
    n = len(annotations)
    g = np.empty((n, 384), np.float32)
    local = np.empty_like(g)
    previous, image = None, None
    for first in range(0, n, batch_size):
        chunk = annotations[first:first+batch_size]
        crops, masks = [], []
        for a in chunk:
            im = images[a["image_id"]]
            if image is None or previous != im["id"]:
                key = "clear_file_name" if dataset == "hazydet" else "file_name"
                with Image.open(root / im[key]) as f:
                    image = f.convert("RGB")
                if image.size != (im["width"], im["height"]):
                    raise ValueError(f"Clean image size mismatch at {im['id']}")
                previous = im["id"]
            crop, mask = crop_tokens_input(image, a["bbox"])
            crops.append(crop)
            masks.append(mask)
        tokens = model.forward_features(torch.stack(crops).to(device))
        if isinstance(tokens, (list, tuple)):
            tokens = tokens[0]
        if tokens.shape[1:] != (201, 384):
            raise ValueError(f"Unexpected teacher tokens {tokens.shape}")
        sl = slice(first, first+len(chunk))
        g[sl] = normalize(tokens[:, 0].float(), dim=-1).cpu().numpy()
        local[sl], valid, _ = pool_patch_tokens(tokens[:, 5:].float().cpu().numpy(), masks)
        if not valid.all():
            raise ValueError(f"Invalid patch embedding in batch starting at {first}")
        if first % (100*batch_size) == 0:
            print(f"GFA {first+len(chunk)}/{n}", flush=True)
    e, valid, _ = fuse_features(g, local)
    if not valid.all():
        raise ValueError("Degenerate global/local fusion")
    return g, local, e
