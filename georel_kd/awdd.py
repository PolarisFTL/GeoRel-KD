"""Adverse-weather diversification for source-aligned training views."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageOps
from torch.utils.data import Dataset

from .protocols import check_categories


CAD_VIEWS = ("clear", "foggy", "dusty", "lowlight")


def pdi(clear, hazy, rng):
    """Paired-domain interpolation in the original image grid."""
    if clear.size != hazy.size:
        raise ValueError("PDI requires aligned clear and hazy images.")
    return Image.blend(clear, hazy, float(rng.uniform(0.6, 1.0)))


def hazy_augment(image, boxes, rng):
    """Apply identical geometry to the image and COCO xywh boxes."""
    w, h = image.size
    if rng.random() < 0.5:
        image = ImageOps.mirror(image)
        boxes[:, 0] = w - boxes[:, 0] - boxes[:, 2]
    if rng.random() < 0.5:
        k = int(rng.integers(1, 4))
        image = image.rotate(90 * k, expand=True)
        x, y, bw, bh = boxes.unbind(1)
        rotated = {
            1: (y, w - x - bw, bh, bw),
            2: (w - x - bw, h - y - bh, bw, bh),
            3: (h - y - bh, x, bh, bw),
        }
        boxes = torch.stack(rotated[k], 1)
    image = ImageEnhance.Brightness(image).enhance(float(rng.uniform(0.9, 1.1)))
    image = ImageEnhance.Contrast(image).enhance(float(rng.uniform(0.9, 1.1)))
    return image, boxes


def sdp(x, rng):
    """Online stochastic degradation parameterization for MS-AWD training."""
    size = x.shape[0]
    kind = rng.choice(["fog", "rain", "dark"], p=[0.4, 0.3, 0.3])
    if kind == "fog":
        t = rng.uniform(0.45, 0.85)
        airlight = rng.uniform(0.75, 1.0)
        yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / size
        r = np.sqrt((yy - 0.5) ** 2 + (xx - 0.5) ** 2)
        field = 0.55 + 0.45 * np.clip(1.0 - r * 1.6, 0, 1)
        trans = (t * field)[..., None]
        x = x * trans + airlight * (1 - trans)
    elif kind == "rain":
        n = int(rng.integers(250, 600))
        ys = rng.integers(0, size, n)
        xs = rng.integers(0, size, n)
        lengths = rng.integers(8, 22, n)
        angles = rng.normal(1.9, 0.12, n)
        for y, x0, length, angle in zip(ys, xs, lengths, angles):
            for d in range(length):
                iy = int(y + d * np.sin(angle))
                ix = int(x0 + d * np.cos(angle))
                if 0 <= iy < size and 0 <= ix < size:
                    v = 1.0 - abs(d - length / 2) / length * 0.5
                    x[iy, ix] = np.clip(x[iy, ix] + 0.55 * v, 0, 1)
        x = np.clip(x * rng.uniform(0.92, 1.0) + 0.06, 0, 1)
    else:
        gamma = rng.uniform(0.35, 0.6)
        x = np.clip(x, 0, 1) ** gamma
        noise = rng.normal(0, 0.04, x.shape).astype(np.float32)
        x = np.clip(x + noise, 0, 1)
    return x.astype(np.float32)


class TrainingScenes(Dataset):
    """Sample one student view per scene and preserve annotation identities."""

    def __init__(self, root, dataset, cfg):
        self.root = Path(root)
        self.dataset = dataset
        self.seed = int(cfg["seed"])
        self.size = int(cfg["input_size"])
        self.epoch = 0
        self.pdi_prob = float(cfg.get("pdi_probability", 0.5))
        self.sdp_prob = float(cfg.get("sdp_probability", 0.75))
        doc = json.loads((self.root / "annotations/train.json").read_bytes())
        check_categories(doc, dataset)
        self.images = doc["images"]
        self.offset = 0 if dataset == "hazydet" else 1
        self.annotations = defaultdict(list)
        for ann in doc["annotations"]:
            if ann.get("iscrowd", 0) or min(ann["bbox"][2:]) <= 0:
                continue
            if not 0 <= ann["category_id"] - self.offset < cfg["num_classes"]:
                raise ValueError(f"Invalid category in annotation {ann['id']}.")
            self.annotations[ann["image_id"]].append(ann)

    def __len__(self):
        return len(self.images)

    def read_view(self, path, image):
        with Image.open(self.root / path) as file:
            if file.size != (image["width"], image["height"]):
                raise ValueError(f"Size mismatch for scene {image['id']} at {path}")
            return file.convert("RGB")

    def __getitem__(self, index):
        im = self.images[index]
        iid = int(im["id"])
        anns = self.annotations[iid]
        boxes = torch.tensor([a["bbox"] for a in anns], dtype=torch.float32).reshape(-1, 4)
        if self.dataset == "hazydet":
            token = f"{self.seed}:{self.epoch}:{iid}:hazy_aug_v1".encode()
            rng = np.random.default_rng(int.from_bytes(hashlib.sha256(token).digest()[:8], "big"))
            image = self.read_view(im["file_name"], im)
            if rng.random() < self.pdi_prob:
                image = pdi(self.read_view(im["clear_file_name"], im), image, rng)
            image, boxes = hazy_augment(image, boxes, rng)
        else:
            rng = np.random.default_rng((self.seed * 100003 + self.epoch * 7919 + iid) % 2**31)
            path = im["file_name"]
            if self.dataset == "cad_add":
                path = im["weather_views"][rng.choice(CAD_VIEWS)]
            image = self.read_view(path, im)

        width, height = image.size
        image = image.resize((self.size, self.size), Image.Resampling.BILINEAR)
        x = np.asarray(image, dtype=np.float32) / 255.0
        if self.dataset == "ms_awd" and rng.random() < self.sdp_prob:
            x = sdp(x, rng)
        boxes[:, :2] += boxes[:, 2:] / 2
        boxes /= boxes.new_tensor([width, height, width, height])
        target = {
            "image_id": torch.tensor([iid]),
            "boxes": boxes,
            "labels": torch.tensor([a["category_id"] - self.offset for a in anns], dtype=torch.long),
            "ann_ids": [int(a["id"]) for a in anns],
            "orig_size": torch.tensor([width, height]),
            "size": torch.tensor([self.size, self.size]),
        }
        return torch.from_numpy(x).permute(2, 0, 1), target
