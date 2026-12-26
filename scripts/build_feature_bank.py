"""Construct an offline bank using only annotations/train.json and clean training images."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from georel_kd.dinov3_extractor import load_teacher, extract
from georel_kd.gsa_cne import retrieve, exchange
from georel_kd.protocols import BANDS, CLASSES, check_categories


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=CLASSES, required=True)
    p.add_argument("--band", choices=BANDS)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--teacher-ckpt", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--query-block", type=int, default=256)
    a = p.parse_args()
    if (a.dataset == "ms_awd") != bool(a.band):
        p.error("Specify --band exactly for MS-AWD")
    if min(a.batch_size, a.query_block) <= 0:
        p.error("Batch and block sizes must be positive")
    root = a.data_root / (a.band or "")
    raw = (root / "annotations/train.json").read_bytes()
    doc = json.loads(raw)
    classes = check_categories(doc, a.dataset)
    images = {i["id"]: i for i in doc["images"]}
    anns = [o for o in doc["annotations"] if not o.get("iscrowd", 0) and min(o["bbox"][2:]) > 0]
    ids = np.array([o["id"] for o in anns], dtype=np.int64)
    if (not len(anns) or len(set(ids)) != len(ids) or len(images) != len(doc["images"])
            or not all(o["category_id"] in classes for o in anns)):
        raise ValueError("Expected unique image/annotation IDs and valid train categories")
    sources = [str(images[o["image_id"]].get("source_id", o["image_id"])) for o in anns]
    areas = [o["bbox"][2]*o["bbox"][3] for o in anns]
    labels = [o["category_id"] for o in anns]
    model = load_teacher(a.teacher_ckpt, a.device)
    g, local, e = extract(model, root, images, anns, a.dataset, a.batch_size, a.device)
    del model
    indices = retrieve(g, e, labels, areas, sources, classes, a.device, a.query_block)
    refs, valid = exchange(g, local, e, indices)
    if not valid.any():
        raise ValueError("No valid anchors. Check class counts, box areas and source groups.")
    a.output_dir.mkdir(parents=True, exist_ok=True)
    out = a.output_dir / "bank.npz"
    tmp = out.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(f, dataset=a.dataset, band=a.band or "", ann_ids=ids, valid=valid,
                 references=refs, indices=indices, global_cls=g, local=local, fused=e,
                 annotations_sha256=hashlib.sha256(raw).hexdigest(),
                 teacher_sha256=hashlib.sha256(a.teacher_ckpt.read_bytes()).hexdigest())
    tmp.replace(out)
    print(f"{out}  valid {valid.sum()}/{len(valid)}")


if __name__ == "__main__":
    main()
