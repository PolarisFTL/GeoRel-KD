"""Teacher-free inference and unweighted split means under the COCO bbox protocol."""
import argparse
import json
from pathlib import Path
import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from .detector import ROOT, load_inference
from .protocols import BANDS, CONFIGS, SPLITS, check_categories


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def mean(results):
    return {k: sum(x[k] for x in results) / len(results)
            for k in ("AP50", "AP75", "AP50_95")}


@torch.inference_mode()
def evaluate(model, post, size, root, split, dataset, args, output):
    gt = COCO(str(root / "annotations" / (split + ".json")))
    cat_ids = check_categories(gt.dataset, dataset)
    images = gt.dataset["images"]
    if len(gt.imgs) != len(images) or not images:
        raise ValueError("Expected unique image IDs and at least one image")
    if any(a["category_id"] not in cat_ids for a in gt.dataset["annotations"]):
        raise ValueError("Unknown GT category")
    spectral = dataset == "ms_awd"
    archived = args.archive_format
    batch = args.batch_size or (16 if spectral else 1)
    detections = []
    for i in range(0, len(images), batch):
        part = images[i:i+batch]
        tensors, sizes = [], []
        for im in part:
            with Image.open(root / im["file_name"]) as image:
                if image.size != (im["width"], im["height"]):
                    raise ValueError(f"GT/image geometry mismatch at {im['id']}")
                if archived and spectral and image.size != (size, size):
                    raise ValueError("Archived spectral evaluation needs 512-pixel square GT and images")
                sizes.append(image.size)
                tensors.append(to_tensor(image.convert("RGB").resize(
                    (size, size), Image.Resampling.BILINEAR)))
        x = torch.stack(tensors).to(args.device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=archived and spectral):
            results = post(model(x), torch.tensor(sizes, device=args.device))
        for im, result in zip(part, results):
            boxes = result["boxes"].float().cpu()
            scores = result["scores"].float().cpu()
            if not (boxes.isfinite().all() and scores.isfinite().all()):
                raise FloatingPointError(f"Non-finite prediction for {im['id']}")
            for box, score, label in zip(boxes, scores.tolist(), result["labels"].tolist()):
                if archived and not spectral:
                    if score < 0.001:
                        continue
                    x1, y1, x2, y2 = [round(x, 1) for x in box.tolist()]
                    score = round(score, 4)
                    bbox = [x1, y1, max(0., x2-x1), max(0., y2-y1)]
                else:
                    x1, y1, x2, y2 = box
                    if archived and (x2 <= x1 or y2 <= y1):
                        continue
                    bbox = [float(x1), float(y1), float(x2-x1), float(y2-y1)]
                detections.append(dict(image_id=im["id"], category_id=cat_ids[label],
                                       bbox=bbox, score=score))
    dump(output / f"{split}.predictions.json", detections)
    if detections:
        dt = gt.loadRes(detections)
    else:
        dt = COCO()
        dt.dataset = dict(images=images, categories=gt.dataset["categories"], annotations=[])
        dt.createIndex()
    evaluator = COCOeval(gt, dt, "bbox")
    evaluator.params.maxDets = [1, 10, 100]
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    metrics = {k: float(v)*100 for k, v in zip(("AP50_95", "AP50", "AP75"), evaluator.stats)}
    if archived:
        metrics = {k: round(v/100, 4)*100 if spectral else round(v, 2) for k, v in metrics.items()}
    return dict(images=len(images), candidates=len(detections), **metrics)


def main(dataset):
    p = argparse.ArgumentParser(description=f"GeoRel-KD TFI on {dataset} (AP in percent)")
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--config", type=Path, default=ROOT / "configs" / CONFIGS[dataset])
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch-size", type=int)
    p.add_argument("--split", choices=(*SPLITS[dataset], "val", "all"), default="all")
    p.add_argument("--archive-format", action="store_true",
                   help="Use historical export precision and postprocessing. See README.")
    if dataset == "ms_awd":
        p.add_argument("--band", choices=(*BANDS, "all"), default="all")
    else:
        p.set_defaults(band="")
    a = p.parse_args()
    if a.batch_size is not None and a.batch_size < 1:
        p.error("--batch-size must be positive")
    if a.archive_format and a.band and torch.device(a.device).type != "cuda":
        p.error("The archived spectral protocol requires CUDA FP16")
    if a.band == "all" and not a.weights.is_dir():
        p.error("All-band evaluation requires a directory containing six checkpoints")
    report = {"dataset": dataset, "archive_format": a.archive_format, "unit": "%", "runs": {}}
    splits = SPLITS[dataset] if a.split == "all" else (a.split,)
    for band in BANDS if a.band == "all" else (a.band,):
        ckpt = a.weights
        if band and ckpt.is_dir():
            ckpt = ckpt / f"georel_kd_{band}.pth"
        model, post, cfg = load_inference(a.config, ckpt, a.device)
        if cfg["dataset"] != dataset:
            raise ValueError("Wrong dataset configuration")
        scores = {s: evaluate(model, post, cfg["input_size"], a.data_root / band, s, dataset,
                              a, a.output_dir / band) for s in splits}
        run = {"splits": scores, "mean": mean(list(scores.values()))}
        if dataset == "cad_add" and a.split == "all":
            run["mean4"] = mean(list(scores.values())[:4])
        report["runs"][band or dataset] = run
        del model, post
    if a.band == "all":
        report["six_band_mean"] = mean([v["mean"] for v in report["runs"].values()])
    dump(a.output_dir / "metrics.json", report)
    print(json.dumps(report, indent=2))
