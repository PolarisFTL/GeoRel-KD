"""Convert the original transport or haze dataset into GeoRel-KD COCO views."""

import argparse
import json
import os
from pathlib import Path
from xml.etree import ElementTree

CAD = ("bus", "car", "truck")
VIEWS = ("Clear", "Foggy", "Dusty", "Lowlight")
HAZY = ("car", "truck", "bus")


def image_path(image, out):
    if not image.is_file():
        raise FileNotFoundError(image)
    return Path(os.path.relpath(image, out)).as_posix()


def cad(root, out, val):
    """Preserve the original suffix as image ID across all paired conditions."""
    src = root / "Transport Detection"
    real = root / "Real Transport Detection"
    n_test = 700
    splits = {"train": (2700, 51792), "val": (300, 5211)}
    splits.update({name.lower(): (n_test, 14511) for name in VIEWS})
    splits["real"] = (2477, 32605)
    for split, counts in splits.items():
        paired = split in ("train", "val")
        phase = "train" if paired else "test"
        folder = (
            real / "images"
            if split == "real"
            else src / ("Clear" if paired else split.capitalize()) / phase
        )
        labels = real if split == "real" else src / "Labels" / phase
        xml = {p.stem: p for p in labels.rglob("*.xml")}
        images, annotations = [], []
        for path in sorted(folder.glob("*.jpg")):
            if paired and (path.stem in val) != (split == "val"):
                continue
            tree = ElementTree.parse(xml[path.stem])
            if tuple(
                int(tree.findtext("size/" + key)) for key in ("width", "height")
            ) != (512, 512):
                raise ValueError(f"Expected a 512 x 512 tile for {path}")
            iid = int(path.stem.rsplit("_", 1)[-1])
            im = dict(id=iid, file_name=image_path(path, out), width=512, height=512)
            if paired:
                im["weather_views"] = {
                    v.lower(): image_path(src / v / phase / path.name, out)
                    for v in VIEWS
                }
            images.append(im)
            for obj in tree.findall("object"):
                if any(int(obj.findtext(k, "0")) for k in ("difficult", "ignore")):
                    raise ValueError(f"Unexpected flagged annotation in {path}")
                cls = CAD.index(obj.findtext("name").strip()) + 1
                x, y, x2, y2 = [
                    min(512, max(0, float(obj.findtext("bndbox/" + key))))
                    for key in ("xmin", "ymin", "xmax", "ymax")
                ]
                w, h = x2 - x, y2 - y
                if w > 0 and h > 0:
                    annotations.append(
                        dict(
                            id=len(annotations) + 1,
                            image_id=iid,
                            category_id=cls,
                            bbox=[x, y, w, h],
                            area=w * h,
                            iscrowd=0,
                        )
                    )
        data = dict(
            images=images,
            annotations=annotations,
            categories=[dict(id=i, name=c) for i, c in enumerate(CAD, 1)],
        )
        yield split, data, counts


def hazydet(root, out):
    for name, split, counts in [
        ("train", "train", (8000, 264551)),
        ("val", "val", (1000, 34560)),
        ("test", "synthetic", (2000, 65322)),
        ("real_world", "real200", (200, 5541)),
    ]:
        filename = "test_real.json" if name == "real_world" else name + "_coco.json"
        paths = [
            d / filename
            for d in (root / name / name, root / name)
            if (d / filename).is_file()
        ]
        if len(paths) != 1:
            raise ValueError(f"Expected one {filename} inside {root / name}")
        data = json.loads(paths[0].read_bytes())
        folder = paths[0].parent
        if {x["id"]: x["name"] for x in data["categories"]} != dict(enumerate(HAZY)):
            raise ValueError(f"Unexpected category map in {filename}")
        for im in data["images"]:
            basename = Path(im["file_name"]).name
            if split == "train":
                im["clear_file_name"] = image_path(folder / "images" / basename, out)
            im["file_name"] = image_path(
                folder / ("test" if split == "real200" else "hazy_images") / basename,
                out,
            )
        if split == "real200":
            # Match the held-out evaluation GT. Two raw car boxes have no visible area.
            images = {im["id"]: im for im in data["images"]}
            visible = []
            for ann in data["annotations"]:
                im = images[ann["image_id"]]
                x, y, w, h = ann["bbox"]
                if min(x + w, im["width"]) > max(0, x) and min(
                    y + h, im["height"]
                ) > max(0, y):
                    visible.append(dict(ann, id=len(visible) + 1))
            data["annotations"] = visible
        yield split, data, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("cad_add", "hazydet"), required=True)
    parser.add_argument(
        "--data-root", type=Path, required=True, help="Unpacked source directory"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="New root containing relative-path annotation views",
    )
    args = parser.parse_args()
    root = args.data_root.resolve(strict=True)
    dest = args.output_dir.resolve()
    target = dest / "annotations"
    if target.exists() or root == dest or root in dest.parents:
        parser.error("Use a new output directory outside the source tree.")
    if args.dataset == "cad_add":
        ids = Path(__file__).resolve().parents[1] / "docs" / "cad_val_ids.txt"
        records = cad(root, dest, set(ids.read_text(encoding="utf-8").split()))
    else:
        records = hazydet(root, dest)
    for split, data, expected in records:
        counts = (len(data["images"]), len(data["annotations"]))
        if expected != counts or len({i["id"] for i in data["images"]}) != expected[0]:
            raise ValueError(
                f"{split}: expected {expected} unique images and instances, got {counts}"
            )
        target.mkdir(parents=True, exist_ok=True)
        (target / (split + ".json")).write_text(json.dumps(data), encoding="utf-8")
        print(split, *counts, flush=True)


if __name__ == "__main__":
    main()
