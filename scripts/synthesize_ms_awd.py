"""Build the 512-pixel MS-AWD benchmark from the six native band directories."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import yaml

FOG = ["Fog-Light", "Fog-Medium", "Fog-Heavy"]
RAIN = ["Rain-Light", "Rain-Medium", "Rain-Heavy"]
COMPOUND = ["FogRain-Medium", "FogRain-Heavy"]
WEATHERS = ["Clear", *FOG, *RAIN, *COMPOUND]
LABELS = {
    "RGB": "labels",
    "Blue": "BLUE_labels",
    "Green": "labels",
    "Red": "labels",
    "Red Edge": "Red Edge_labels",
    "Near Infrared": "Near Infrared_labels",
}
BANDS = {name.replace(" ", "_"): name for name in LABELS}
GAMMA_LUT = (np.arange(256, dtype=np.float32) / 255) ** 2.2


def seed(*keys):
    s = json.dumps(keys, ensure_ascii=False, separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(s).digest()[:8], "big")


def decode(blob):
    pixels = cv2.imdecode(np.frombuffer(blob, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if pixels is None:
        raise ValueError("OpenCV could not decode image")
    if pixels.dtype not in (np.uint8, np.uint16):
        raise ValueError(f"Unsupported pixel type {pixels.dtype}")
    return pixels


def fog_field(shape, cfg, rng):
    height, width = shape[:2]
    grid = rng.standard_normal(cfg["field_grid"]).astype(np.float32)
    field = cv2.resize(grid, (width, height), interpolation=cv2.INTER_CUBIC)
    field = cv2.GaussianBlur(
        field, (0, 0), max(1, min(height, width) * cfg["blur_fraction"])
    )
    peak = float(np.max(np.abs(field)))
    return np.clip(field / max(peak, 1e-6), -1, 1)


def apply_fog(x, airlight, field, tau, k, gamma):
    transmission = np.exp(-np.float32(tau * k) * (1 + np.float32(gamma) * field))
    t = transmission[:, :, None] if x.ndim == 3 else transmission
    return x * t + airlight * (1 - t), transmission


def rain_mask(shape, coverage, lengths, direction, reference_size, rng):
    height, width = shape[:2]
    scale = (height * width / (reference_size[0] * reference_size[1])) ** 0.5
    mask = np.zeros((height, width), np.uint8)
    pixels = max(1, round(coverage * mask.size))
    n = 0
    while cv2.countNonZero(mask) < pixels:
        filled = cv2.countNonZero(mask)
        batch = max(1, min(64, (pixels - filled) // 8))
        for _ in range(batch):
            x, y = int(rng.integers(width)), int(rng.integers(height))
            length = max(1, float(rng.uniform(*lengths)) * scale)
            theta = direction + float(rng.normal(0, 0.18))
            shape_id = rng.random()
            if shape_id < 0.68:
                dx, dy = round(length * np.cos(theta)), round(length * np.sin(theta))
                cv2.line(mask, (x, y), (x + dx, y + dy), 1, 1, cv2.LINE_8)
            elif shape_id < 0.92:
                cv2.ellipse(
                    mask,
                    (x, y),
                    (max(1, round(length * 0.5)), max(1, round(scale * 0.6))),
                    np.degrees(theta),
                    0,
                    360,
                    1,
                    -1,
                )
            else:
                mask[y, x] = 1
        n += batch
        if n > pixels * 3:
            raise ValueError("Could not reach rain coverage")
    return mask


def apply_rain(x, airlight, mask, nu, alpha):
    veil = (1 - np.float32(nu)) * x + np.float32(nu) * airlight
    weights = cv2.GaussianBlur(mask.astype(np.float32), (3, 3), 0.45)
    weights = weights[:, :, None] if x.ndim == 3 else weights
    local = cv2.GaussianBlur(veil, (5, 5), 1)
    response = 0.55 * local + 0.45 * airlight
    mix = np.float32(alpha) * weights
    return (1 - mix) * veil + mix * response, weights


def linear(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(
        np.float32
    )


def inverse_linear(x):
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055).astype(
        np.float32
    )


def domain(pixels, p, rad):
    x = np.clip((pixels.astype(np.float32) - p["low"]) / (p["high"] - p["low"]), 0, 1)
    prior = np.clip(
        (np.array(p["prior_dn"], np.float32) - p["low"]) / (p["high"] - p["low"]), 0, 1
    )
    if p["linearize"]:
        x, prior = linear(x), linear(prior)
    sample = x[::8, ::8]
    q = np.quantile(sample, rad["airlight_scene_quantile"], axis=(0, 1))
    weight = rad["airlight_scene_weight"]
    air = (1 - weight) * prior + weight * np.minimum(
        q + rad["airlight_scene_margin"], 1.0
    )
    air = np.asarray(np.clip(air, 0, rad["airlight_max"]), np.float32)
    return x, air


def save_domain(x, p, dtype):
    if not np.isfinite(x).all() or float(x.min()) < -1e-6 or float(x.max()) > 1 + 1e-6:
        raise ValueError("Weather output exceeded finite working domain")
    x = np.clip(x, 0, 1)
    if p["linearize"]:
        x = inverse_linear(x)
    return np.rint(x * (p["high"] - p["low"]) + p["low"]).astype(dtype)


def bounds(interval, rng):
    return float(rng.uniform(*interval))


def plan(scene_id, weather, wcfg, global_seed):
    prng = np.random.default_rng(
        seed(global_seed, scene_id, weather, "shared_weather_parameters")
    )
    info = dict(tau=0.0, coverage=0.0, lengths=None, nu=0.0, alpha=0.0)
    if weather in FOG:
        info["tau"] = bounds(wcfg["fog"]["levels"][weather]["tau"], prng)
    if weather in RAIN + COMPOUND:
        if weather in COMPOUND:
            c = wcfg["compound"][weather]
            info["tau"] = bounds(c["tau"], prng)
            level = wcfg["rain"]["levels"][c["rain_level"]]
            info["coverage"] = bounds(c["coverage"], prng)
        else:
            level = wcfg["rain"]["levels"][weather]
            info["coverage"] = bounds(level["coverage"], prng)
        info.update(
            lengths=level["streak_length"],
            nu=bounds(level["nu"], prng),
            alpha=bounds(level["alpha"], prng),
        )
    info["direction"] = float(
        np.random.default_rng(seed(global_seed, scene_id, "rain_direction")).uniform(
            0, np.pi
        )
    )
    return info


def detector_view(pixels, name, cfg):
    """Match the archived detector inputs. This step follows native weather synthesis."""
    if name == "RGB":
        v = GAMMA_LUT[pixels]
        if v.max() == v.min():
            raise ValueError("Constant RGB frame")
        # A single range over all three channels in the detector export.
        v = (v - v.min()) / (v.max() - v.min())
    else:
        b = cfg["detector_bounds"][name]
        v = np.clip((pixels.astype(np.float32) - b["lo"]) / (b["hi"] - b["lo"]), 0, 1)
    return cv2.resize(
        (v * 255).astype(np.uint8), (512, 512), interpolation=cv2.INTER_AREA
    )


def views(sid, band, pixels, cfg, transforms):
    """Yield the original scene and, for test IDs, its eight weather variants."""
    if pixels.shape[:2] != (1300, 1600):
        raise ValueError(f"Native geometry mismatch {sid}/{band}: {pixels.shape}")
    expected = (np.uint8, 3) if band == "RGB" else (np.uint16, 2)
    if (pixels.dtype, pixels.ndim) != expected or (
        band == "RGB" and pixels.shape[2] != 3
    ):
        raise ValueError(
            f"Unexpected band type {sid}/{band}: {pixels.dtype} {pixels.shape}"
        )
    yield "Clear", detector_view(pixels, band, cfg)
    if transforms is None:
        return
    g = cfg["global_seed"]
    f = cfg["fog"]
    r = cfg["rain"]
    p = cfg["fitted"][band][str(pixels.dtype)]
    x, air = domain(pixels, p, cfg["domain"])
    shape = pixels.shape[:2]
    h = None if band == "RGB" else transforms[band]
    independent = band != "RGB" and h is None
    keys = (band, "independent_fog") if independent else ("fog", "shared")
    field = fog_field(shape, f, np.random.default_rng(seed(g, sid, *keys)))
    if h is not None:
        field = cv2.warpPerspective(
            field,
            np.array(h),
            shape[::-1],
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
    for weather in WEATHERS[1:]:
        info = plan(sid, weather, cfg, g)
        y = x
        if info["tau"]:
            y, _ = apply_fog(
                y, air, field, info["tau"], f["band_parameters"][band]["k"], f["gamma"]
            )
        if info["coverage"]:
            keys = (
                (band, weather, "independent_rain")
                if independent
                else (weather, "shared_rain")
            )
            mask = rain_mask(
                shape,
                info["coverage"],
                info["lengths"],
                info["direction"],
                r["reference_size"],
                np.random.default_rng(seed(g, sid, *keys)),
            )
            if h is not None:
                mask = cv2.warpPerspective(
                    mask, np.array(h), shape[::-1], flags=cv2.INTER_NEAREST
                )
            b = r["band_parameters"][band]
            y, _ = apply_rain(
                y,
                air,
                mask,
                info["nu"] * b["nu_multiplier"],
                info["alpha"] * b["alpha_multiplier"],
            )
        yield weather, detector_view(save_domain(y, p, pixels.dtype), band, cfg)


def labels(path):
    """Convert the current band's vehicle polygons to six-decimal horizontal targets."""
    tokens = path.read_text(encoding="utf-8-sig").split()
    if len(tokens) % 9:
        raise ValueError(f"Incomplete polygon in {path}")
    for i in range(0, len(tokens), 9):
        c = int(tokens[i])
        if c == 1:
            continue  # bicycle
        x = list(map(float, tokens[i + 1 : i + 9 : 2]))
        y = list(map(float, tokens[i + 2 : i + 9 : 2]))
        if c not in (0, 2) or not all(-1e-8 <= v <= 1 + 1e-8 for v in x + y):
            raise ValueError(f"Invalid polygon in {path}")
        left, top, right, bottom = min(x), min(y), max(x), max(y)
        cx, cy, w, h = [
            float(f"{v:.6f}") * 512
            for v in (
                (left + right) / 2,
                (top + bottom) / 2,
                right - left,
                bottom - top,
            )
        ]
        if w <= 0 or h <= 0:
            raise ValueError(f"Empty box in {path}")
        yield {0: 1, 2: 2}[c], [cx - w / 2, cy - h / 2, w, h]


def export(root, dest, band, cfg, protocol):
    name = BANDS[band]
    cats = [{"id": 1, "name": "car"}, {"id": 2, "name": "truck"}]
    tables = {
        key: dict(images=[], annotations=[], categories=cats)
        for key in ("train", "val", *WEATHERS)
    }
    for split, stems in protocol["splits"].items():
        print(f"{band} {split}: {len(stems)} sources", flush=True)
        for idx, sid in enumerate(stems, 1):
            if split != "test":
                idx = int(sid)
            source = root / name / (sid + ".JPG")
            pixels = decode(source.read_bytes())
            objects = list(labels(root / name / LABELS[name] / (sid + ".txt")))
            matrix = protocol["matrix"][sid] if split == "test" else None
            for weather, frame in views(sid, name, pixels, cfg, matrix):
                rel = Path("images") / weather / (sid + ".png")
                target = dest / band / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                ok, buffer = cv2.imencode(".png", frame)
                if not ok:
                    raise OSError(f"Failed PNG encoding {target}")
                target.write_bytes(buffer.tobytes())
                data = tables[weather if split == "test" else split]
                data["images"].append(
                    dict(id=idx, file_name=rel.as_posix(), width=512, height=512)
                )
                for category, box in objects:
                    rows = data["annotations"]
                    rows.append(
                        dict(
                            id=len(rows) + 1,
                            image_id=idx,
                            category_id=category,
                            bbox=box,
                            area=box[2] * box[3],
                            iscrowd=0,
                            segmentation=[],
                        )
                    )
    annotations = dest / band / "annotations"
    annotations.mkdir(parents=True, exist_ok=True)
    for key, data in tables.items():
        (annotations / (key + ".json")).write_text(json.dumps(data), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        required=True,
        help="Original six-band source directory",
    )
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="New benchmark directory"
    )
    parser.add_argument(
        "--band", choices=list(BANDS), help="Build one band only. Default: all six"
    )
    args = parser.parse_args()
    native = args.data_root.resolve(strict=True)
    out = args.output_dir.resolve()
    if out == native or native in out.parents:
        parser.error("Choose an output directory outside the native dataset.")
    selected = [args.band] if args.band else list(BANDS)
    if any((out / band).exists() for band in selected):
        parser.error("Output band already exists. Use a new output directory.")
    config = Path(__file__).resolve().parents[1] / "georel_kd" / "weather"
    cfg = yaml.safe_load((config / "parameters.yaml").read_text(encoding="utf-8"))
    protocol = yaml.safe_load((config / "protocol.yaml").read_text(encoding="utf-8"))
    splits = protocol["splits"]
    if (
        [len(splits[s]) for s in ("train", "val", "test")] != [299, 64, 64]
        or len(set().union(*splits.values())) != 427
        or set(splits["test"]) != set(protocol["matrix"])
    ):
        raise ValueError("Invalid paper split or test registration coverage")
    cv2.setNumThreads(1)
    for band in selected:
        export(native, out, band, cfg, protocol)


if __name__ == "__main__":
    main()
