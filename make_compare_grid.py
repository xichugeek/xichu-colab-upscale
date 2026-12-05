"""Build registered 4x crop comparisons and RGB PSNR/SSIM from local images."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from cloud_worker import digest

COLS = (32, 544, 1056)
CROPS = {
    "sample_01_vintage_alley": (16/480, 13/320, 120/480, 104/320),
    "sample_02_retro_camera": (227/480, 121/320, 120/480, 104/320),
    "sample_03_clocktower_harbor": (164/480, 57/320, 120/480, 104/320),
}


def rgb(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def box(image, region):
    x, y, width, height = region
    left, top = round(x * image.width), round(y * image.height)
    return left, top, left + round(width * image.width), top + round(height * image.height)


def gaussian_valid(image, kernel):
    radius = len(kernel) // 2
    height, width = image.shape[:2]
    horizontal = np.zeros((height, width - radius * 2, 3), dtype=np.float32)
    for index, weight in enumerate(kernel):
        horizontal += weight * image[:, index:index + horizontal.shape[1], :]
    result = np.zeros((height - radius * 2, horizontal.shape[1], 3), dtype=np.float32)
    for index, weight in enumerate(kernel):
        result += weight * horizontal[index:index + result.shape[0]]
    return result


def metrics(image, gt):
    if image.size != gt.size or min(image.size) < 11:
        raise ValueError("Metrics require equal RGB dimensions of at least 11 by 11.")
    a, b = (np.asarray(item, dtype=np.float32) / 255 for item in (image, gt))
    mse = float(np.mean(np.square(a - b), dtype=np.float64))
    k = np.exp(-np.square(np.arange(-5, 6, dtype=np.float32)) / (2 * 1.5**2))
    k /= k.sum()
    ma, mb = gaussian_valid(a, k), gaussian_valid(b, k)
    va, vb = gaussian_valid(a * a, k) - ma * ma, gaussian_valid(b * b, k) - mb * mb
    cov = gaussian_valid(a * b, k) - ma * mb
    c1, c2 = 0.01**2, 0.03**2
    ssim = ((2 * ma * mb + c1) * (2 * cov + c2)) / ((ma * ma + mb * mb + c1) * (va + vb + c2))
    return {"psnr_db": round(-10 * math.log10(mse), 4) if mse else None,
            "psnr_infinite": mse == 0, "ssim": round(float(ssim.mean(dtype=np.float64)), 6)}


def font(size):
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def label(canvas, position, text, size, color="#16263A"):
    ImageDraw.Draw(canvas).text(position, text, font=font(size), fill=color)


def fit(image, size, resample):
    return ImageOps.contain(image, size, resample)


def center(canvas, image, x, y, width, height):
    canvas.paste(image, (x + (width - image.width)//2, y + (height - image.height)//2))


def build_panel(name, low, bicubic, ai, region, scores, dest):
    canvas = Image.new("RGB", (1568, 988), "#F1F5F9")
    label(canvas, (32, 20), name.replace("_", " "), 35)
    size_in, size_out = " x ".join(map(str, low.size)), " x ".join(map(str, ai.size))
    images = (low, bicubic, ai)
    headers = (f"Low-res source  |  {size_in}",
               f"Bicubic 4x  |  {size_out}", f"Real-ESRGAN 4x  |  {size_out}")
    source_box = box(low, region)
    result_box = tuple(edge * 4 for edge in source_box)
    for index, (x, photo, heading) in enumerate(zip(COLS, images, headers)):
        label(canvas, (x, 77), heading, 24)
        preview = fit(photo, (480, 320), Image.Resampling.NEAREST if index == 0 else Image.Resampling.LANCZOS)
        guide = source_box if index == 0 else result_box
        scaled = tuple(round(edge * preview.size[i % 2] / photo.size[i % 2]) for i, edge in enumerate(guide))
        ImageDraw.Draw(preview).rectangle(scaled, outline="#FFE000", width=3)
        center(canvas, preview, x, 113, 480, 320)
        crop = photo.crop(guide)
        if index == 0:
            crop = crop.resize((crop.width * 4, crop.height * 4), Image.Resampling.NEAREST)
        crop = fit(crop, (480, 416), Image.Resampling.LANCZOS)
        center(canvas, crop, x, 492, 480, 416)
        if index:
            m = scores["bicubic" if index == 1 else "realesrgan"]
            psnr = "inf" if m["psnr_infinite"] else f"{m['psnr_db']:.2f}"
            label(canvas, (x, 924), f"PSNR {psnr} dB   SSIM {m['ssim']:.4f}", 24)
    label(canvas, (32, 451), "Same crop at 400% of the input scale", 23)
    label(canvas, (32, 924), "Input shown with nearest-neighbor pixels", 24)
    canvas.save(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--gt-dir", required=True, type=Path,
                        help="Provide <input-stem>_gt.png or the episode samples manifest.")
    parser.add_argument("--results-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    report = json.loads((args.results_dir / "gpu_batch.json").read_text(encoding="utf-8"))
    manifest_path = args.gt_dir / "samples_manifest.json"
    originals = {}
    if manifest_path.is_file():
        originals = {row["lowres_file"]: row for row in json.loads(manifest_path.read_text(encoding="utf-8-sig"))}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for row in report["samples"]:
        name = row["input"]["name"]
        input_path = args.input_dir / name
        baseline = args.results_dir / row["outputs"]["bicubic"]["name"]
        neural = args.results_dir / row["outputs"]["realesrgan"]["name"]
        if originals and name not in originals:
            raise ValueError("Input missing from samples manifest.")
        record = originals.get(name, {})
        stem = Path(name).stem
        pair = record.get("name", stem)
        gt_path = args.gt_dir / record.get("gt_file", stem + "_gt.png")
        gt_hash = digest(gt_path)
        if (digest(input_path) != row["input"]["sha256"] or
                record.get("lowres_sha256", row["input"]["sha256"]) != row["input"]["sha256"] or
                digest(baseline) != row["outputs"]["bicubic"]["sha256"] or
                digest(neural) != row["outputs"]["realesrgan"]["sha256"] or
                gt_hash != record.get("gt_sha256", gt_hash)):
            raise ValueError("Input, result, or ground truth checksum mismatch.")
        low, bicubic, ai, gt = map(rgb, (input_path, baseline, neural, gt_path))
        scores = {"bicubic": metrics(bicubic, gt), "realesrgan": metrics(ai, gt)}
        region = CROPS.get(pair, (0.375, 0.3375, 0.25, 0.325))
        panel = args.output_dir / f"{pair}_compare_400pct.png"
        build_panel(pair, low, bicubic, ai, region, scores, panel)
        rows.append({"sample": pair, "input": name, "gt": gt_path.name, "gt_sha256": gt_hash,
                     "crop_input_xyxy": box(low, region), "scores": scores,
                     "comparison": panel.name, "comparison_sha256": digest(panel)})
    overview = Image.new("RGB", (1568, 988 * len(rows)), "#F1F5F9")
    for index, row in enumerate(rows):
        with Image.open(args.output_dir / row["comparison"]) as panel:
            overview.paste(panel, (0, 988 * index))
    overview_path = args.output_dir / ("upscale_compare_all3.png" if len(rows) == 3 else "upscale_compare_all.png")
    overview.save(overview_path)
    data = {
        "psnr": "RGB [0,1], full image, no crop border, infinite score stored as null",
        "ssim": "RGB channel mean, 11x11 Gaussian sigma 1.5, valid centers, K1=0.01, K2=0.03",
        "rows": rows, "overview": {"name": overview_path.name, "sha256": digest(overview_path)},
    }
    (args.output_dir / "quality_metrics.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"PASS | {len(rows)} registered 400% comparisons | PSNR and SSIM")


if __name__ == "__main__":
    main()
