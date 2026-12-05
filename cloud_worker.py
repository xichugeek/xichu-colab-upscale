"""Runs inside the assigned Colab kernel. No account information is processed here."""
import hashlib
import importlib.metadata
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

MODEL = "RealESRGAN_x4plus.pth"
MODEL_URL = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/" + MODEL
MODEL_SHA256 = "4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1"
SPANDREL = "0.4.2"
IN_DIR = Path("/content/upscale_in")
OUT_DIR = Path("/content/upscale_out")
SCALE = 4
HALO = 24


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download_model():
    model_path = OUT_DIR / MODEL
    print(f"MODEL GET {MODEL_URL}", flush=True)
    for attempt in range(3):
        try:
            with urllib.request.urlopen(MODEL_URL, timeout=30) as response, model_path.open("wb") as output:
                if response.status != 200:
                    raise OSError("Unexpected model HTTP status")
                while chunk := response.read(1024 * 1024):
                    output.write(chunk)
            if digest(model_path) != MODEL_SHA256:
                raise ValueError("Official model checksum mismatch")
            print(f"MODEL SHA-256 OK {MODEL_SHA256}", flush=True)
            return model_path
        except (OSError, ValueError):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def upscale_tiled(rgb, model, tile, torch, np):
    height, width = rgb.shape[:2]
    output = np.empty((height * SCALE, width * SCALE, 3), dtype=np.uint8)
    count = 0
    with torch.inference_mode():
        for y in range(0, height, tile):
            for x in range(0, width, tile):
                y1, x1 = min(y + tile, height), min(x + tile, width)
                top, left = max(0, y - HALO), max(0, x - HALO)
                bottom, right = min(height, y1 + HALO), min(width, x1 + HALO)
                patch = np.array(rgb[top:bottom, left:right], copy=True, order="C")
                value = torch.from_numpy(patch).permute(2, 0, 1).unsqueeze(0)
                value = value.to(device="cuda", dtype=torch.float32).div_(255)
                result = model(value)
                if tuple(result.shape) != (1, 3, (bottom - top) * SCALE, (right - left) * SCALE):
                    raise ValueError("Unexpected model tensor shape")
                sy, sx = (y - top) * SCALE, (x - left) * SCALE
                core = result[0, :, sy:sy + (y1 - y) * SCALE, sx:sx + (x1 - x) * SCALE]
                pixels = core.clamp(0, 1).mul(255).round().to(torch.uint8)
                output[y*SCALE:y1*SCALE, x*SCALE:x1*SCALE] = pixels.permute(1, 2, 0).cpu().numpy()
                count += 1
    return output, count


def run(job):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU unavailable")
    gpu = torch.cuda.get_device_properties(0)
    if "T4" not in gpu.name.split():
        raise RuntimeError("Requested T4 but received a different GPU")
    print(f"GPU {gpu.name} | VRAM {gpu.total_memory / 2**20:.1f} MiB | torch {torch.__version__}", flush=True)
    OUT_DIR.mkdir(exist_ok=True)
    model_path = download_model()
    subprocess.run([sys.executable, "-m", "pip", "install", "--quiet",
                    "--disable-pip-version-check", f"spandrel=={SPANDREL}"], check=True, timeout=180)
    import numpy as np
    from PIL import Image, ImageOps
    from spandrel import ImageModelDescriptor, ModelLoader

    model = ModelLoader().load_from_file(model_path)
    if not isinstance(model, ImageModelDescriptor) or model.scale != SCALE:
        raise RuntimeError("Expected a 4x image model")
    model = model.cuda().eval()
    rows = []
    outputs = []
    for record in job["inputs"]:
        src = IN_DIR / record["name"]
        if digest(src) != record["sha256"]:
            raise ValueError("Uploaded input checksum mismatch")
        with Image.open(src) as image:
            rgb = ImageOps.exif_transpose(image).convert("RGB")
        size = [axis * SCALE for axis in rgb.size]
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        result, count = upscale_tiled(np.asarray(rgb), model, job["tile"], torch, np)
        torch.cuda.synchronize()
        elapsed = round(time.perf_counter() - start, 4)
        peak = round(torch.cuda.max_memory_allocated() / 2**20, 2)
        stem = src.stem
        images = {}
        for kind, image in (("realesrgan", Image.fromarray(result)),
                            ("bicubic", rgb.resize(tuple(size), Image.Resampling.BICUBIC))):
            dest = OUT_DIR / f"{stem}_{kind}_4x.png"
            image.save(dest, compress_level=4)
            outputs.append(dest)
            images[kind] = {"name": dest.name, "sha256": digest(dest), "bytes": dest.stat().st_size}
        rows.append({"input": record, "input_resolution": list(rgb.size), "output_resolution": size,
                     "tile_count": count, "inference_seconds": elapsed, "peak_allocated_mib": peak,
                     "outputs": images})
        print(f"INFER {src.name} | {rgb.width}x{rgb.height} -> {size[0]}x{size[1]} | "
              f"tiles={count} | {elapsed:.4f} s | peak allocated {peak:.2f} MiB", flush=True)
    report = OUT_DIR / "gpu_batch.json"
    facts = {
        "gpu": gpu.name, "vram_total_mib": round(gpu.total_memory / 2**20, 2),
        "peak_allocated_mib": max(row["peak_allocated_mib"] for row in rows),
        "torch_version": torch.__version__, "cuda_version": torch.version.cuda,
        "spandrel_version": importlib.metadata.version("spandrel"),
        "model": MODEL, "model_url": MODEL_URL, "model_sha256": MODEL_SHA256,
        "tile": job["tile"], "tile_halo": HALO, "scale": SCALE, "samples": rows,
    }
    report.write_text(json.dumps(facts, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    archive = OUT_DIR / "upscale_results.zip"
    with ZipFile(archive, "w", compression=ZIP_STORED) as pack:
        for output in sorted(outputs + [report]):
            pack.write(output, output.name)
    print("GPU_REPORT " + json.dumps(facts, ensure_ascii=False, separators=(",", ":")), flush=True)
    print("ARCHIVE " + json.dumps({"sha256": digest(archive), "bytes": archive.stat().st_size}), flush=True)
