"""Run one Real-ESRGAN batch, verify returned files, and release its Colab runtime."""
import argparse
import base64
import json
import logging
import math
import queue
import re
import shutil
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile

from cloud_worker import MODEL_SHA256, OUT_DIR, digest

VERSION = "1.0.0"
SUPPORT = {".jpg", ".jpeg", ".png", ".webp"}
ARCHIVE = "upscale_results.zip"
REPORT = "gpu_batch.json"
RECEIPT = "upscale_colab_receipt.json"
SHA = re.compile(r"[0-9a-f]{64}")
KERNEL_CHUNK = 384 * 1024


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def atomic_json(path, data):
    pending = path.with_suffix(".json.partial")
    pending.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)


def inputs_from(folder):
    if not folder.is_dir():
        raise ValueError("Input must be a directory.")
    files = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in SUPPORT)
    names = set()
    entries = []
    for path in files:
        key = path.stem.casefold()
        if path.is_symlink() or key in names or len(path.stem) > 120:
            raise ValueError("Input filenames must be distinct, regular files with short stems.")
        if re.search(r'[<>:"/\\|?*\x00-\x1f]', path.name) or path.stat().st_size == 0:
            raise ValueError("An input filename or file is invalid.")
        names.add(key)
        entries.append({"name": path.name, "sha256": digest(path), "bytes": path.stat().st_size})
    if not entries:
        raise ValueError("No supported photos in input directory.")
    return entries


def dashboard(manager):
    snapshot = manager.get_snapshot()
    usage = snapshot.get("usage")
    if not usage or not snapshot.get("auth", {}).get("authenticated"):
        raise RuntimeError("XichuColab is not authenticated.")
    return {
        "observed_at": snapshot["synced_utc"],
        "balance_cu": usage["balance_cu"],
        "active_count": usage["active_count"],
        "burn_rate_hourly": usage["burn_rate_hourly"],
        "nearest_expiry": (snapshot.get("expiry") or {}).get("nearest_expiry"),
    }, snapshot["runtimes"]


def release(manager, session, endpoint, receipt):
    attempts = []
    for index in range(1, 4):
        attempt = {"attempt": index}
        attempts.append(attempt)
        try:
            stopped = manager.stop_runtime(session, reason="upscale_batch_finally")
            attempt["stop_api_confirmed"] = bool(stopped.get("stopped"))
        except Exception as failure:
            attempt["stop_error_type"] = type(failure).__name__
        try:
            latest, runtimes = dashboard(manager)
            receipt["dashboard_after"] = latest
            receipt["active_count"] = latest["active_count"]
            receipt["end_balance_cu"] = latest["balance_cu"]
            receipt["spent_cu"] = round(receipt["start_balance_cu"] - latest["balance_cu"], 2)
            observed = [row for row in runtimes if row["name"] == session or
                        (endpoint and row.get("endpoint") == endpoint)]
            receipt["session_released"] = not observed and (
                latest["active_count"] == 0 or attempt.get("stop_api_confirmed", False)
            )
            attempt["active_count"] = latest["active_count"]
            if receipt["session_released"] and latest["active_count"] == 0:
                break
        except Exception as failure:
            attempt["check_error_type"] = type(failure).__name__
        if index < 3:
            time.sleep(index * 2)
    receipt["stop_attempts"] = attempts


def archive_marker(stdout):
    markers = [line for line in stdout.splitlines() if line.startswith("ARCHIVE ")]
    if len(markers) != 1:
        raise RuntimeError("Cloud archive marker missing or repeated.")
    data = json.loads(markers[0].removeprefix("ARCHIVE "))
    if not SHA.fullmatch(data["sha256"]) or type(data["bytes"]) is not int or data["bytes"] <= 0:
        raise ValueError("Cloud archive marker invalid.")
    return data


def check_archive(path, expected):
    if path.stat().st_size != expected["bytes"] or digest(path) != expected["sha256"]:
        raise ValueError("Downloaded archive checksum or byte count mismatch.")


def download_archive(manager, session, output, expected, log):
    """Try Contents API, then read bounded parts from the live kernel if needed."""
    remote = f"{OUT_DIR.as_posix()}/{ARCHIVE}"
    contents_pending = output / (ARCHIVE + ".contents-partial")
    finished = queue.Queue(maxsize=1)

    def contents():
        try:
            manager.download_path(remote, str(contents_pending), session_name=session)
        except Exception as failure:
            finished.put(failure)
        else:
            finished.put(None)

    threading.Thread(target=contents, daemon=True, name="colab-contents-download").start()
    try:
        problem = finished.get(timeout=180)
        if problem is not None:
            raise problem
        check_archive(contents_pending, expected)
        contents_pending.replace(output / ARCHIVE)
        return "contents_api"
    except Exception as failure:
        say(log, f"CONTENTS DOWNLOAD unavailable [{type(failure).__name__}] | using kernel chunks")

    pending = output / (ARCHIVE + ".kernel-partial")
    deadline = time.monotonic() + 240
    with pending.open("xb") as destination:
        for offset in range(0, expected["bytes"], KERNEL_CHUNK):
            amount = min(KERNEL_CHUNK, expected["bytes"] - offset)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Kernel fallback transfer timed out.")
            code = (
                "import base64\n"
                f"with open({remote!r}, 'rb') as f:\n"
                f"    f.seek({offset})\n"
                f"    chunk = f.read({amount})\n"
                # XichuColab stores a 600-character stdout preview locally.
                "print('Transfer chunk '.ljust(640, '.'), flush=True)\n"
                "print('UPSCALE_CHUNK ' + base64.b64encode(chunk).decode('ascii'), flush=True)\n"
            )
            response = manager.execute_code(code, session_name=session, auto_create=False,
                                            timeout=min(30, remaining))
            prefix = "UPSCALE_CHUNK "
            lines = [line[len(prefix):] for line in response["stdout"].splitlines()
                     if line.startswith(prefix)]
            if response["status"] != "ok" or len(lines) != 1:
                raise RuntimeError("Kernel fallback did not return a complete transfer chunk.")
            raw = base64.b64decode(lines[0], validate=True)
            if len(raw) != amount:
                raise ValueError("Kernel fallback chunk byte count mismatch.")
            destination.write(raw)
    check_archive(pending, expected)
    pending.replace(output / ARCHIVE)
    return "kernel_chunks"


def verify_and_unpack(path, output, expected, tile):
    with ZipFile(path) as archive:
        report = json.loads(archive.read(REPORT))
        if (report["model_sha256"] != MODEL_SHA256 or report["scale"] != 4 or
                report["tile"] != tile or "T4" not in report["gpu"].split()):
            raise RuntimeError("Unexpected model, scale, GPU, or tile size.")
        if [row["input"] for row in report["samples"]] != expected:
            raise ValueError("Cloud input inventory mismatch.")
        targets = {REPORT}
        for row in report["samples"]:
            if row["output_resolution"] != [axis * 4 for axis in row["input_resolution"]]:
                raise ValueError("Cloud output resolution mismatch.")
            if not math.isfinite(row["inference_seconds"]) or row["inference_seconds"] <= 0:
                raise ValueError("Invalid cloud inference time.")
            if set(row["outputs"]) != {"realesrgan", "bicubic"}:
                raise ValueError("Missing model or baseline output.")
            for kind, entry in row["outputs"].items():
                name = entry["name"]
                if name != f"{Path(row['input']['name']).stem}_{kind}_4x.png" or name in targets:
                    raise ValueError("Unexpected archive filename.")
                with archive.open(name) as source:
                    if (archive.getinfo(name).file_size != entry["bytes"] or
                            hashlib_png(source, row["output_resolution"]) != entry["sha256"]):
                        raise ValueError("Cloud output checksum or PNG geometry mismatch.")
                targets.add(name)
        if sorted(archive.namelist()) != sorted(targets):
            raise ValueError("Unexpected files in result archive.")
        for name in sorted(targets):
            with archive.open(name) as source, (output / name).open("xb") as dest:
                shutil.copyfileobj(source, dest)
    return report


def hashlib_png(stream, dimensions):
    import hashlib
    import struct

    header = stream.read(24)
    if (len(header) != 24 or header[:8] != b"\x89PNG\r\n\x1a\n" or header[12:16] != b"IHDR" or
            list(struct.unpack(">II", header[16:24])) != dimensions):
        raise ValueError("Invalid PNG signature or dimensions.")
    checksum = hashlib.sha256(header)
    while chunk := stream.read(1024 * 1024):
        checksum.update(chunk)
    return checksum.hexdigest()


def say(log, line):
    print(line, flush=True)
    with log.open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")


def run_cloud(manager, source, output, inputs, tile, timeout):
    before, _ = dashboard(manager)
    if before["active_count"] != 0:
        raise RuntimeError("Account already has an active runtime. An idle account is needed for the CU delta.")
    session = "upscale_" + uuid.uuid4().hex[:12]
    log = output / "upscale_console.txt"
    receipt_path = output / RECEIPT
    receipt = {
        "version": VERSION, "status": "starting", "created_at": utc(), "session": session,
        "machine_requested": "T4", "high_mem": False, "tile": tile, "inputs": inputs,
        "dashboard_before": before, "start_balance_cu": before["balance_cu"],
        "create_attempts": 0, "session_released": False, "active_count": None,
    }
    atomic_json(receipt_path, receipt)
    endpoint = None
    failure_stage = "create"
    try:
        say(log, f"xichu-colab-upscale {VERSION} | request T4 standard RAM | tile={tile}")
        receipt["create_attempts"] = 1
        atomic_json(receipt_path, receipt)
        instance = manager.create_runtime(name=session, machine="T4", high_mem=False, probe=False)
        session, endpoint = instance["session"], instance["endpoint"]
        receipt.update(session=session, status="assigned")
        atomic_json(receipt_path, receipt)
        say(log, f"ASSIGNED T4 | {len(inputs)} input files")
        failure_stage = "prepare_upload"
        init = manager.execute_code(
            "from pathlib import Path\nPath('/content/upscale_in').mkdir(exist_ok=True)",
            session_name=session, auto_create=False, timeout=45,
        )
        if init["status"] != "ok":
            raise RuntimeError("Could not prepare the Colab input directory.")
        for entry in inputs:
            manager.upload_path(str(source / entry["name"]), "/content/upscale_in/" + entry["name"],
                                session_name=session)
        say(log, "UPLOAD /content/upscale_in/ complete")
        worker = Path(__file__).with_name("cloud_worker.py").read_text(encoding="utf-8")
        code = worker + "\nrun(" + repr({"inputs": inputs, "tile": tile}) + ")\n"
        failure_stage = "inference"
        response = manager.execute_code(code, session_name=session, auto_create=False, timeout=timeout)
        if response["status"] != "ok":
            failure_name = str(response.get("error", "")).partition(":")[0]
            if re.fullmatch(r"[A-Za-z][A-Za-z0-9_.]{0,70}", failure_name):
                receipt["cloud_error_type"] = failure_name
        for line in response["stdout"].splitlines():
            if line.startswith(("GPU ", "MODEL ", "INFER ", "ARCHIVE ")):
                say(log, line)
        if response["status"] != "ok":
            raise RuntimeError("Colab worker failed. Inspect the local XichuColab execution record.")
        failure_stage = "download"
        expected = archive_marker(response["stdout"])
        cloud = [line.removeprefix("GPU_REPORT ") for line in response["stdout"].splitlines()
                 if line.startswith("GPU_REPORT ")]
        if len(cloud) != 1:
            raise RuntimeError("Cloud GPU report missing or repeated.")
        receipt.update(status="cloud_results_ready", cloud_report=json.loads(cloud[0]),
                       archive={"name": ARCHIVE, **expected, "local_verified": False})
        atomic_json(receipt_path, receipt)
        transfer = download_archive(manager, session, output, expected, log)
        receipt.update(status="archive_verified", download_method=transfer)
        receipt["archive"]["local_verified"] = True
        say(log, f"DOWNLOAD SHA-256 OK {expected['sha256']} | {expected['bytes']} bytes")
    except BaseException as failure:
        receipt.update(status="failed", failed_stage=failure_stage, error_type=type(failure).__name__)
        raise
    finally:
        if receipt["create_attempts"]:
            receipt["finally_entered_at"] = utc()
            release(manager, session, endpoint, receipt)
            receipt["stop_verified"] = receipt["session_released"] and receipt["active_count"] == 0
            atomic_json(receipt_path, receipt)
            say(log, "FINALLY STOP " + json.dumps({
                key: receipt.get(key) for key in ("session_released", "active_count",
                                                   "start_balance_cu", "end_balance_cu", "spent_cu")
            }, separators=(",", ":")))
    if not receipt["stop_verified"]:
        raise RuntimeError("Runtime release and zero active instances could not be verified.")
    try:
        result = verify_and_unpack(output / ARCHIVE, output, inputs, tile)
        if result != receipt["cloud_report"]:
            raise ValueError("The cloud GPU report and verified archive report differ.")
    except Exception as failure:
        receipt.update(status="failed", failed_stage="unpack", error_type=type(failure).__name__)
        atomic_json(receipt_path, receipt)
        raise
    receipt.update(status="pass", gpu=result["gpu"], peak_allocated_mib=result["peak_allocated_mib"],
                   samples=result["samples"], finished_at=utc())
    atomic_json(receipt_path, receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--machine", choices=["T4"], default="T4")
    parser.add_argument("--tile", type=int, default=512, choices=range(32, 513, 4), metavar="32..512")
    parser.add_argument("--timeout", type=int, default=360)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    logging.disable(logging.CRITICAL)
    try:
        if args.timeout <= 0:
            raise ValueError("Timeout must be positive.")
        inputs = inputs_from(args.input_dir)
        if args.output_dir.exists() and any(args.output_dir.iterdir()):
            raise ValueError("Use an empty output directory.")
        args.output_dir.mkdir(parents=True, exist_ok=True)
        if args.verify_only:
            atomic_json(args.output_dir / "verify_only_receipt.json", {
                "version": VERSION, "status": "pass", "mode": "verify-only", "cloud_contacted": False,
                "create_attempts": 0, "spent_cu": 0, "machine_requested": args.machine,
                "tile": args.tile, "inputs": inputs,
                "cloud_worker_sha256": digest(Path(__file__).with_name("cloud_worker.py")),
            })
            print(f"VERIFY ONLY | {len(inputs)} inputs | tile={args.tile} | 0 CU")
            return 0
        from xichu_colab.colab_backend import ColabManager
        run_cloud(ColabManager(), args.input_dir, args.output_dir, inputs, args.tile, args.timeout)
    except (Exception, KeyboardInterrupt) as failure:
        message = str(failure) if type(failure) in (ValueError, RuntimeError) else ""
        if not message or any(word in message.lower() for word in ("token", "http", "\\", "@")):
            message = "Check the local receipt and XichuColab dashboard."
        print(f"FAILED [{type(failure).__name__}] {message}", file=sys.stderr, flush=True)
        return 1
    print("PASS | returned PNG files verified | 0 active runtimes", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
