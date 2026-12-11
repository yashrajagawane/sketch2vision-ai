"""Flask backend for the trained Sketch2Vision Pix2Pix generator."""
from __future__ import annotations

import io
import json
import os
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import tensorflow as tf
from flask import Flask, abort, jsonify, request, send_file, send_from_directory
from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
FRONTEND = ROOT / "frontend"
CHECKPOINT = ROOT / "artifacts" / "training" / "best_generator.keras"
DATA_DIR = Path(os.environ.get("S2V_DATA_DIR", ROOT / "artifacts")).resolve()
SAMPLE_DIR = Path(os.environ["S2V_SAMPLE_DIR"]).resolve() if os.environ.get("S2V_SAMPLE_DIR") else None
HISTORY_FILE = DATA_DIR / "history.json"
GENERATIONS = DATA_DIR / "generations"
MAX_UPLOAD = 10 * 1024 * 1024
ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD
_model = None
_model_lock = threading.Lock()
_history_lock = threading.Lock()


def _splits() -> dict:
    path = ROOT / "data" / "splits.json"
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _sample_path(row: dict) -> Path:
    """Use bundled samples in deployment, while keeping the local dataset path."""
    if SAMPLE_DIR is not None:
        bundled = SAMPLE_DIR / f"{row['identity']}.jpg"
        if bundled.is_file():
            return bundled
    relative = Path(str(row["sketch"]).replace("\\", "/"))
    return ROOT / relative


def _load_model():
    global _model
    with _model_lock:
        if _model is None and CHECKPOINT.is_file():
            _model = tf.keras.models.load_model(CHECKPOINT, compile=False)
        return _model


def _read_history() -> list[dict]:
    if not HISTORY_FILE.is_file():
        return []
    try:
        return json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return []


def _append_history(record: dict) -> None:
    HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
    with _history_lock:
        rows = _read_history()
        rows.insert(0, record)
        HISTORY_FILE.write_text(json.dumps(rows[:100], indent=2), encoding="utf-8")


def _url(record_id: str, kind: str) -> str:
    return f"/api/download/{record_id}?type={kind}&inline=1"


@app.get("/")
def index():
    return send_from_directory(FRONTEND, "index.html")


@app.get("/assets/<path:name>")
def assets(name: str):
    return send_from_directory(FRONTEND, name)


@app.get("/favicon.ico")
def favicon():
    return send_from_directory(FRONTEND, "favicon.svg", mimetype="image/svg+xml")


@app.get("/api/health")
def health():
    return jsonify({"status": "online", "model_available": CHECKPOINT.is_file(),
                    "model_loaded": _model is not None,
                    "active_model": "Sketch2Vision compact Pix2Pix U-Net + 70x70 PatchGAN" if CHECKPOINT.is_file() else None})


@app.get("/api/models")
def models():
    return jsonify({"models": [{"id": "pix2pix-cufs", "name": "Sketch2Vision Pix2Pix",
                                "framework": f"TensorFlow {tf.__version__}",
                                "available": CHECKPOINT.is_file(),
                                "checkpoint": "artifacts/training/best_generator.keras" if CHECKPOINT.is_file() else None,
                                "input_size": "128x160", "output_range": "[-1, 1]"}]})


@app.get("/api/samples")
def samples():
    rows = _splits().get("official_test", [])
    return jsonify({"samples": [{"id": row["identity"], "label": row["identity"],
                                "sketch_url": f"/api/samples/{row['identity']}/image"}
                               for row in rows[:12]]})


@app.get("/api/samples/<sample_id>/image")
def sample_image(sample_id: str):
    row = next((r for r in _splits().get("official_test", []) if r["identity"] == sample_id), None)
    if not row:
        abort(404)
    path = _sample_path(row)
    if not path.is_file():
        abort(404)
    return send_file(path, mimetype="image/jpeg", max_age=3600)


@app.post("/api/generate")
def generate():
    image = None
    filename = "sample"
    sample_id = request.form.get("sample_id")
    if sample_id:
        row = next((r for r in _splits().get("official_test", []) if r["identity"] == sample_id), None)
        if not row:
            return jsonify({"error": "Unknown sample id."}), 400
        try:
            image = Image.open(_sample_path(row))
            filename = row["sketch_name"]
        except (OSError, UnidentifiedImageError):
            return jsonify({"error": "The selected sample could not be read."}), 500
    else:
        upload = request.files.get("image")
        if upload is None or not upload.filename:
            return jsonify({"error": "Choose a PNG, JPG, JPEG, or WEBP sketch."}), 400
        suffix = Path(upload.filename).suffix.lower()
        if suffix not in ALLOWED_EXTENSIONS:
            return jsonify({"error": "Unsupported image format."}), 415
        try:
            payload = upload.read(MAX_UPLOAD + 1)
            if len(payload) > MAX_UPLOAD:
                return jsonify({"error": "Image is larger than 10 MB."}), 413
            image = Image.open(io.BytesIO(payload))
            image.load()
            filename = Path(upload.filename).name
        except (UnidentifiedImageError, OSError, ValueError):
            return jsonify({"error": "The uploaded file is not a valid image."}), 400
    try:
        from training.data import preprocess_image, rgb_white
        source = preprocess_image(image)
    except Exception:
        return jsonify({"error": "Could not preprocess the supplied image."}), 400
    model = _load_model()
    if model is None:
        return jsonify({"error": "No trained generator checkpoint is available yet."}), 503
    start = time.perf_counter()
    try:
        with _model_lock:
            generated = model(tf.convert_to_tensor(source[None, ...]), training=False).numpy()[0]
    except Exception:
        app.logger.exception("Model inference failed")
        return jsonify({"error": "Portrait generation failed. Check the model checkpoint and server log."}), 500
    elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
    original = rgb_white(image)
    output = Image.fromarray(np.clip((generated + 1) * 127.5, 0, 255).astype(np.uint8))
    generation_id = str(uuid.uuid4())
    folder = GENERATIONS / generation_id
    folder.mkdir(parents=True, exist_ok=False)
    sketch_path = folder / "sketch.png"
    output_path = folder / "generated.png"
    original.save(sketch_path, format="PNG")
    output.save(output_path, format="PNG")
    record = {"id": generation_id, "created_at": datetime.now(timezone.utc).isoformat(),
              "source_name": filename, "model": "Sketch2Vision Pix2Pix (CUHK subset)",
              "inference_ms": elapsed_ms, "sketch_file": sketch_path.relative_to(DATA_DIR).as_posix(),
              "generated_file": output_path.relative_to(DATA_DIR).as_posix()}
    _append_history(record)
    return jsonify({"id": generation_id, "created_at": record["created_at"], "inference_ms": elapsed_ms,
                    "model": record["model"], "input_url": _url(generation_id, "sketch"),
                    "generated_url": _url(generation_id, "generated"),
                    "generated_download_url": _url(generation_id, "generated").replace("&inline=1", "")})


@app.get("/api/history")
def history():
    rows = _read_history()
    return jsonify({"history": [{**r, "input_url": _url(r["id"], "sketch"),
                                 "generated_url": _url(r["id"], "generated"),
                                 "generated_download_url": _url(r["id"], "generated").replace("&inline=1", ""),
                                 "sketch_download_url": _url(r["id"], "sketch").replace("&inline=1", "")} for r in rows]})


@app.get("/api/download/<record_id>")
def download(record_id: str):
    try:
        uuid.UUID(record_id)
    except ValueError:
        abort(404)
    kind = request.args.get("type", "generated")
    if kind not in {"sketch", "generated"}:
        abort(400)
    record = next((r for r in _read_history() if r.get("id") == record_id), None)
    if not record:
        abort(404)
    relative_file = Path(record[f"{kind}_file"])
    file_path = DATA_DIR / relative_file
    expected_parent = (GENERATIONS / record_id).resolve()
    if file_path.resolve().parent != expected_parent:
        # Read generation records written by earlier local versions.
        file_path = ROOT / relative_file
    if not file_path.is_file() or file_path.resolve().parent != expected_parent:
        abort(404)
    return send_file(file_path, mimetype="image/png", as_attachment=request.args.get("inline") != "1",
                     download_name=f"sketch2vision-{kind}-{record_id[:8]}.png")


@app.get("/api/training/history")
def training_history():
    path = ROOT / "artifacts" / "training" / "history.json"
    history_rows = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else []
    return jsonify({"history": history_rows, "available": bool(history_rows)})


@app.get("/api/training/previews")
def training_previews():
    folder = ROOT / "artifacts" / "training" / "previews"
    images = sorted(folder.glob("epoch-*.jpg")) if folder.is_dir() else []
    return jsonify({"previews": [{"epoch": p.stem.removeprefix("epoch-"),
                                  "url": f"/artifacts/training/previews/{p.name}"} for p in images]})


@app.get("/artifacts/<path:relative_path>")
def artifact(relative_path: str):
    # Only generated training previews and evaluation examples are exposed;
    # arbitrary workspace paths are never served.
    if not (relative_path.startswith("training/previews/") or
            relative_path.startswith("evaluation/examples/")):
        abort(404)
    return send_from_directory(ROOT / "artifacts", relative_path)


@app.get("/api/evaluation")
def evaluation():
    path = ROOT / "artifacts" / "evaluation" / "results.json"
    if not path.is_file():
        return jsonify({"available": False, "message": "Evaluation has not completed."})
    return jsonify({"available": True, "results": json.loads(path.read_text(encoding="utf-8"))})


@app.errorhandler(413)
def too_large(_error):
    return jsonify({"error": "Image is larger than 10 MB."}), 413


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, threaded=True)
