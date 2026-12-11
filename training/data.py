"""Paired dataset loading and common inference preprocessing."""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
IMAGE_SIZE = (160, 128)  # height, width; portrait 4:5 model canvas


def load_splits(path: Path | None = None) -> dict:
    path = path or ROOT / "data" / "splits.json"
    return json.loads(path.read_text(encoding="utf-8"))


def rgb_white(image: Image.Image) -> Image.Image:
    """Convert to RGB while compositing transparent inputs onto white."""
    image = ImageOps.exif_transpose(image)
    if "A" in image.getbands() or "transparency" in image.info:
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(background, rgba).convert("RGB")
    return image.convert("RGB")


def letterbox(image: Image.Image, size=IMAGE_SIZE, fill=(255, 255, 255)) -> Image.Image:
    """Preserve aspect ratio and center on a white RGB canvas."""
    height, width = size
    image = rgb_white(image)
    scale = min(width / image.width, height / image.height)
    resized = image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (width, height), fill)
    canvas.paste(resized, ((width - resized.width) // 2, (height - resized.height) // 2))
    return canvas


def preprocess_image(image: Image.Image) -> np.ndarray:
    image = rgb_white(image)
    # CUHK full-page scans have a handwritten filename above the sketch. Match
    # training's crop while leaving already-cropped sketches and square canvas
    # drawings untouched.
    if image.height >= 400 and image.width / image.height < 0.76:
        image = image.crop((0, round(image.height * 0.13), image.width, image.height))
    arr = np.asarray(letterbox(image), dtype=np.float32)
    return arr / 127.5 - 1.0


def load_pair(row: dict, augment: bool = False, rng: random.Random | None = None):
    sketch_path = ROOT / row["sketch"]
    photo_path = ROOT / row["photo"]
    with Image.open(sketch_path) as im:
        if row.get("sketch_name", "").lower().startswith(("f2-", "m2-")):
            im = rgb_white(im)
            im = im.crop((0, round(im.height * 0.13), im.width, im.height))
        sketch = letterbox(im)
    with Image.open(photo_path) as im:
        photo = letterbox(im)
    if augment and (rng or random).random() < 0.5:
        sketch = ImageOps.mirror(sketch)
        photo = ImageOps.mirror(photo)
    sx = np.asarray(sketch, dtype=np.float32) / 127.5 - 1.0
    py = np.asarray(photo, dtype=np.float32) / 127.5 - 1.0
    return sx, py


def batch(rows: list[dict], augment: bool = False, rng: random.Random | None = None):
    pairs = [load_pair(row, augment, rng) for row in rows]
    return np.stack([p[0] for p in pairs]), np.stack([p[1] for p in pairs])
