"""Inference for one trusted, local Ultralytics detection checkpoint."""
import base64
import hashlib
import io
import threading
import warnings
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps, UnidentifiedImageError

NAMES = ("Dead", "Grass", "Healthy", "Small", "Yellow")
COLORS = ("#DDA39C", "#B99CE8", "#6AD6A2", "#86BBFD", "#FBD36B")
MAX_BYTES = 20 * 1024 * 1024
MAX_PIXELS = 24_000_000
NMS_IOU = 0.70
IMAGE_SIZE = 640
MAX_DETECTIONS = 300
model_lock = threading.Lock()


class InputError(ValueError):
    pass


class ModelError(RuntimeError):
    pass


def read_photo(upload):
    if upload.size > MAX_BYTES:
        raise InputError("Use an image smaller than or equal to 20 MB.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(upload) as source:
                if source.format not in {"JPEG", "PNG", "WEBP"}:
                    raise InputError("Choose a JPEG, PNG or WebP image.")
                if source.width * source.height > MAX_PIXELS:
                    raise InputError("This image exceeds 24 megapixels. Resize it and try again.")
                if getattr(source, "is_animated", False):
                    raise InputError("Choose a single still image.")
                return ImageOps.exif_transpose(source).convert("RGB")
    except (OSError, UnidentifiedImageError, Image.DecompressionBombError,
            Image.DecompressionBombWarning, SyntaxError) as exc:
        raise InputError("This image could not be decoded. Try another photo.") from exc


@lru_cache(maxsize=1)
def load_model(path, modified_ns, size):
    # File metadata invalidates the cache when the user replaces the checkpoint.
    from ultralytics import YOLO
    model = YOLO(str(path), task="detect")
    names = model.names
    mapping = tuple(str(names[i]).strip().casefold() for i in range(len(names)))
    if model.task != "detect" or mapping != tuple(n.casefold() for n in NAMES):
        raise ModelError("The checkpoint must be the five-class Palm detector in Dead, Grass, Healthy, Small, Yellow order.")
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    return model, digest


def annotate(image, detections):
    preview = image.copy()
    preview.thumbnail((1920, 1920), Image.Resampling.LANCZOS)
    scale_x, scale_y = preview.width / image.width, preview.height / image.height
    draw = ImageDraw.Draw(preview)
    font = ImageFont.load_default(size=max(12, min(18, preview.width // 72)))
    for d in detections:
        x1, y1, x2, y2 = d["xyxy"]
        x1, x2 = x1 * scale_x, x2 * scale_x
        y1, y2 = y1 * scale_y, y2 * scale_y
        color = COLORS[d["class_id"]]
        draw.rectangle((x1, y1, x2, y2), outline=color, width=2)
        label = f'{d["class_name"]} {d["confidence"]:.2f}'
        left, top, right, bottom = draw.textbbox((0, 0), label, font=font)
        width, height = right - left + 6, bottom - top + 4
        x = max(0, min(x1, preview.width - width))
        y = max(0, y1 - height)
        draw.rectangle((x, y, x + width, y + height), fill=color)
        draw.text((x + 3 - left, y + 2 - top), label, font=font, fill="#14221C")
    with io.BytesIO() as buf:
        preview.save(buf, format="JPEG", quality=90)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def predict(image, path, confidence, device):
    path = Path(path)
    if not path.is_file():
        raise ModelError("Checkpoint missing. Copy your BYOLO-Palm best.pt into the weights folder.")
    with model_lock:
        stat = path.stat()
        model, fingerprint = load_model(path, stat.st_mtime_ns, stat.st_size)
        result = model.predict(image, conf=confidence, iou=NMS_IOU, imgsz=IMAGE_SIZE,
                               max_det=MAX_DETECTIONS, device=device, verbose=False)[0]
        boxes = result.boxes.cpu()
        detections = []
        counts = dict.fromkeys(NAMES, 0)
        for coords, class_id, score in zip(boxes.xyxy.tolist(), boxes.cls.tolist(), boxes.conf.tolist()):
            index = int(class_id)
            name = NAMES[index]
            counts[name] += 1
            detections.append({"class_id": index, "class_name": name, "confidence": score, "xyxy": coords})
    return {
        "image_size": {"width": image.width, "height": image.height},
        "checkpoint_sha256": fingerprint, "confidence_threshold": confidence,
        "nms_iou": NMS_IOU, "inference_size": IMAGE_SIZE, "max_det": MAX_DETECTIONS,
        "total_detections": len(detections), "palm_count": len(detections) - counts["Grass"],
        "class_counts": counts, "detections": detections, "annotated_image": annotate(image, detections),
    }
