"""Stage only the selected test images. Map COCO category names to detector indices."""
import json
import math
from collections import defaultdict
from io import BytesIO
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

from PIL import Image, UnidentifiedImageError

from .detector import IMAGE_SIZE, MAX_BYTES, MAX_PIXELS, NAMES, ModelError, InputError, load_model, model_lock

TARGETS = {"sawit": ("sawit-detect-3", "Sawit-Detect-3 v5"),
           "palm": ("palm-apuo6", "Palm-Apuo6 v3")}
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
MAX_JSON = 64 * 1024 * 1024


def select_members(archive, target):
    files = [m for m in archive.infolist() if not m.is_dir() and "__MACOSX" not in m.filename]
    if len(files) > 30000 or sum(m.file_size for m in files) > 3 * 1024**3:
        raise InputError("This archive exceeds the evaluation size limit.")
    def folders(m):
        return "/".join(PurePosixPath(m.filename).parts[:-1]).casefold()
    known = any(any(slug in folders(m) for slug, _ in TARGETS.values()) for m in files)
    if known:
        selected_slug = TARGETS[target][0]
        files = [m for m in files if selected_slug in folders(m)]
    def parts(m):
        return {p.casefold() for p in PurePosixPath(m.filename).parts[:-1]}
    has_test = any("test" in parts(m) for m in files)
    if has_test:
        files = [m for m in files if "test" in parts(m)]
    elif any(parts(m) & {"train", "val", "valid", "validation"} for m in files):
        raise InputError("The archive has dataset splits but no test folder for this target.")
    photos = [m for m in files if Path(m.filename).suffix.lower() in EXTENSIONS]
    if not 1 <= len(photos) <= 2000:
        raise InputError("Select a ZIP with 1–2,000 target test images.")
    return files, photos


def load_annotations(archive, files, supplied):
    if supplied:
        if supplied.size > MAX_JSON:
            raise InputError("Annotation JSON exceeds 64 MiB.")
        content = supplied.read()
    else:
        annotations = [m for m in files if Path(m.filename).name == "_annotations.coco.json"]
        if len(annotations) != 1 or annotations[0].file_size > MAX_JSON:
            raise InputError("Attach the matching test _annotations.coco.json, or include exactly one in the target test folder.")
        content = archive.read(annotations[0])
    data = json.loads(content)
    meta = {}
    ids = set()
    for record in data["images"]:
        name = PurePosixPath(record["file_name"]).name
        if name in meta or record["id"] in ids:
            raise InputError("The COCO manifest contains duplicate filenames or image IDs.")
        ids.add(record["id"])
        meta[name] = record
    annotations = defaultdict(list)
    for a in data["annotations"]:
        annotations[a["image_id"]].append(a)
    categories = {c["id"]: str(c["name"]).strip().lower() for c in data["categories"]}
    return meta, annotations, categories


def normalized_label(annotation, categories, width, height):
    name = categories.get(annotation["category_id"])
    indices = {n.lower(): i for i, n in enumerate(NAMES)}
    if name not in indices or annotation.get("iscrowd") or annotation.get("ignore"):
        raise InputError("An evaluated image contains an unsupported category or crowd/ignore annotation.")
    x, y, w, h = map(float, annotation["bbox"])
    if not all(map(math.isfinite, (x, y, w, h))):
        raise InputError("Non-finite COCO box coordinates.")
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(width, x+w), min(height, y+h)
    if x2 <= x1 or y2 <= y1:
        raise InputError("A COCO box has no area inside its image.")
    return f"{indices[name]} {(x1+x2)/(2*width):.9f} {(y1+y2)/(2*height):.9f} {(x2-x1)/width:.9f} {(y2-y1)/height:.9f}"


def stage_dataset(root, uploaded, supplied, target):
    images = root / "images"
    labels = root / "labels"
    images.mkdir()
    labels.mkdir()
    staged = []
    total_boxes = 0
    seen = set()
    try:
        with ZipFile(uploaded) as archive:
            files, photos = select_members(archive, target)
            meta, annotations, categories = load_annotations(archive, files, supplied)
            for index, item in enumerate(photos):
                name = PurePosixPath(item.filename).name
                if name not in meta or name in seen:
                    raise InputError(f"Missing or ambiguous ground truth for {name}. Check the target and its test annotations.")
                seen.add(name)
                if item.file_size > MAX_BYTES:
                    raise InputError(f"{name} exceeds 20 MiB.")
                raw = archive.read(item)
                with Image.open(BytesIO(raw)) as img:
                    w, h = img.size
                    if img.format not in {"JPEG","PNG","WEBP"} or w*h > MAX_PIXELS:
                        raise InputError(f"Unsupported image format or size in {name}.")
                    if img.getexif().get(274, 1) != 1 or getattr(img, "is_animated", False):
                        raise InputError(f"{name} has ambiguous orientation or multiple frames.")
                    img.load()
                rec = meta[name]
                if (w, h) != (rec["width"], rec["height"]):
                    raise InputError(f"The image dimensions disagree with the COCO record for {name}.")
                rows = [normalized_label(a, categories, w, h) for a in annotations[rec["id"]]]
                total_boxes += len(rows)
                stem = f"image_{index:05}"
                (images / (stem + Path(name).suffix.lower())).write_bytes(raw)
                (labels / (stem+".txt")).write_text("\n".join(rows))
                staged.append(name)
    except (BadZipFile, KeyError, TypeError, ValueError, UnidentifiedImageError, OSError,
            Image.DecompressionBombError, RuntimeError, NotImplementedError) as exc:
        if isinstance(exc, InputError):
            raise
        raise InputError("Could not read this ZIP and COCO manifest. Use an unencrypted original test export.") from exc
    if not total_boxes:
        raise InputError("No ground-truth boxes found in the selected images. AP is undefined.")
    spec = root / "test.yaml"
    # JSON is valid YAML; absolute root prevents ambiguity in the Ultralytics resolver.
    spec.write_text(json.dumps({"path": str(root), "train":"images", "val":"images", "test":"images",
                                "names":list(NAMES)}))
    return spec, staged, total_boxes, len(meta)


def evaluate(uploaded, supplied, target, path, device):
    if target not in TARGETS:
        raise InputError("Choose a listed evaluation target.")
    if uploaded.size > 900 * 1024 * 1024:
        raise InputError("Use a test archive of 900 MiB or less.")
    path = Path(path)
    if not path.is_file():
        raise ModelError("Place the trained Palm checkpoint at weights/best.pt first.")
    with TemporaryDirectory(prefix="byolo_eval_") as tmp:
        root = Path(tmp)
        spec, staged, count, manifest_size = stage_dataset(root, uploaded, supplied, target)
        with model_lock:
            stat = path.stat()
            model, fingerprint = load_model(path, stat.st_mtime_ns, stat.st_size)
            result = model.val(data=str(spec), split="test", imgsz=IMAGE_SIZE, batch=8,
                               conf=0.001, iou=0.7, max_det=300, workers=0, device=device,
                               plots=False, verbose=False, project=str(root / "runs"), name="evaluation")
            box = result.box
            measured_images = getattr(getattr(model, "validator", None), "seen", None)
            if measured_images is not None and measured_images != len(staged):
                raise InputError("The validator skipped images; inspect the terminal and correct the dataset.")
            metrics = {"precision":float(box.mp), "recall":float(box.mr),
                       "map50":float(box.map50), "map50_95":float(box.map)}
            by_class = {name: None for name in NAMES}
            for i, cls in enumerate(box.ap_class_index):
                p, r, ap50, ap = box.class_result(i)
                by_class[NAMES[int(cls)]] = dict(precision=float(p),recall=float(r),map50=float(ap50),map50_95=float(ap))
    return {"source_assumption":"Palm-Apuo6 trained checkpoint", "target":TARGETS[target][1],
            "images":len(staged),"manifest_images":manifest_size,"ground_truth_boxes":count,"checkpoint_sha256":fingerprint,
            "settings":{"imgsz":640,"conf":0.001,"nms_iou":0.70,"max_det":300,"split":"test","batch":8},
            "metrics":metrics,"per_class":by_class,"evaluated_filenames":staged}
