import logging
import math
from pathlib import Path

from django.conf import settings
from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.cache import never_cache
from django.views.decorators.http import require_GET, require_POST

from .detector import InputError, ModelError, predict, read_photo

logger = logging.getLogger(__name__)


@require_GET
@never_cache
def home(request):
    return render(request, "index.html", {"has_file": Path(settings.MODEL_PATH).is_file()})


@require_POST
@never_cache
def detect(request):
    upload = request.FILES.get("image")
    if upload is None:
        return JsonResponse({"error": "Choose an image first."}, status=400)
    try:
        confidence = float(request.POST.get("confidence", "0.25"))
        if not math.isfinite(confidence) or not 0.01 <= confidence <= 0.99:
            raise ValueError
    except ValueError:
        return JsonResponse({"error": "Confidence must be between 0.01 and 0.99."}, status=400)
    try:
        image = read_photo(upload)
        payload = predict(image, settings.MODEL_PATH, confidence, settings.MODEL_DEVICE)
    except InputError as exc:
        return JsonResponse({"error": str(exc)}, status=400)
    except ModelError as exc:
        return JsonResponse({"error": str(exc)}, status=503)
    except Exception:
        logger.exception("Palm inference failed")
        return JsonResponse({"error": "Inference failed. Check the server log, checkpoint compatibility and PALM_DEVICE."}, status=500)
    payload["filename"] = upload.name
    return JsonResponse(payload)


@require_POST
@never_cache
def validate_dataset(request):
    from .evaluation import evaluate
    archive = request.FILES.get("archive")
    if not archive:
        return JsonResponse({"error":"Choose a ZIP of test images."}, status=400)
    try:
        report = evaluate(archive, request.FILES.get("annotations"), request.POST.get("target"),
                          settings.MODEL_PATH, settings.MODEL_DEVICE)
    except InputError as exc:
        return JsonResponse({"error":str(exc)}, status=400)
    except ModelError as exc:
        return JsonResponse({"error":str(exc)}, status=503)
    except Exception:
        logger.exception("Dataset evaluation failed")
        return JsonResponse({"error":"Evaluation failed. Check the server log and checkpoint compatibility."}, status=500)
    return JsonResponse(report)
