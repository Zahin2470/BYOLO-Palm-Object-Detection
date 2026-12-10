import base64
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import Client, SimpleTestCase, override_settings
from PIL import Image

from .detector import ModelError, load_model


def upload():
    stream = BytesIO()
    image = Image.new("RGB", (120, 90), "#91ad78")
    image.save(stream, "JPEG")
    return SimpleUploadedFile("test.jpg", stream.getvalue(), content_type="image/jpeg")


def model_with_boxes(empty=False):
    model = MagicMock()
    boxes = model.predict.return_value[0].boxes.cpu.return_value
    boxes.xyxy.tolist.return_value = [] if empty else [[10, 12, 70, 65], [25, 8, 70, 19]]
    boxes.cls.tolist.return_value = [] if empty else [2.0, 1.0]
    boxes.conf.tolist.return_value = [] if empty else [0.94, 0.83]
    return model


class WorkflowTests(SimpleTestCase):
    def test_page_emits_csrf(self):
        response = self.client.get("/")
        self.assertContains(response, "Palm detection")
        self.assertIn("csrftoken", response.cookies)
        self.assertEqual(Client(enforce_csrf_checks=True).post("/api/detect/").status_code, 403)

    def test_input_errors(self):
        self.assertEqual(self.client.get("/api/detect/").status_code, 405)
        self.assertEqual(self.client.post("/api/detect/").status_code, 400)
        for cutoff in ["nan", "1.01", "-1", "bad"]:
            response = self.client.post("/api/detect/", {"image": upload(), "confidence": cutoff})
            self.assertEqual(response.status_code, 400)
        broken = SimpleUploadedFile("image.jpg", b"bad data")
        self.assertEqual(self.client.post("/api/detect/", {"image": broken}).status_code, 400)

    def test_unconfigured_model(self):
        with TemporaryDirectory() as tmp, override_settings(MODEL_PATH=Path(tmp) / "missing.pt"):
            response = self.client.post("/api/detect/", {"image": upload()})
        self.assertEqual(response.status_code, 503)
        self.assertIn("Checkpoint missing", response.json()["error"])

    def test_detections_and_empty_results(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "best.pt"
            path.touch()
            for empty in [False, True]:
                model = model_with_boxes(empty)
                with override_settings(MODEL_PATH=path), patch("monitor.detector.load_model", return_value=(model, "fixture")):
                    response = self.client.post("/api/detect/", {"image": upload(), "confidence": "0.35"})
                self.assertEqual(response.status_code, 200)
                report = response.json()
                self.assertEqual(model.predict.call_args.kwargs["conf"], 0.35)
                self.assertEqual(report["class_counts"]["Grass"], int(not empty))
                self.assertEqual(report["palm_count"], int(not empty))
                self.assertEqual(report["total_detections"], 0 if empty else 2)
                self.assertEqual(report["image_size"], {"width": 120, "height": 90})
                jpeg = base64.b64decode(report["annotated_image"].split(",", 1)[1])
                with Image.open(BytesIO(jpeg)) as overlay:
                    self.assertEqual(overlay.format, "JPEG")
                    self.assertEqual(overlay.size, (120, 90))

    def test_wrong_class_mapping(self):
        package = MagicMock()
        package.YOLO.return_value.task = "detect"
        package.YOLO.return_value.names = {0: "abnormal_palm", 1: "healthy_palm"}
        with patch.dict("sys.modules", {"ultralytics": package}), self.assertRaises(ModelError):
            load_model(Path("wrong.pt"), 123, 456)
