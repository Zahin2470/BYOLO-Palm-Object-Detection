import json
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from zipfile import ZipFile

from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import SimpleTestCase, override_settings

from .detector import InputError
from .evaluation import stage_dataset
from .tests import upload


def manifest():
    return {"images":[{"id":1,"file_name":"a.jpg","width":120,"height":90},
                      {"id":2,"file_name":"b.jpg","width":120,"height":90}],
            "categories":[{"id":42,"name":"Healthy"}],
            "annotations":[{"image_id":1,"category_id":42,"bbox":[30,0,60,90]}]}


def make_zip(paths, data=None):
    buffer = BytesIO()
    jpg = upload().read()
    with ZipFile(buffer, "w") as z:
        for path in paths:
            z.writestr(path, jpg)
        if data is not None:
            z.writestr("test/_annotations.coco.json", json.dumps(data))
    return SimpleUploadedFile("test.zip", buffer.getvalue(), content_type="application/zip")


def annotation_file(data):
    return SimpleUploadedFile("labels.json", json.dumps(data).encode(), content_type="application/json")


class EvaluationTests(SimpleTestCase):
    def test_mixed_sample_and_class_mapping(self):
        archive = make_zip(["sawit-detect-3-v5/test/a.jpg","palm-apuo6-v3/test/extra.jpg"])
        with TemporaryDirectory() as tmp:
            path, images, boxes, n = stage_dataset(Path(tmp), archive, annotation_file(manifest()), "sawit")
            self.assertEqual((images, boxes, n), (["a.jpg"], 1, 2))
            self.assertTrue(path.exists())
            row = next((Path(tmp)/"labels").glob("*.txt")).read_text().split()
            self.assertEqual(row[0], "2")
            self.assertEqual(list(map(float,row[1:])), [0.5,0.5,0.5,1.0])

    def test_refuses_missing_or_mismatched_truth(self):
        for label in [None, annotation_file(manifest())]:
            with TemporaryDirectory() as tmp, self.assertRaises(InputError):
                stage_dataset(Path(tmp),make_zip(["test/wrong.jpg"]),label,"sawit")

    def test_invalid_boxes(self):
        data = manifest()
        data["annotations"][0]["bbox"]=[1,1,-1,3]
        with TemporaryDirectory() as tmp, self.assertRaises(InputError):
            stage_dataset(Path(tmp),make_zip(["test/a.jpg"], data),None,"sawit")

    def test_validation_endpoint(self):
        model = MagicMock()
        model.validator = None
        box = SimpleNamespace(mp=.8, mr=.7, map50=.75, map=.65,
                              ap_class_index=[2], class_result=lambda i:(.8,.7,.75,.65))
        model.val.return_value = SimpleNamespace(box=box)
        with TemporaryDirectory() as tmp:
            weights = Path(tmp)/"best.pt"
            weights.touch()
            with override_settings(MODEL_PATH=weights), patch("monitor.evaluation.load_model",return_value=(model,"fixture")):
                response = self.client.post("/api/validate/",{"target":"sawit","archive":make_zip(
                    ["train/ignore.jpg","valid/ignore.jpg","test/a.jpg","test/b.jpg"],manifest())})
        self.assertEqual(response.status_code,200,response.content)
        data = response.json()
        self.assertEqual(data["evaluated_filenames"],["a.jpg","b.jpg"])
        self.assertEqual(data["ground_truth_boxes"],1)
        self.assertEqual(data["per_class"]["Healthy"]["map50_95"],.65)
        self.assertIsNone(data["per_class"]["Grass"])
        self.assertEqual(model.val.call_args.kwargs["split"],"test")
