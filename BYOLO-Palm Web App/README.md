# BYOLO-Palm web application

A local Django interface for single-image and batch detection, original/overlay inspection, and labelled cross-dataset evaluation. BYOL pretraining is already reflected in the fine-tuned detector weights. The server runs Ultralytics inference directly.

## Run on a MacBook Air M1 with VS Code

1. Extract the ZIP. Open the **BYOLO-Palm-Web** folder in VS Code. The integrated terminal should show the folder containing **manage.py**.
2. Copy your trusted fine-tuned BYOLO-Palm detector to **weights/best.pt**. Use the checkpoint behind your manuscript's primary results. The generic name alone cannot distinguish BYOL weights from SimCLR weights.
3. Install native Apple Silicon Python **3.12** or **3.11** if needed. Run the following in **Terminal → New Terminal**. First setup uses the internet to install dependencies.

       bash setup-macos.sh
       .venv/bin/python manage.py runserver 127.0.0.1:8000

4. Open **http://127.0.0.1:8000/**. Choose or drop one or more images in **Detection studio**. Set the confidence cutoff and run the queue. Select any finished image to switch between its source and overlay, inspect class counts and box coordinates, and save its annotated JPEG. Export the batch JSON for all images. Stop with Control+C. On later launches only the runserver command is needed.

In VS Code, use **Python: Select Interpreter** and select **.venv/bin/python** for editing. With the VS Code Python and Python Debugger extensions installed, you can also press F5 and choose **BYOLO-Palm on localhost** after setup. No database setup, cloud account, API key or model training is required. CPU is the default. The local server binds to your own machine.

## What the results mean

- The expected class indices are **0 Dead, 1 Grass, 2 Healthy, 3 Small and 4 Yellow**. The server checks the checkpoint's declared names on load. To verify the actual training run, compare the JSON checkpoint SHA-256 against the original run's weights using **shasum -a 256 weights/best.pt**.
- **Palm crowns** counts Dead + Healthy + Small + Yellow. **All detections** also includes Grass. Counts are predicted boxes in this image, not unique trees across multiple views. Empty results are valid.
- Defaults mirror the matched-detection notebook: **640 px**, confidence **0.25**, NMS IoU **0.70**, maximum **300** detections per image. The confidence slider controls the score filter; 0.25 is a demonstration default. Matching IoU for ground-truth evaluation does not enter this app. The counter can reach the 300-box cap in dense scenes.
- Input supports JPEG, PNG and static WebP up to 20 MiB and 24 megapixels. EXIF orientation is applied before inference. The JSON gives floating-point **[x1, y1, x2, y2]** in pixels of this oriented image, confidence, class ID/name, checkpoint hash and run settings. The annotated JPEG preserves aspect ratio with a maximum preview edge of 1,920 px. The original is not modified.
- Uploads are processed per request. Only downloads you save are retained by the application. Adding files preserves completed results. Changing the cutoff clears all results so a batch never mixes cutoffs.

## Cross-dataset validation

Open **Cross-dataset validation**. Keep the same Palm-trained detector in **weights/best.pt**. Choose **Sawit-Detect-3 v5** for forward transfer or **Palm-Apuo6 v3** for a source-domain reference. The dataset choice describes the files you supply. It does not verify the training origin of the checkpoint.

- **Complete Roboflow COCO export**: choose the ZIP containing the original test images and test/_annotations.coco.json. Train and valid folders are excluded. A ZIP containing only the test folder contents works too.
- **Your 40-image Kaggle ZIP**: choose palm_test_images_40.zip and attach the original test/_annotations.coco.json from the selected target dataset. The app selects the corresponding 20-image folder by dataset slug, matches exact filenames and dimensions, and reports how many images from the manifest were evaluated. Run again with the other target and its own annotations to get its separate report.
- **Custom image-only files**: use Detection studio. Precision, recall and AP require matching ground truth. A ZIP from another dataset must not be presented under one of these named benchmarks.
- **To create a test ZIP on macOS**: in Finder, select the COCO export's test folder, right-click and choose Compress. If the ZIP is flat, ensure it contains only the intended test images.
- Evaluation uses the native Ultralytics detector validator, on split test, inference size 640, evaluation confidence 0.001, NMS IoU 0.70, max_det 300 and batch size 8. The detection studio cutoff is independent. Keep the browser open and check the VS Code terminal for validation progress. Evaluation runs locally and can take several minutes on CPU.
- Results include mean precision, mean recall, mAP50 and mAP50–95, per-class metrics, image/box counts and JSON export with the filenames, settings and checkpoint hash. A dash means no per-class score was returned by the validator. Scores describe only the uploaded images. The separate **Notebook reference** card quotes the saved forward-transfer run and is never substituted for a measured result.
- The app stages the selected images and converts COCO boxes to normalised YOLO labels in a temporary folder. Original category IDs are mapped by name to the five model classes. Missing matches, ambiguous filenames, incompatible dimensions, unsupported annotated categories and crowd/ignore cases are reported as errors. Unannotated images represented in the manifest are retained as negatives. Evaluation requires at least one labelled object.
- Limits: 900 MiB ZIP, 3 GiB total unpacked, 2,000 selected test images, 64 MiB COCO JSON. For an exact manuscript replication, use the same checkpoint, full export, device, software version and validator settings as the saved run. This app uses the primary detector's pinned inference environment; the transfer notebook reported Ultralytics 8.4.90.

## Batch behaviour

Choose multiple files with the macOS file picker (Command-click or Shift-click), or drag them into the queue. Up to 100 images / 300 MiB are accepted per queue. The browser sends one image at a time. Completed results remain selectable if one image fails. **Stop after current image** leaves remaining files queued; running the batch again processes unfinished images. Clearing the batch discards its in-memory outputs. The aggregate count in the JSON sums detections across images; it does not deduplicate trees in overlapping views.

## Model and runtime

The dependency file pins the Ultralytics and PyTorch versions recorded by the main notebook. The Mac install uses the native wheel without CUDA. Only load a checkpoint you trust. When a file requires a custom module from your training environment, that module must be installed before inference. The weight file itself is supplied by the user. The app never selects a substitute model.

To use another local checkpoint path:

    PALM_WEIGHTS="/absolute/path/to/best.pt" .venv/bin/python manage.py runserver

The server loads the weights on the first prediction, reuses the model, and serializes inference calls. Restart after swapping models. The header reports file presence; the first successful inference verifies that the runtime can load it. **PALM_DEVICE** defaults to **cpu**. For a research screenshot, record the checkpoint SHA-256 and confidence cutoff alongside the original image and downloaded result.

## Django endpoints

**GET /** renders the interface and issues a CSRF cookie. **POST /api/detect/** takes multipart fields **image**, optional **confidence** (0.01–0.99, default 0.25) and a valid CSRF token. It returns JSON including an annotated JPEG data URL. The browser handles CSRF automatically. To call the API locally from Terminal:

    curl -s -c cookies.txt http://127.0.0.1:8000/ -o /dev/null
    token=$(awk '$6 == "csrftoken" {print $7}' cookies.txt)
    curl -s -b cookies.txt -H "X-CSRFToken: $token" -F "image=@/path/to/uav.jpg" -F "confidence=0.25" http://127.0.0.1:8000/api/detect/ > result.json

## Troubleshooting

| Symptom | Action |
|---|---|
| Checkpoint needed | Copy the final detector to weights/best.pt, confirm the filename in Finder, then refresh. |
| Class mapping mismatch | Verify the training run and five class names. A three-class Soft Teacher checkpoint or a BYOL encoder alone cannot serve this detector. |
| No matching Python package | Use native arm64 Python 3.11 or 3.12, then run setup in a fresh extracted folder. Check the internet connection on first setup. |
| Inference failed | Read the traceback in the VS Code terminal. Check model compatibility and use the default CPU device on M1. |
| No boxes at the current cutoff | Inspect the original image and try a lower cutoff. Record the value used for the reported screenshot. |
| Port already in use | Run .venv/bin/python manage.py runserver 127.0.0.1:8001 and use that address. |

## Verification

Run **.venv/bin/python manage.py test monitor** for the included upload, rendering, counting and error-path checks. Tests use controlled model outputs. To verify the actual detector end to end, run a known Palm image from your evaluation set in the app, compare boxes/counts with the same checkpoint and prediction settings in your notebook, and confirm the exported SHA-256 matches.

The interface banner uses an unannotated training-image panel from the supplied Palm SimCLR notebook (cell showing random train images). It is decorative and is excluded from inference and validation. Motion respects the device reduced-motion setting.
