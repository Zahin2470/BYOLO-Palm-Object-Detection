from flask import Flask, render_template, request, jsonify
from ultralytics import YOLO
from PIL import Image
import cv2                     # <-- REQUIRED
import os

app = Flask(__name__)

# --------------------------------------------------------
#                   LOAD YOLO MODEL
# --------------------------------------------------------

# Your YOLO model file
yolo_model = YOLO("yolov12s.pt")  # make sure this file exists

# --------------------------------------------------------
#                   ROUTES
# --------------------------------------------------------

@app.route("/")
def index():
    return render_template("form.html")  # upload page


@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    pil_img = Image.open(file).convert("RGB")

    # Save temporary input image
    temp_path = "temp_input.jpg"
    pil_img.save(temp_path)

    # Run YOLO detection
    results = yolo_model(temp_path)[0]

    # Render detection output
    img_vis = results.plot()  # returns BGR numpy array

    # Convert from BGR → RGB
    img_vis = cv2.cvtColor(img_vis, cv2.COLOR_BGR2RGB)

    # Save output to static folder
    output_path = "static/output.jpg"
    Image.fromarray(img_vis).save(output_path)

    # Return JSON containing image path
    return jsonify({"image_url": "/static/output.jpg"})


# --------------------------------------------------------
#                   RUN APP
# --------------------------------------------------------
if __name__ == "__main__":
    app.run(debug=True)
