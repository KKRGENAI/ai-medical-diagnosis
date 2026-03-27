"""
=======================================================================
AI-Powered Medical Diagnosis System
Flask Web Application

KKR GenAI Innovations | https://kkrgenaiinnovations.com/
=======================================================================

PURPOSE:
    A simple web interface where doctors or students can upload a
    chest X-ray or MRI image and get an instant AI diagnosis with
    a Grad-CAM heatmap showing which regions influenced the prediction.

HOW TO RUN:
    python app/app.py

Then open your browser at: http://localhost:5000

FEATURES:
    - Drag & drop image upload
    - Real-time AI prediction (NORMAL / PNEUMONIA)
    - Confidence percentage
    - Grad-CAM heatmap overlay
    - Mobile-friendly design
=======================================================================
"""

import os
import io
import base64
import sys
import numpy as np
from pathlib import Path

# Add parent directory to path so we can import src/
sys.path.insert(0, str(Path(__file__).parent.parent))

from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from werkzeug.utils import secure_filename
from PIL import Image
import torch

from src.models.transfer_learning import build_model, TransferLearningModel
from src.data.preprocessing import preprocess_image, denormalize_tensor
from src.explainability.gradcam import GradCAM


# -----------------------------------------------------------------------
# App Configuration
# -----------------------------------------------------------------------

app = Flask(__name__)
CORS(app)

app.config["UPLOAD_FOLDER"]    = "app/uploads"
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024   # 10 MB
app.config["ALLOWED_EXTENSIONS"] = {"jpg", "jpeg", "png", "bmp"}

os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

# ---- Global model state ----
MODEL        = None
DEVICE       = "cuda" if torch.cuda.is_available() else "cpu"
CLASS_NAMES  = ["NORMAL", "PNEUMONIA"]
MODEL_PATH   = "outputs/models/best_model.pth"


# -----------------------------------------------------------------------
# Load Model
# -----------------------------------------------------------------------

def load_model():
    """Loads the trained model at startup."""
    global MODEL

    model = build_model(architecture="resnet50", num_classes=2, device=DEVICE)

    if os.path.exists(MODEL_PATH):
        checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
        model.load_state_dict(checkpoint["model_state"])
        print(f"[App] Model loaded from {MODEL_PATH}")
        print(f"[App] Best Val Acc: {checkpoint.get('val_acc', 'N/A'):.2f}%")
    else:
        print(f"[App] WARNING: No trained model found at {MODEL_PATH}")
        print("[App] Using random weights — train the model first!")

    model.eval()
    MODEL = model


# -----------------------------------------------------------------------
# Helper functions
# -----------------------------------------------------------------------

def allowed_file(filename: str) -> bool:
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in app.config["ALLOWED_EXTENSIONS"]
    )


def image_to_base64(img_array: np.ndarray) -> str:
    """Converts a NumPy image array to a base64 PNG string for the browser."""
    pil_img = Image.fromarray(img_array.astype(np.uint8))
    buffer  = io.BytesIO()
    pil_img.save(buffer, format="PNG")
    buffer.seek(0)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


# -----------------------------------------------------------------------
# Routes
# -----------------------------------------------------------------------

@app.route("/")
def index():
    """Serves the main diagnosis web page."""
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    """
    POST endpoint: accepts an uploaded image and returns diagnosis.

    Request: multipart/form-data with field 'file'

    Response JSON:
    {
        "prediction":  "PNEUMONIA",
        "confidence":  94.3,
        "class_idx":   1,
        "probabilities": {"NORMAL": 5.7, "PNEUMONIA": 94.3},
        "gradcam_b64": "<base64 encoded overlay image>",
        "original_b64": "<base64 encoded original image>"
    }

    Example using curl:
        curl -X POST http://localhost:5000/predict \
             -F "file=@my_xray.jpg"
    """
    if MODEL is None:
        return jsonify({"error": "Model not loaded. Train the model first."}), 503

    # --- Validate file ---
    if "file" not in request.files:
        return jsonify({"error": "No file provided."}), 400

    file = request.files["file"]

    if file.filename == "":
        return jsonify({"error": "Empty filename."}), 400

    if not allowed_file(file.filename):
        return jsonify({
            "error": f"File type not allowed. Use: {app.config['ALLOWED_EXTENSIONS']}"
        }), 400

    try:
        # --- Save file ---
        filename    = secure_filename(file.filename)
        save_path   = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        file.save(save_path)

        # --- Load original image for display ---
        original_pil  = Image.open(save_path).convert("RGB")
        original_np   = np.array(original_pil.resize((224, 224)))

        # --- Preprocess for model ---
        input_tensor  = preprocess_image(save_path, device=DEVICE)

        # --- Predict ---
        MODEL.eval()
        with torch.no_grad():
            logits = MODEL(input_tensor)
            probs  = torch.softmax(logits, dim=1)[0]

        pred_class  = probs.argmax().item()
        confidence  = probs[pred_class].item() * 100
        pred_name   = CLASS_NAMES[pred_class]

        probs_dict  = {
            name: round(probs[i].item() * 100, 2)
            for i, name in enumerate(CLASS_NAMES)
        }

        # --- Grad-CAM ---
        target_layer = MODEL.get_target_layer()
        gradcam      = GradCAM(MODEL, target_layer)

        with torch.enable_grad():
            heatmap, _ = gradcam(input_tensor.clone().detach().requires_grad_(True))

        overlay = gradcam.overlay_on_image(original_np, heatmap, alpha=0.4)
        gradcam.remove_hooks()

        # --- Encode images for browser ---
        original_b64 = image_to_base64(original_np)
        gradcam_b64  = image_to_base64(overlay)

        # --- Clean up uploaded file ---
        os.remove(save_path)

        return jsonify({
            "prediction":    pred_name,
            "confidence":    round(confidence, 1),
            "class_idx":     pred_class,
            "probabilities": probs_dict,
            "gradcam_b64":   gradcam_b64,
            "original_b64":  original_b64,
            "class_names":   CLASS_NAMES,
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/health")
def health():
    """Health check endpoint."""
    return jsonify({
        "status":      "ok",
        "model_loaded": MODEL is not None,
        "device":      DEVICE,
        "classes":     CLASS_NAMES,
        "company":     "KKR GenAI Innovations",
        "website":     "https://kkrgenaiinnovations.com/",
    })


# -----------------------------------------------------------------------
# Entry point
# -----------------------------------------------------------------------

if __name__ == "__main__":
    load_model()
    print("\n" + "="*55)
    print("  AI Medical Diagnosis System")
    print("  KKR GenAI Innovations")
    print("  https://kkrgenaiinnovations.com/")
    print("="*55)
    print(f"  Open your browser: http://localhost:5000")
    print("="*55 + "\n")
    app.run(host="0.0.0.0", port=5000, debug=False)
