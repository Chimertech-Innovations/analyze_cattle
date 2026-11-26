import io
import os
import json
import time
import glob
from typing import Optional, List

import numpy as np
import onnxruntime as ort
from PIL import Image
from fastapi import FastAPI, File, UploadFile, Form, Query, BackgroundTasks
from supabase import create_client, Client

app = FastAPI(
    title="PashuX Unified Cattle AI & Breed Classification API",
    version="1.2.0",
    description=(
        "Unified API combining BCS, Mastitis, Disease, Breed, "
        "and Supabase Telemetry"
    ),
)

# ====================================================================
# 1. SUPABASE CLOUD TELEMETRY CONFIGURATION
# ====================================================================

SUPABASE_URL = os.getenv(
    "SUPABASE_URL",
    "https://gzklovtyqonpmwwdhrpx.supabase.co",
)
# Prefer the environment variable. If it is not set, use the fallback below.
# Replace the placeholder with your new Supabase Secret Key only if you
# intentionally want to keep a fallback key in this file.
SUPABASE_KEY = os.getenv(
    "SUPABASE_KEY",
    "PASTE_YOUR_KEY_HERE",
)

supabase_client: Optional[Client] = None
try:
    if (
        SUPABASE_KEY
        and not SUPABASE_KEY.startswith(("YOUR_", "PASTE_"))
    ):
        supabase_client = create_client(SUPABASE_URL, SUPABASE_KEY)
        print("Connected to Supabase Cloud Staging Database", flush=True)
    else:
        print(
            "Running in standalone mode (set SUPABASE_KEY to enable auto-saving)",
            flush=True,
        )
except Exception as exc:
    print(f"Supabase connection failed: {exc}", flush=True)

# ====================================================================
# 2. ONNX RUNTIME ENGINE SETUP
# ====================================================================

ort_options = ort.SessionOptions()
ort_options.intra_op_num_threads = 2
providers = ["CPUExecutionProvider"]
sessions = {}

# Load breed taxonomy from a path anchored to this file, not the process cwd.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
POSSIBLE_CLASSES_PATHS = [
    os.path.join(BASE_DIR, "models", "classes.json"),
    os.path.join(BASE_DIR, "classes.json"),
]

CLASSES_PATH = next(
    (path for path in POSSIBLE_CLASSES_PATHS if os.path.isfile(path)),
    None,
)

if CLASSES_PATH is None:
    raise FileNotFoundError(
        "classes.json was not found. Checked: "
        + ", ".join(POSSIBLE_CLASSES_PATHS)
    )

with open(CLASSES_PATH, "r", encoding="utf-8") as class_file:
    class_data = json.load(class_file)

# Accept either {"classes": [...]} or a direct list [...],
# and dictionaries such as {"0": "Gir", "1": "Sahiwal"}.
if isinstance(class_data, dict):
    if "classes" in class_data:
        CLASS_NAMES = class_data["classes"]
    elif all(str(i) in class_data for i in range(len(class_data))):
        CLASS_NAMES = [class_data[str(i)] for i in range(len(class_data))]
    else:
        raise ValueError(
            "Unsupported classes.json format. Expected {'classes': [...]} "
            "or an index-to-name dictionary."
        )
elif isinstance(class_data, list):
    CLASS_NAMES = class_data
else:
    raise ValueError("classes.json must contain a list or a supported dictionary.")

if not CLASS_NAMES or not all(isinstance(name, str) for name in CLASS_NAMES):
    raise ValueError("classes.json must contain a non-empty list of breed-name strings.")

print(
    f"[SUCCESS] Loaded {len(CLASS_NAMES)} breed names from {CLASSES_PATH}",
    flush=True,
)


def get_breed_name(class_index: int) -> str:
    """Convert the model's zero-based output index into its breed label."""
    index = int(class_index)
    if index < 0 or index >= len(CLASS_NAMES):
        raise ValueError(
            f"Model predicted class index {index}, but classes.json contains "
            f"only {len(CLASS_NAMES)} class names."
        )
    return CLASS_NAMES[index]

@app.on_event("startup")
def load_all_models():
    print("\n=======================================================", flush=True)
    print("      Scanning & Loading PashuX ONNX Models", flush=True)
    print("=======================================================", flush=True)
    model_patterns = [
        ("bcs", "*bcs*.onnx"),
        ("mastitis", "*mastitis*.onnx"),
        ("disease", "*disease*.onnx"),
        ("breed", "*breed*.onnx")
    ]
    for key, pattern in model_patterns:
        matches = sorted(
            glob.glob(os.path.join(BASE_DIR, "**", pattern), recursive=True)
        )
        if key == "breed" and not matches:
            matches = sorted(
                glob.glob(os.path.join(BASE_DIR, "**", "best.onnx"), recursive=True)
            )
        if matches:
            model_path = matches[0]
            sessions[key] = ort.InferenceSession(model_path, ort_options, providers=providers)
            print(f" [LOADED] {key.upper():<10} -> {model_path}", flush=True)
            if key == "breed":
                output_shape = sessions[key].get_outputs()[0].shape
                output_classes = output_shape[-1] if output_shape else None
                print(
                    f" [BREED CHECK] classes.json={len(CLASS_NAMES)} | "
                    f"ONNX output shape={output_shape}",
                    flush=True,
                )
                if isinstance(output_classes, int) and output_classes != len(CLASS_NAMES):
                    raise ValueError(
                        f"Breed model outputs {output_classes} classes, but "
                        f"classes.json contains {len(CLASS_NAMES)} names. "
                        "Ensure classes.json matches the model's training class order."
                    )
        else:
            print(f" [MISSING] {key.upper():<10} -> Expected pattern: {pattern}", flush=True)
    print("=======================================================\n", flush=True)

# ==================================================================== # 3. PREPROCESSING PIPELINES 
# ====================================================================
def preprocess_pytorch(image_bytes: bytes, target_size=(224, 224)):
    """Used for BCS, Mastitis, and Breed (CHW, 224x224, ImageNet normalized)."""
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB").resize(target_size)
    img_np = np.array(img).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img_np = (img_np - mean) / std
    return np.expand_dims(np.transpose(img_np, (2, 0, 1)), axis=0) # [1, 3, 224, 224]
def preprocess_disease(image_bytes: bytes):
    """Used for Keras Disease Model (HWC, 300x300, 0..255 unnormalized float32)."""
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB").resize((300, 300))
    return np.expand_dims(np.asarray(img, dtype=np.float32), axis=0) # [1, 300, 300, 3]
def get_bcs_status(bcs_score: float):
    if bcs_score < 3.0:
        condition_status = "thin"
    elif bcs_score <= 3.75:
        condition_status = "ideal"
    else:
        condition_status = "fat"
    body_condition_status = "healthy" if condition_status == "ideal" else "unhealthy"
    return condition_status, body_condition_status 
# ==================================================================== # 4. BACKGROUND TASK: NON-BLOCKING SUPABASE WRITER 
# ====================================================================
def save_predictions_to_supabase(
    cattle_id: int,
    farm_id: int,
    scan_type: str,
    predictions: dict,
    ration_trigger: Optional[dict],
):
    """Persist only the results relevant to the requested scan type."""
    if not supabase_client:
        return

    try:
        if scan_type == "udder":
            mastitis = predictions.get("mastitis", {})
            if mastitis.get("detected"):
                supabase_client.table("cctv_alerts").insert({
                    "cattle_id": cattle_id,
                    "alerts": (
                        "Mastitis Positive Alert "
                        f"(Confidence: {mastitis.get('confidence', 0) * 100:.1f}%)"
                    ),
                    "severity": "critical",
                }).execute()

        elif scan_type == "rump_bcs":
            bcs = predictions.get("bcs", {})
            result = supabase_client.table("bcs_tests").insert({
                "cattle_id": cattle_id,
                "input_type": "cctv_vision_api",
                "bcs_score": bcs.get("bcs_score"),
                "condition_status": bcs.get("condition_status"),
                "body_condition_status": bcs.get("body_condition_status"),
            }).execute()
            if (
                result.data
                and ration_trigger
                and ration_trigger.get("recommended_quantity_kg", 0) > 0
            ):
                supabase_client.table("bcs_recommendations").insert({
                    "test_id": result.data[0]["id"],
                    "title": ration_trigger.get("title", "MooPoshaq Supplement"),
                    "description": ration_trigger.get("reason", "Feed boost required"),
                }).execute()

        elif scan_type == "muzzle_hoof_fmd":
            disease = predictions.get("disease", {})
            if disease.get("detected"):
                supabase_client.table("cctv_alerts").insert({
                    "cattle_id": cattle_id,
                    "alerts": (
                        f"Disease Detected: {disease.get('condition')} "
                        f"({disease.get('confidence', 0) * 100:.1f}%)"
                    ),
                    "severity": "critical",
                }).execute()

        elif scan_type == "full_body":
            breed = predictions.get("breed", {})
            supabase_client.table("pashux_cattle_analytics").insert({
                "cattle_id": cattle_id,
                "breed": breed.get("predicted_breed", "Unknown"),
                "live_ai_insights": f"Breed: {breed.get('predicted_breed', 'Unknown')}",
            }).execute()

    except Exception as err:
        print(
            f"[SUPABASE ERROR] Failed to save {scan_type} scan "
            f"for Cow {cattle_id}: {err}",
            flush=True,
        )


@app.get("/")
def root():
    return {
        "service": "PashuX Unified Cattle AI & Breed Classification API",
        "status": "online",
        "supabase_connected": supabase_client is not None,
        "models_loaded": list(sessions.keys())
    }
@app.get("/health")
def health():
    return {
        "status": "healthy",
        "active_models": list(sessions.keys()),
        "onnx_sessions": {k: "ready" for k in sessions.keys()}
    }
@app.get("/classes")
def get_classes():
    return {
        "total_classes": len(CLASS_NAMES),
        "classes": CLASS_NAMES
    }
@app.post("/predict")
async def predict_breed_standalone(
    file: UploadFile = File(..., description="Upload cattle image (JPG, PNG, JPEG, WEBP)"),
    top_k: int = Query(3, ge=1, le=10, description="Number of top predictions to return (1-10)"),
):
    if "breed" not in sessions:
        return {"error": "Breed model not loaded in models/ directory"}
    contents = await file.read()
    tensor_breed = preprocess_pytorch(contents, (224, 224))
    sess = sessions["breed"]
    logits = sess.run(None, {sess.get_inputs()[0].name: tensor_breed})[0]
    exp_logits = np.exp(logits[0] - np.max(logits[0]))
    probs = exp_logits / np.sum(exp_logits)
    top_indices = np.argsort(probs)[::-1][:top_k]
    predictions = []
    for idx in top_indices:
        breed_label = get_breed_name(int(idx))
        predictions.append({
            "breed": breed_label,
            "confidence": round(float(probs[idx]), 4),
            "percentage": f"{round(float(probs[idx]) * 100, 2)}%"
        })
    return {
        "filename": file.filename,
        "top_prediction": predictions[0]["breed"],
        "confidence": predictions[0]["confidence"],
        "top_k_candidates": predictions
    } 
# ==================================================================== # 6. MASTER ERP ENDPOINT WITH ASYNC SUPABASE AUTO-SAVE 
# ====================================================================
@app.post("/api/v1/analyze-cattle")
async def analyze_cattle(
    cattle_id: int = Form(..., description="Official cattle ID from ERP database"),
    farm_id: int = Form(..., description="Farm ID for tenant isolation"),
    scan_type: str = Form(
        "full_body",
        description="full_body, udder, rump_bcs, or muzzle_hoof_fmd",
    ),
    file: UploadFile = File(..., description="Image for the selected scan type"),
    background_tasks: BackgroundTasks = None,
):
    """Run only the model associated with scan_type."""
    supported_types = {"full_body", "udder", "rump_bcs", "muzzle_hoof_fmd"}
    if scan_type not in supported_types:
        return {
            "status": "error",
            "message": (
                f"Unsupported scan_type. Choose one of: "
                f"{', '.join(sorted(supported_types))}"
            ),
        }

    start = time.time()
    contents = await file.read()
    response = {
        "status": "success",
        "cattle_id": cattle_id,
        "farm_id": farm_id,
        "scan_type": scan_type,
        "predictions": {},
        "ration_trigger": None,
    }

    if scan_type == "full_body":
        # Full-body image -> breed classification only.
        if "breed" not in sessions:
            response["status"] = "error"
            response["predictions"]["breed"] = {"error": "Breed model not loaded"}
        else:
            session = sessions["breed"]
            tensor = preprocess_pytorch(contents, (224, 224))
            logits = session.run(None, {session.get_inputs()[0].name: tensor})[0]
            logits = np.asarray(logits[0], dtype=np.float64)
            probs = np.exp(logits - np.max(logits))
            probs /= np.sum(probs)
            indices = np.argsort(probs)[::-1][:3]
            candidates = [
                {
                    "breed": get_breed_name(int(i)),
                    "confidence": round(float(probs[i]), 4),
                }
                for i in indices
            ]
            response["predictions"]["breed"] = {
                "predicted_breed": candidates[0]["breed"],
                "confidence": candidates[0]["confidence"],
                "top_candidates": candidates,
            }

    elif scan_type == "udder":
        # Udder image -> mastitis classification only.
        if "mastitis" not in sessions:
            response["status"] = "error"
            response["predictions"]["mastitis"] = {"error": "Mastitis model not loaded"}
        else:
            session = sessions["mastitis"]
            tensor = preprocess_pytorch(contents, (224, 224))
            logits = session.run(None, {session.get_inputs()[0].name: tensor})[0]
            logits = np.asarray(logits[0], dtype=np.float64).reshape(-1)
            if logits.size == 2:
                probs = np.exp(logits - np.max(logits))
                probs /= np.sum(probs)
                mastitis_prob = float(probs[0])  # Assumes class 0 = mastitis.
            elif logits.size == 1:
                mastitis_prob = float(
                    1.0 / (1.0 + np.exp(-np.clip(logits[0], -80, 80)))
                )
            else:
                mastitis_prob = None
                response["status"] = "error"
                response["predictions"]["mastitis"] = {
                    "error": "Expected mastitis model to return one or two logits"
                }

            if mastitis_prob is not None:
                detected = mastitis_prob >= 0.5
                response["predictions"]["mastitis"] = {
                    "detected": bool(detected),
                    "confidence": round(
                        mastitis_prob if detected else 1.0 - mastitis_prob, 4
                    ),
                    "status": "Positive Alert" if detected else "Healthy Udder",
                }

    elif scan_type == "rump_bcs":
        # Rump/tailbone image -> BCS regression only.
        if "bcs" not in sessions:
            response["status"] = "error"
            response["predictions"]["bcs"] = {"error": "BCS model not loaded"}
        else:
            session = sessions["bcs"]
            tensor = preprocess_pytorch(contents, (224, 224))
            output = session.run(None, {session.get_inputs()[0].name: tensor})[0]
            raw_score = float(np.asarray(output).reshape(-1)[0])
            score = round(max(1.0, min(5.0, raw_score)), 2)
            condition, body_status = get_bcs_status(score)
            response["predictions"]["bcs"] = {
                "bcs_score": score,
                "condition_status": condition,
                "body_condition_status": body_status,
                "alert": body_status == "unhealthy",
            }

            if score < 2.50:
                response["ration_trigger"] = {
                    "title": "MooPoshaq Intensive Boost",
                    "recommended_quantity_kg": 2.50,
                    "reason": "Cattle is severely thin (BCS < 2.50)",
                }
            elif score < 3.00:
                response["ration_trigger"] = {
                    "title": "MooPoshaq Supplement",
                    "recommended_quantity_kg": 1.50,
                    "reason": "Cattle is thin (BCS < 3.00)",
                }
            else:
                response["ration_trigger"] = {
                    "title": "Maintenance Ration",
                    "recommended_quantity_kg": 0.00,
                    "reason": "No additional feed trigger from this BCS rule",
                }

    elif scan_type == "muzzle_hoof_fmd":
        # Muzzle/hoof image -> Healthy, FMD, or LSD classification only.
        if "disease" not in sessions:
            response["status"] = "error"
            response["predictions"]["disease"] = {
                "error": "FMD/LSD disease model not loaded"
            }
        else:
            session = sessions["disease"]
            tensor = preprocess_disease(contents)
            logits = session.run(None, {session.get_inputs()[0].name: tensor})[0]
            logits = np.asarray(logits[0], dtype=np.float64).reshape(-1)
            probs = np.exp(logits - np.max(logits))
            probs /= np.sum(probs)
            labels = [
                "Healthy",
                "Foot & Mouth (FMD)",
                "Lumpy Skin Disease (LSD)",
            ]
            if probs.size != len(labels):
                response["status"] = "error"
                response["predictions"]["disease"] = {
                    "error": "Expected three disease classes: Healthy, FMD, LSD"
                }
            else:
                top = int(np.argmax(probs))
                response["predictions"]["disease"] = {
                    "detected": bool(top != 0),
                    "condition": labels[top],
                    "confidence": round(float(probs[top]), 4),
                }

    response["latency_ms"] = round((time.time() - start) * 1000, 2)
    if background_tasks is not None and supabase_client is not None:
        background_tasks.add_task(
            save_predictions_to_supabase,
            cattle_id,
            farm_id,
            scan_type,
            response["predictions"],
            response["ration_trigger"],
        )
    return response
