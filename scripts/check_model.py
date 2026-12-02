"""
check_model.py - see which Roboflow models your API key can use.

Usage:
    python scripts/check_model.py frame.jpg basketball-13eae/1 basketball-player-detection-2/20

Reads ROBOFLOW_API_KEY from .env. Runs on Roboflow's servers, so it needs internet
and uses a little of your free monthly quota.
"""
import os
import sys
from collections import Counter

from dotenv import load_dotenv
from inference_sdk import InferenceHTTPClient

load_dotenv()
key = os.environ.get("ROBOFLOW_API_KEY", "").strip()
if not key or key == "paste_your_key_here":
    sys.exit("ROBOFLOW_API_KEY is missing. Put it in the .env file first.")
if len(sys.argv) < 3:
    sys.exit("Usage: python scripts/check_model.py frame.jpg MODEL_ID [MODEL_ID ...]")

image, model_ids = sys.argv[1], sys.argv[2:]
if not os.path.exists(image):
    sys.exit(f"Image not found: {image}")

client = InferenceHTTPClient(api_url="https://serverless.roboflow.com", api_key=key)

for model_id in model_ids:
    try:
        result = client.infer(image, model_id=model_id)
        preds = result.get("predictions", [])
        counts = Counter(p["class"] for p in preds)
        ids = sorted({(p.get("class_id"), p["class"]) for p in preds}, key=lambda x: (x[0] is None, x[0]))
        print(f"{model_id}  OK -> {dict(counts)}")
        print(f"    class ids seen: {ids}")
    except Exception as e:
        print(f"{model_id}  FAILED -> {e}")
