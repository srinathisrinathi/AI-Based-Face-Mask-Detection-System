import io
import json
import os
from collections import deque
from datetime import datetime

import numpy as np
import tensorflow as tf
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps

BASE = os.path.dirname(os.path.abspath(__file__))
CLASSES = ["WithMask", "WithoutMask"]  # same order as model.py
IMG_SIZE = (160, 160)

model = tf.keras.models.load_model(os.path.join(BASE, "face_mask_model.keras"))
app = FastAPI(title="MaskGuard")
app.mount("/static", StaticFiles(directory=os.path.join(BASE, "static")), name="static")

stats = {"total": 0, "WithMask": 0, "WithoutMask": 0}
history = deque(maxlen=10)


def test_accuracy():
    try:
        with open(os.path.join(BASE, "metrics.json")) as f:
            return round(json.load(f)["test_accuracy"] * 100, 2)
    except (OSError, KeyError, ValueError):
        return None


@app.get("/")
def home():
    return FileResponse(os.path.join(BASE, "templates", "index.html"))


@app.get("/stats")
def get_stats():
    return {**stats, "model_accuracy": test_accuracy(), "history": list(history)}


@app.post("/predict")
def predict(file: UploadFile = File(...)):
    data = file.file.read(5 * 1024 * 1024 + 1)
    if len(data) > 5 * 1024 * 1024:
        raise HTTPException(413, "Image must be smaller than 5 MB")
    try:
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    except Exception:
        raise HTTPException(400, "Upload a valid JPG or PNG image")

    arr = np.expand_dims(np.array(img.resize(IMG_SIZE), dtype="float32"), 0)
    prob = float(model.predict(arr, verbose=0)[0][0])
    label = CLASSES[int(prob > 0.5)]
    confidence = round((prob if prob > 0.5 else 1 - prob) * 100, 2)

    stats["total"] += 1
    stats[label] += 1
    history.appendleft({"file": file.filename, "label": label, "confidence": confidence,
                        "time": datetime.now().strftime("%H:%M:%S")})
    return {"label": label, "confidence": confidence}
