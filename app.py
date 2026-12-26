import io, json, os
from collections import deque
from datetime import datetime

import numpy as np
from ai_edge_litert.interpreter import Interpreter
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps

BASE = os.path.dirname(os.path.abspath(__file__))
CLASSES = ["WithMask", "WithoutMask"]

interpreter = Interpreter(model_path=os.path.join(BASE, "model.tflite"))
interpreter.allocate_tensors()
INPUT = interpreter.get_input_details()[0]["index"]
OUTPUT = interpreter.get_output_details()[0]["index"]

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
async def predict(file: UploadFile = File(...)):
    data = await file.read(5 * 1024 * 1024 + 1)
    if len(data) > 5 * 1024 * 1024:
        raise HTTPException(413, "Image must be smaller than 5 MB")
    try:
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    except Exception:
        raise HTTPException(400, "Upload a valid JPG or PNG image")

    arr = np.expand_dims(np.array(img.resize((160, 160)), dtype="float32"), 0)
    interpreter.set_tensor(INPUT, arr)
    interpreter.invoke()
    prob = float(interpreter.get_tensor(OUTPUT)[0][0])
    label = CLASSES[int(prob > 0.5)]
    confidence = round((prob if prob > 0.5 else 1 - prob) * 100, 2)

    stats["total"] += 1
    stats[label] += 1
    history.appendleft({"file": file.filename, "label": label, "confidence": confidence,
                        "time": datetime.now().strftime("%H:%M:%S")})
    return {"label": label, "confidence": confidence}
