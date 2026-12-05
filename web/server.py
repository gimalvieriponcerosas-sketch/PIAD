"""Servidor local para clasificar imágenes con el modelo Keras entrenado."""
from pathlib import Path
import io
import json

from flask import Flask, jsonify, request, send_from_directory
from PIL import Image
import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"
MODEL_PATH = ROOT / "modelos" / "modelo.h5"
LABELS_PATH = ROOT / "modelos" / "etiquetas.json"
SIZE = (96, 96)
app = Flask(__name__, static_folder=None)

if not MODEL_PATH.exists():
    raise SystemExit("No existe modelos/modelo.h5. Ejecuta entrenar_modelos.py primero.")
model = tf.keras.models.load_model(MODEL_PATH, compile=False)
labels = json.loads(LABELS_PATH.read_text(encoding="utf-8")) if LABELS_PATH.exists() else ["papel", "plastico", "metal"]

@app.get("/")
def index():
    return send_from_directory(WEB, "index.html")

@app.get("/<path:name>")
def static_files(name):
    return send_from_directory(WEB, name)

@app.post("/predecir")
def predict():
    uploaded = request.files.get("imagen")
    if uploaded is None:
        return jsonify(error="Selecciona una imagen."), 400
    try:
        image = Image.open(io.BytesIO(uploaded.read())).convert("RGB").resize(SIZE)
        array = np.asarray(image, dtype=np.float32)[None, ...]
        scores = model.predict(array, verbose=0)[0]
        idx = int(np.argmax(scores))
        return jsonify(clase=labels[idx], puntuacion=float(scores[idx]), archivo=uploaded.filename)
    except Exception as exc:
        return jsonify(error=f"No se pudo procesar la imagen: {exc}"), 400

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8000, debug=False)
