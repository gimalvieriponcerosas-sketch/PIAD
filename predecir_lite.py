"""Predice la clase de una imagen con TensorFlow Lite y OpenCV."""
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parent
LABELS = ["papel", "plastico", "metal"]
IMAGE_SIZE = (96, 96)


def main():
    if len(sys.argv) != 2:
        raise SystemExit("Uso: python predecir_lite.py ruta/a/imagen.jpg")
    image_path = Path(sys.argv[1])
    if not image_path.is_absolute():
        image_path = ROOT / image_path
    image = cv2.imread(str(image_path))
    if image is None:
        raise SystemExit(f"No se pudo abrir la imagen: {image_path}")

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
    image = np.expand_dims(image.astype(np.float32), axis=0)

    model_path = ROOT / "modelos" / "modelo.tflite"
    if not model_path.exists():
        raise SystemExit("No existe modelos/modelo.tflite. Ejecuta convertir_lite.py primero.")
    interpreter = tf.lite.Interpreter(model_path=str(model_path))
    interpreter.allocate_tensors()
    input_info = interpreter.get_input_details()[0]
    output_info = interpreter.get_output_details()[0]
    image = image.astype(input_info["dtype"])
    interpreter.set_tensor(input_info["index"], image)
    start = time.perf_counter()
    interpreter.invoke()
    elapsed_ms = (time.perf_counter() - start) * 1000
    scores = interpreter.get_tensor(output_info["index"])[0]
    best = int(np.argmax(scores))
    print(f"Archivo: {image_path.name}")
    print(f"Predicción: {LABELS[best]}")
    print(f"Puntuación: {float(scores[best]) * 100:.2f}%")
    print(f"Tiempo de inferencia: {elapsed_ms:.2f} ms")


if __name__ == "__main__":
    main()
