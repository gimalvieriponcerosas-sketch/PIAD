"""Convierte modelos/modelo.h5 a TensorFlow Lite, sin cuantización."""
from pathlib import Path
import tensorflow as tf

ROOT = Path(__file__).resolve().parent
model_path = ROOT / "modelos" / "modelo.h5"
output_path = ROOT / "modelos" / "modelo.tflite"
if not model_path.exists():
    raise SystemExit("No existe modelos/modelo.h5. Ejecuta entrenar_modelos.py primero.")
model = tf.keras.models.load_model(model_path, compile=False)
converter = tf.lite.TFLiteConverter.from_keras_model(model)
output_path.write_bytes(converter.convert())
print(f"Modelo TensorFlow Lite guardado en {output_path.relative_to(ROOT)}")
