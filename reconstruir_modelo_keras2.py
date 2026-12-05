"""Reconstruye el clasificador con TensorFlow/Keras 2.15 y aplica pesos exportados."""
from pathlib import Path
import tensorflow as tf

root = Path(__file__).resolve().parent
weights = root / "modelos" / "pesos_conversion.npz"
out = root / "modelos" / "modelo_keras2.h5"
if not weights.exists():
    raise SystemExit("Primero ejecuta exportar_pesos_conversion.py con el entorno principal.")
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(96, 96, 3)),
    tf.keras.layers.Rescaling(1.0 / 255),
    tf.keras.layers.Conv2D(16, 3, padding="same", activation="relu"),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu"),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(64, activation="relu"),
    tf.keras.layers.Dropout(0.25),
    tf.keras.layers.Dense(3, activation="softmax"),
])
import numpy as np
with np.load(weights) as saved:
    model.set_weights([saved[f"w{i}"] for i in range(len(saved.files))])
model.save(out, include_optimizer=False, save_format="h5")
print(f"Modelo compatible con Keras 2 guardado en {out.relative_to(root)}")
