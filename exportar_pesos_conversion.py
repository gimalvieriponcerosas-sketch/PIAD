"""Exporta los pesos del modelo actual para reconstruirlo con Keras 2.15."""
from pathlib import Path
import tensorflow as tf

root = Path(__file__).resolve().parent
src = root / "modelos" / "modelo.h5"
dst = root / "modelos" / "pesos_conversion.npz"
if not src.exists():
    raise SystemExit("No existe modelos/modelo.h5")
model = tf.keras.models.load_model(src, compile=False)
weights = model.get_weights()
if not weights:
    raise SystemExit("El modelo no contiene pesos entrenados.")
import numpy as np
np.savez(dst, **{f"w{i}": value for i, value in enumerate(weights)})
print(f"Pesos guardados en {dst.relative_to(root)}")
