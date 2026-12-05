"""Convierte modelos/modelo.h5 al formato Layers de TensorFlow.js."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "modelos" / "modelo_keras2.h5"
OUT = ROOT / "web" / "modelo"

if not MODEL.exists():
    raise SystemExit("No existe modelos/modelo_keras2.h5. Ejecuta exportar_pesos_conversion.py y luego reconstruir_modelo_keras2.py.")
OUT.mkdir(parents=True, exist_ok=True)
# TensorFlow.js aún usa np.object en algunas versiones. NumPy 1.26 lo quitó;
# este alias temporal permite importar el conversor sin modificar la instalación.
compat = (
    "import numpy as np, runpy, sys; "
    "np.object = object; "
    "sys.argv = ['tensorflowjs.converters.converter', "
    "'--input_format=keras', " + repr(str(MODEL)) + ", " + repr(str(OUT)) + "]; "
    "runpy.run_module('tensorflowjs.converters.converter', run_name='__main__')"
)
command = [sys.executable, "-c", compat]
print("Ejecutando:", " ".join(command))
subprocess.run(command, check=True, cwd=ROOT)
if not (OUT / "model.json").exists():
    raise SystemExit("La conversión terminó, pero no apareció web/modelo/model.json.")
print("Modelo TensorFlow.js creado en web/modelo/")
