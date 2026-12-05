# PIAD528_Reciclaje

Proyecto de clasificación de residuos reciclables (papel, plástico y metal) y regresión lineal entre cantidad de hojas y peso.

## Entorno

Requiere Python 3.10. Desde la raíz del proyecto, en PowerShell:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

En VS Code selecciona `.venv` con `Ctrl+Shift+P` → `Python: Select Interpreter`.

## Datos

Coloca fotos propias (al menos 20 por clase) en `datos/entrenamiento/{papel,plastico,metal}` y `datos/prueba/{papel,plastico,metal}`. Usa fondos y objetos variados, sin duplicados entre entrenamiento y prueba. Conserva las carpetas vacías hasta añadir imágenes.

## Flujo

```powershell
python preparar_datos.py
python entrenar_modelos.py
python regresion_lineal.py
```

El primer script valida el inventario y escribe `resultados/inventario.csv` y `resultados/distribucion.png`. El entrenamiento guarda modelos, matriz de confusión y métricas. La regresión crea `resultados/regresion.png` a partir de `datos/hojas_peso.csv` (columnas `cantidad_hojas,peso_g`).

Para la web, convierte el modelo Keras y sirve la carpeta:

```powershell
python convertir_lite.py
python -m http.server 8000 --directory web
```

Abre http://localhost:8000. La web requiere conexión para cargar TensorFlow.js desde CDN. Para inferencia local:

```powershell
python convertir_lite.py
python predecir_lite.py datos/prueba/metal/tu_foto.jpg
```

## Evidencias

Incluye en tu informe capturas de tus ejecuciones reales, resultados y breve interpretación. Registra aquí las versiones, tamaño de imagen, orden de etiquetas y métricas obtenidas; no inventes resultados. `.venv` no se entrega.
