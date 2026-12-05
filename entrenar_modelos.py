"""Entrena y compara dos clasificadores de imágenes: Sequential y funcional."""
from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix, classification_report

ROOT = Path(__file__).resolve().parent
CLASSES = ["papel", "plastico", "metal"]
IMAGE_SIZE = (96, 96)
BATCH_SIZE = 16
SEED = 42
EPOCHS = 10


def load_dataset(split, shuffle):
    folder = ROOT / "datos" / split
    if not folder.exists():
        raise SystemExit(f"No se encontró la carpeta: {folder}")
    try:
        return tf.keras.utils.image_dataset_from_directory(
            folder,
            class_names=CLASSES,
            image_size=IMAGE_SIZE,
            batch_size=BATCH_SIZE,
            label_mode="int",
            shuffle=shuffle,
            seed=SEED,
        )
    except Exception as exc:
        raise SystemExit(f"No se pudieron cargar las imágenes de {folder}: {exc}")


def conv_block(x, filters):
    x = tf.keras.layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
    return tf.keras.layers.MaxPooling2D()(x)


def build_sequential():
    return tf.keras.Sequential([
        tf.keras.layers.Input(shape=(*IMAGE_SIZE, 3)),
        tf.keras.layers.Rescaling(1.0 / 255),
        tf.keras.layers.Conv2D(16, 3, padding="same", activation="relu"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dropout(0.25),
        tf.keras.layers.Dense(len(CLASSES), activation="softmax"),
    ], name="clasificador_secuencial")


def build_functional():
    inputs = tf.keras.Input(shape=(*IMAGE_SIZE, 3), name="imagen_rgb")
    x = tf.keras.layers.Rescaling(1.0 / 255)(inputs)
    x = conv_block(x, 16)
    x = conv_block(x, 32)
    x = tf.keras.layers.Flatten()(x)
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.25)(x)
    outputs = tf.keras.layers.Dense(len(CLASSES), activation="softmax", name="probabilidades")(x)
    return tf.keras.Model(inputs, outputs, name="clasificador_funcional")


def main():
    train_ds = load_dataset("entrenamiento", shuffle=True)
    test_ds = load_dataset("prueba", shuffle=False)
    if sum(1 for _ in train_ds) == 0 or sum(1 for _ in test_ds) == 0:
        raise SystemExit("Las carpetas de entrenamiento y prueba deben contener imágenes.")

    # Acelera lectura y mantiene la misma división para ambos modelos.
    train_ds = train_ds.prefetch(tf.data.AUTOTUNE)
    test_ds = test_ds.prefetch(tf.data.AUTOTUNE)
    models = {"secuencial": build_sequential(), "funcional": build_functional()}
    results_dir = ROOT / "resultados"
    models_dir = ROOT / "modelos"
    results_dir.mkdir(exist_ok=True)
    models_dir.mkdir(exist_ok=True)
    metrics = {}

    for name, model in models.items():
        print(f"\nEntrenando modelo {name}...")
        model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        model.fit(train_ds, epochs=EPOCHS, validation_data=test_ds, verbose=2)
        loss, accuracy = model.evaluate(test_ds, verbose=0)
        metrics[name] = {"loss": float(loss), "accuracy": float(accuracy)}

    best_name = max(metrics, key=lambda name: metrics[name]["accuracy"])
    best_model = models[best_name]
    y_true = np.concatenate([labels.numpy() for _, labels in test_ds])
    probabilities = best_model.predict(test_ds, verbose=0)
    y_pred = probabilities.argmax(axis=1)
    accuracy = accuracy_score(y_true, y_pred)

    best_model.save(models_dir / "modelo.h5")
    (models_dir / "etiquetas.json").write_text(
        json.dumps(CLASSES, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (results_dir / "comparacion.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (results_dir / "reporte_clasificacion.txt").write_text(
        f"Modelo elegido: {best_name}\nExactitud en prueba: {accuracy:.4f} ({accuracy * 100:.2f}%)\n\n"
        + classification_report(y_true, y_pred, labels=range(len(CLASSES)), target_names=CLASSES, zero_division=0),
        encoding="utf-8",
    )

    matrix = confusion_matrix(y_true, y_pred, labels=range(len(CLASSES)))
    display = ConfusionMatrixDisplay(matrix, display_labels=CLASSES)
    display.plot(cmap="Blues", values_format="d")
    plt.title(f"Matriz de confusión — {best_name}")
    plt.tight_layout()
    plt.savefig(results_dir / "matriz_confusion.png", dpi=160)
    plt.close()

    print("\nExactitud por modelo:")
    for name, values in metrics.items():
        print(f"  {name}: {values['accuracy'] * 100:.2f}%")
    print(f"Modelo guardado: modelos/modelo.h5 ({best_name})")
    print(f"Matriz: resultados/matriz_confusion.png; reporte: resultados/reporte_clasificacion.txt")

if __name__ == "__main__":
    main()
