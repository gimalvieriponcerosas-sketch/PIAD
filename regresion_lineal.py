"""Predice el peso (g) a partir de la cantidad de hojas con regresión lineal."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "datos" / "hojas_peso.csv"


def main():
    if not DATA_FILE.exists():
        raise SystemExit(
            "Falta datos/hojas_peso.csv. Créalo con las columnas cantidad_hojas,peso_g "
            "y agrega tus mediciones reales."
        )

    data = pd.read_csv(DATA_FILE)
    required = {"cantidad_hojas", "peso_g"}
    if not required.issubset(data.columns):
        raise SystemExit("El CSV debe tener estas columnas: cantidad_hojas,peso_g")
    data = data[["cantidad_hojas", "peso_g"]].apply(pd.to_numeric, errors="coerce").dropna()
    if len(data) < 4:
        raise SystemExit("Agrega al menos 4 mediciones válidas para separar entrenamiento y prueba.")
    if data["cantidad_hojas"].nunique() < 2:
        raise SystemExit("Registra cantidades de hojas diferentes para ajustar la recta.")

    x = data[["cantidad_hojas"]]
    y = data["peso_g"]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.25, random_state=42
    )
    model = LinearRegression().fit(x_train, y_train)
    predictions = model.predict(x_test)

    mse = mean_squared_error(y_test, predictions)
    rmse = float(np.sqrt(mse))
    r2 = r2_score(y_test, predictions) if len(y_test) >= 2 else float("nan")
    results_dir = ROOT / "resultados"
    results_dir.mkdir(exist_ok=True)

    output = pd.DataFrame({
        "cantidad_hojas": x_test["cantidad_hojas"].to_numpy(),
        "peso_real_g": y_test.to_numpy(),
        "peso_predicho_g": predictions,
    })
    output.to_csv(results_dir / "predicciones_peso.csv", index=False, encoding="utf-8-sig")

    metrics_text = (
        f"MSE: {mse:.4f}\nRMSE: {rmse:.4f} g\nR²: {r2:.4f}\n"
        f"Pendiente: {model.coef_[0]:.4f} g/hoja\nIntercepto: {model.intercept_:.4f} g\n"
        f"Mediciones: {len(data)}; entrenamiento: {len(x_train)}; prueba: {len(x_test)}\n"
    )
    (results_dir / "metricas_regresion.txt").write_text(metrics_text, encoding="utf-8")

    x_line = np.linspace(data["cantidad_hojas"].min(), data["cantidad_hojas"].max(), 100)
    plt.scatter(x["cantidad_hojas"], y, color="#3182bd", label="Mediciones")
    plt.plot(x_line, model.predict(pd.DataFrame({"cantidad_hojas": x_line})), color="#e6550d", label="Recta ajustada")
    plt.xlabel("Cantidad de hojas")
    plt.ylabel("Peso (g)")
    plt.title("Regresión lineal: cantidad de hojas y peso")
    plt.legend()
    plt.tight_layout()
    plt.savefig(results_dir / "regresion.png", dpi=160)
    plt.close()

    print(metrics_text)
    print("Guardados resultados/predicciones_peso.csv y resultados/regresion.png")


if __name__ == "__main__":
    main()
