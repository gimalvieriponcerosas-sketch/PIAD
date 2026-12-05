"""Valida el inventario de imágenes y produce un gráfico de distribución."""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parent
CLASES = ("papel", "plastico", "metal")
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
def main():
    rows = []
    for split in ("entrenamiento", "prueba"):
        for clase in CLASES:
            folder = ROOT / "datos" / split / clase
            folder.mkdir(parents=True, exist_ok=True)
            images = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in EXTS)
            rows.extend({"archivo": p.relative_to(ROOT).as_posix(), "clase": clase, "grupo": split} for p in images)
    df = pd.DataFrame(rows, columns=["archivo", "clase", "grupo"])
    out = ROOT / "resultados"
    out.mkdir(exist_ok=True)
    df.to_csv(out / "inventario.csv", index=False, encoding="utf-8-sig")
    counts = df.groupby(["clase", "grupo"]).size().unstack(fill_value=0).reindex(CLASES, fill_value=0)
    counts = counts.reindex(columns=["entrenamiento", "prueba"], fill_value=0)
    ax = counts.plot(kind="bar", figsize=(8, 5), color=["#3182bd", "#9ecae1"])
    ax.set(title="Imágenes por clase y grupo", xlabel="Clase", ylabel="Cantidad")
    ax.legend(title="Grupo")
    plt.tight_layout()
    plt.savefig(out / "distribucion.png", dpi=160)
    print(counts.to_string())
    if df.empty:
        print("Aún no hay imágenes. Añade fotos a datos/entrenamiento y datos/prueba.")
    elif (counts == 0).any().any():
        print("Aviso: faltan imágenes en una o más clases/grupos.")
    else:
        print(f"Inventario guardado en {out / 'inventario.csv'}")
if __name__ == "__main__":
    main()
