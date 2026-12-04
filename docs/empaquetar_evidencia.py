"""Empaqueta las ejecuciones auditables del t-test y la ablación.

Uso: python docs/empaquetar_evidencia.py /ruta/a/results
"""
import argparse
import csv
import hashlib
import platform
import zipfile
from pathlib import Path

import numpy
import scipy
import sklearn


ROOT = Path(__file__).resolve().parents[1]
SALIDA = ROOT / "entrega/evidencia_ttest_ablacion_01dic.zip"
ARCHIVOS_RUN = ("config.json", "resumen.csv", "resultados_folds.csv", "predicciones.csv.gz",
                "error_por_hora.csv", "error_por_estacion.csv", "errores_por_grupo.csv", "tiempos.csv")
ARCHIVOS_DOC = ("analisis_ttest_y_ablacion_01dic.md", "ttest_modelos_01dic.csv",
                "ttest_ablacion_01dic.csv", "resumen_ablacion_01dic.csv",
                "ablacion_calendario_meteo_01dic.png", "comparar_ttest.py",
                "graficar_ablacion.py", "empaquetar_evidencia.py")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("resultados_originales", type=Path, help="carpeta results de Downloads")
    args = p.parse_args()
    originales = args.resultados_originales / "estudio_ventanas_26nov"
    runs = {
        "modelos_26nov/rna": originales / "rna/semanas_52",
        "modelos_26nov/boosting": originales / "gradient_boosting/semanas_52",
        "modelos_26nov/lstm": originales / "lstm/semanas_52",
    }
    with (ROOT / "docs/resumen_ablacion_01dic.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            runs[f"ablacion_01dic/{r['configuracion']}"] = ROOT / r["ruta_ejecucion"]

    hashes = []
    SALIDA.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(SALIDA, "w") as z:
        for etiqueta, carpeta in runs.items():
            for nombre in ARCHIVOS_RUN:
                fichero = carpeta / nombre
                if not fichero.is_file():
                    raise FileNotFoundError(fichero)
                destino = f"resultados/{etiqueta}/{nombre}"
                z.write(fichero, destino, compress_type=zipfile.ZIP_STORED if nombre.endswith(".gz")
                        else zipfile.ZIP_DEFLATED)
                hashes.append((destino, hashlib.sha256(fichero.read_bytes()).hexdigest()))
        for nombre in ARCHIVOS_DOC:
            z.write(ROOT / "docs" / nombre, "docs/" + nombre)
        notas = ("Evidencia de comparaciones de modelos (26 nov) y ablación de RNA (1 dic).\n"
                 "Los tres modelos del 26 nov forman una comparación independiente.\n"
                 "Las cuatro variantes de ablación del 1 dic se comparan solo entre sí.\n"
                 f"Entorno de ablación: Python {platform.python_version()}, scikit-learn {sklearn.__version__}, "
                 f"NumPy {numpy.__version__}, SciPy {scipy.__version__}.\n"
                 "Los datos procesados y el código principal del proyecto se entregan por separado.\n")
        z.writestr("LEEME.txt", notas)
        z.writestr("SHA256.txt", "".join(f"{h}  {ruta}\n" for ruta, h in hashes))
    print(f"{len(runs)} ejecuciones; {SALIDA} ({SALIDA.stat().st_size / 1024**2:.1f} MiB)")


if __name__ == "__main__":
    main()
