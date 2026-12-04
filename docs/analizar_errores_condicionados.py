"""Resume errores de las tres ejecuciones principales del estudio de ventanas.

Uso: python docs/analizar_errores_condicionados.py /ruta/a/results
"""
import argparse
import csv
import gzip
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
METEO = ROOT / "data/raw/meteo_horario.csv"
SALIDA = ROOT / "docs/resultados_errores_condicionados_30nov.csv"
MODELOS = ("rna", "gradient_boosting", "lstm")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("resultados", type=Path, help="carpeta results que contiene estudio_ventanas_26nov")
    args = p.parse_args()
    base = args.resultados / "estudio_ventanas_26nov"
    with METEO.open(encoding="utf-8") as f:
        lluvia = {r["fecha_hora"]: float(r["precipitacion"]) > 0 for r in csv.DictReader(f)}
    # [n, suma real, suma predicha, suma |error|, suma error cuadrático]
    acum = defaultdict(lambda: [0, 0.0, 0.0, 0.0, 0.0])
    claves = {}
    for modelo in MODELOS:
        carpeta = base / modelo / "semanas_52"
        with (carpeta / "resumen.csv").open(encoding="utf-8") as f:
            resumen = next(csv.DictReader(f))
        if (resumen["datos"], resumen["ventana"], resumen["semanas"], resumen["n_bloques"]) != (
                "salidas_por_hora_sel60_filtrada.csv", "24", "52", "29"):
            raise ValueError(f"Configuración inesperada: {carpeta}")
        with gzip.open(carpeta / "predicciones.csv.gz", "rt", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                fecha = r["fecha_hora"]
                clave = (fecha, r["id_estacion"], r["bloque"])
                real = float(r["real"])
                if modelo == MODELOS[0]:
                    claves[clave] = real
                elif claves.get(clave) != real:
                    raise ValueError(f"Predicción no alineada: {modelo}, {clave}")
                pred = float(r["prediccion"])
                hora = int(fecha[11:13])
                categorias = (("global", "todas"),
                              ("lluvia", "lluvia" if lluvia[fecha] else "seco"),
                              ("hora", f"{hora:02d}"),
                              ("franja", "punta_18_20" if 18 <= hora <= 20 else
                               "noche_03_05" if 3 <= hora <= 5 else "otras"),
                              ("salidas_reales", "0" if real == 0 else "1-2" if real <= 2 else "3+"))
                for factor, categoria in categorias:
                    c = acum[modelo, factor, categoria]
                    c[0] += 1
                    c[1] += real
                    c[2] += pred
                    c[3] += abs(pred - real)
                    c[4] += (pred - real) ** 2
        print(f"{modelo}: {acum[modelo, 'global', 'todas'][0]} predicciones")
    with SALIDA.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(("modelo", "factor", "categoria", "n_predicciones", "real_medio", "predicho_medio",
                    "sesgo_predicho_menos_real", "mae", "rmse_agrupado"))
        for (modelo, factor, categoria), (n, real, pred, error, cuadrado) in sorted(acum.items()):
            w.writerow((modelo, factor, categoria, n, round(real / n, 4), round(pred / n, 4),
                        round((pred - real) / n, 4), round(error / n, 4), round((cuadrado / n) ** .5, 4)))
    print(f"Guardado: {SALIDA}")


if __name__ == "__main__":
    main()
