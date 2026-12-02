"""Consulta una hora histórica con una configuración guardada.

Uso: python src/bicimadness/modelos_entrenados/consultar.py rna '2022-01-15 18:00' --ventana 48 --semanas 26
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import joblib
import numpy as np

from bicimadness.comun import datos as D
from bicimadness.modelos_entrenados.entrenar import (
    DATOS, SEMANAS, VENTANA, matriz_global, matriz_lstm,
    modo_predeterminado, rutas_modelo, validar_modo,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("modelo", choices=["rna", "gradient_boosting", "lstm"])
    parser.add_argument("fecha", help="hora histórica: AAAA-MM-DD HH:00")
    parser.add_argument("--modo", choices=["global", "estacion", "multivariante"])
    parser.add_argument("--ventana", type=int, default=VENTANA)
    parser.add_argument("--semanas", type=int, default=SEMANAS)
    args = parser.parse_args()
    modo = args.modo or modo_predeterminado(args.modelo)
    try:
        validar_modo(args.modelo, modo)
    except ValueError as exc:
        parser.error(str(exc))
    if not 1 <= args.ventana <= D.MAX_VENTANA:
        parser.error(f"--ventana debe estar entre 1 y {D.MAX_VENTANA}")
    if not 2 <= args.semanas <= D.MAX_SEMANAS:
        parser.error(f"--semanas debe estar entre 2 y {D.MAX_SEMANAS}")
    ruta, config = rutas_modelo(args.modelo, modo, args.ventana, args.semanas)
    if not ruta.exists() or not config.exists():
        parser.error(f"falta el modelo {ruta}; ejecuta entrenar.py {args.modelo} "
                     f"--modo {modo} --ventana {args.ventana} --semanas {args.semanas}")
    info = json.loads(config.read_text(encoding="utf-8"))
    series, fechas, festivo = D.cargar(D.ruta_datos(DATOS))
    if list(series) != info["estaciones"]:
        parser.error("el orden de las estaciones no coincide con el del modelo guardado")
    try:
        fecha = datetime.strptime(args.fecha, "%Y-%m-%d %H:%M")
        i = fechas.index(fecha)
    except ValueError:
        parser.error("la fecha debe existir en los datos y tener el formato AAAA-MM-DD HH:00")
    if fecha < datetime.fromisoformat(info["fin_entrenamiento_exclusivo"]):
        parser.error("la fecha debe ser posterior al entrenamiento")
    if i < args.ventana:
        parser.error("no hay suficientes horas anteriores para esta ventana")
    cal = D.variables(list(D.VARIABLES), fechas, festivo, meteo="actual")
    indices = np.array([i])
    X, _ = (matriz_lstm(series, cal, indices, args.ventana)
            if args.modelo == "lstm" and modo == "multivariante"
            else matriz_global(series, cal, indices, args.ventana))
    modelo = joblib.load(ruta)
    if modo == "estacion":
        pred = [modelo[estacion].predict(X[j:j + 1])[0]
                for j, estacion in enumerate(series)]
    else:
        pred = modelo.predict(X)
    pred = np.clip(np.asarray(pred).reshape(-1), 0, None)
    if len(pred) != len(series):
        parser.error("el modelo no ha devuelto una predicción por estación")
    reales = np.array([serie[i] for serie in series.values()])
    errores = np.abs(pred - reales)
    mae = float(np.mean(errores))
    rmse = float(np.sqrt(np.mean((pred - reales) ** 2)))

    informes = D.PROYECTO / "results" / "consultas" / args.modelo / f"{modo}_v{args.ventana}_s{args.semanas}"
    informes.mkdir(parents=True, exist_ok=True)
    momento = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    informe = informes / f"{fecha:%Y%m%d_%H%M}_{momento}.md"
    lineas = [
        f"# Consulta del {fecha:%Y-%m-%d %H:%M}", "",
        f"Modelo: {args.modelo}",
        f"Configuración: modo {modo}, ventana {args.ventana} horas, entrenamiento {args.semanas} semanas",
        f"Estaciones: {len(series)}", "",
        f"MAE: {mae:.3f} salidas por estación", f"RMSE: {rmse:.3f} salidas por estación", "",
        "| Estación | Predicción | Real | Error absoluto |",
        "|---|---:|---:|---:|",
    ]
    for estacion, valor, real, error in zip(series, pred, reales, errores):
        lineas.append(f"| {estacion} | {valor:.3f} | {int(real)} | {error:.3f} |")
    informe.write_text("\n".join(lineas) + "\n", encoding="utf-8")

    print("id_estacion,prediccion,real")
    for estacion, valor in zip(series, pred):
        print(f"{estacion},{valor:.3f},{int(series[estacion][i])}")
    print(f"Informe guardado en {informe}", file=sys.stderr)


if __name__ == "__main__":
    main()
