"""Entrena y guarda modelos con modo, ventana y semanas configurables.

Uso:
    python src/bicimadness/modelos_entrenados/entrenar.py
    python src/bicimadness/modelos_entrenados/entrenar.py rna --modo global --ventana 48 --semanas 26

El entrenamiento termina antes del primer bloque de prueba. La última semana
se reserva para validación. Cada configuración se guarda por separado.
"""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import joblib
import numpy as np
import sklearn
import torch
from numpy.lib.stride_tricks import sliding_window_view

from bicimadness.comun import datos as D
from bicimadness.gradient_boosting.entrenar import entrenar as entrenar_boosting
from bicimadness.lstm.entrenar import entrenar as entrenar_lstm
from bicimadness.rna.entrenar import entrenar as entrenar_rna

DESTINO = Path(__file__).resolve().parent
DATOS = "sel60_filtrada"
VENTANA = 24
SEMANAS = 52
ALGORITMOS = ("rna", "gradient_boosting", "lstm")


def modo_predeterminado(modelo):
    return "multivariante" if modelo == "lstm" else "global"


def validar_modo(modelo, modo):
    if modo == "multivariante" and modelo != "lstm":
        raise ValueError("el modo multivariante solo existe para LSTM")


def rutas_modelo(modelo, modo, ventana, semanas):
    """Los tres modelos originales conservan sus rutas; los nuevos no los pisan."""
    if modo == modo_predeterminado(modelo) and ventana == VENTANA and semanas == SEMANAS:
        return DESTINO / f"{modelo}.joblib", DESTINO / f"{modelo}.json"
    carpeta = DESTINO / modelo / f"{modo}_v{ventana}_s{semanas}"
    return carpeta / "modelo.joblib", carpeta / "config.json"


def preparar(semanas=SEMANAS):
    series, fechas, festivo = D.cargar(D.ruta_datos(DATOS))
    inicio_test = D.bloques(len(fechas))[0][1]
    indices = np.arange(inicio_test - semanas * 168, inicio_test)
    cal = D.variables(list(D.VARIABLES), fechas, festivo, meteo="actual")
    return series, fechas, cal, indices


def matriz_global(series, cal, indices, ventana=VENTANA):
    """Misma disposición por estación que usa la evaluación de RNA y Boosting."""
    columnas = ventana + cal.shape[1]
    X = np.empty((len(series) * len(indices), columnas), dtype=np.float32)
    y = np.empty(len(X), dtype=np.float32)
    for i, serie in enumerate(series.values()):
        filas = slice(i * len(indices), (i + 1) * len(indices))
        X[filas], y[filas] = D.ventana(serie, cal, ventana, indices)
    return X, y


def matriz_lstm(series, cal, indices, ventana=VENTANA):
    """Misma disposición hora × estación que usa la LSTM multivariante."""
    y = np.stack(list(series.values()), axis=1)
    historial = sliding_window_view(y, ventana, axis=0)[indices - ventana]
    X = np.hstack([historial.transpose(0, 2, 1).reshape(len(indices), -1), cal[indices]])
    return X.astype(np.float32), y[indices]


def parametros(modelo, modo, ventana, semanas):
    comunes = dict(modo=modo, ventana=ventana, semanas=semanas, validacion_h=168, semilla=0)
    if modelo == "rna":
        return SimpleNamespace(**comunes, ocultas=[64, 32] if modo == "global" else [32, 16],
                               iteraciones=200 if modo == "global" else 500, perdida="squared_error")
    if modelo == "gradient_boosting":
        return SimpleNamespace(**comunes, perdida="squared_error", iteraciones=300,
                               tasa=0.1, profundidad=None)
    return SimpleNamespace(**comunes, oculta=64, capas=1, dropout=0.1, epocas=30,
                           paciencia=5, lote=256, lr=1e-3, weight_decay=1e-5)


def guardar(modelo, modo, ventana, semanas, series, fechas, indices, X, y):
    entrenadores = {"rna": entrenar_rna, "gradient_boosting": entrenar_boosting,
                   "lstm": entrenar_lstm}
    ajuste = parametros(modelo, modo, ventana, semanas)
    if modo == "estacion":
        n = len(indices)
        muestras = {e: X[i * n:i * n + 2].copy() for i, e in enumerate(series)}
        estimador = {e: entrenadores[modelo](X[i * n:(i + 1) * n], y[i * n:(i + 1) * n], ajuste)
                     for i, e in enumerate(series)}
        predicciones = {e: m.predict(muestras[e]) for e, m in estimador.items()}
    else:
        muestra = X[-2:].copy()
        estimador = entrenadores[modelo](X, y, ajuste)
        predicciones = estimador.predict(muestra)
    if not all(np.isfinite(p).all() for p in (predicciones.values() if modo == "estacion" else [predicciones])):
        raise ValueError(f"{modelo}: predicciones no finitas")
    ruta, config = rutas_modelo(modelo, modo, ventana, semanas)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(estimador, ruta, compress=3)
    recuperado = joblib.load(ruta)
    if modo == "estacion":
        for e, m in recuperado.items():
            np.testing.assert_allclose(m.predict(muestras[e]), predicciones[e], rtol=1e-5, atol=1e-5)
    else:
        np.testing.assert_allclose(recuperado.predict(muestra), predicciones, rtol=1e-5, atol=1e-5)
    info = {
        "algoritmo": modelo,
        "datos": DATOS,
        "modo": ajuste.modo,
        "ventana_horas": ventana,
        "semanas_entrenamiento": semanas,
        "inicio_entrenamiento": fechas[indices[0]].isoformat(timespec="minutes"),
        "fin_entrenamiento_exclusivo": fechas[indices[-1] + 1].isoformat(timespec="minutes"),
        "inicio_validacion": fechas[indices[-168]].isoformat(timespec="minutes"),
        "n_estaciones": len(series),
        "estaciones": list(series),
        "meteorologia": "observada en la hora objetivo",
        "variables": list(D.VARIABLES),
        "parametros": vars(ajuste),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "pytorch": torch.__version__,
        "archivo": ruta.name,
    }
    config.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{modelo}: {ruta.relative_to(DESTINO)} ({ruta.stat().st_size / 1024**2:.1f} MiB), "
          f"{info['inicio_entrenamiento']} a {info['fin_entrenamiento_exclusivo']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("modelo", nargs="?", choices=[*ALGORITMOS, "todos"],
                        default="todos", help="modelo a regenerar; por defecto los tres")
    parser.add_argument("--modo", choices=["global", "estacion", "multivariante"],
                        help="por defecto global para RNA y Boosting, multivariante para LSTM")
    parser.add_argument("--ventana", type=int, default=VENTANA, help="horas de historial (1-168)")
    parser.add_argument("--semanas", type=int, default=SEMANAS,
                        help="semanas de entrenamiento, incluida una de validación (2-52)")
    args = parser.parse_args()
    if not 1 <= args.ventana <= D.MAX_VENTANA:
        parser.error(f"--ventana debe estar entre 1 y {D.MAX_VENTANA}")
    if not 2 <= args.semanas <= D.MAX_SEMANAS:
        parser.error(f"--semanas debe estar entre 2 y {D.MAX_SEMANAS}")
    elegidos = list(ALGORITMOS) if args.modelo == "todos" else [args.modelo]
    for modelo in elegidos:
        try:
            validar_modo(modelo, args.modo or modo_predeterminado(modelo))
        except ValueError as exc:
            parser.error(str(exc))
    series, fechas, cal, indices = preparar(args.semanas)
    for modelo in elegidos:
        modo = args.modo or modo_predeterminado(modelo)
        if modelo == "lstm" and modo == "multivariante":
            X, y = matriz_lstm(series, cal, indices, args.ventana)
        else:
            X, y = matriz_global(series, cal, indices, args.ventana)
        guardar(modelo, modo, args.ventana, args.semanas, series, fechas, indices, X, y)
        del X, y


if __name__ == "__main__":
    main()
