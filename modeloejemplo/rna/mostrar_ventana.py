"""Muestra un ejemplo real de las entradas y la respuesta de la RNA."""

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "src"))
from bicimadness.comun import datos as D  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--estacion", default="43", help="ID de la estación")
    parser.add_argument("--fecha", default="2022-01-15 18:00", help="Hora que se quiere predecir")
    args = parser.parse_args()
    objetivo = datetime.strptime(args.fecha, "%Y-%m-%d %H:%M")

    series, fechas, festivo = D.cargar(D.ruta_datos("sel60_filtrada"))
    if args.estacion not in series:
        parser.error(f"la estación {args.estacion} no pertenece a las 60 seleccionadas")
    try:
        t = fechas.index(objetivo)
    except ValueError:
        parser.error("la fecha no existe en el CSV horario")
    if t < 24:
        parser.error("faltan las 24 horas anteriores a la fecha indicada")

    cal = D.variables(list(D.VARIABLES), fechas[t - 24:t + 1], festivo[t - 24:t + 1], meteo="actual")
    historial = series[args.estacion][t - 24:t + 1]
    X, real = D.ventana(historial, cal, 24, np.array([24]))

    print(f"Estación {args.estacion} · hora objetivo: {objetivo:%Y-%m-%d %H:%M}")
    print("24 salidas anteriores (de la más antigua a la más reciente):")
    print("  " + ", ".join(str(int(n)) for n in X[0, :24]))
    dia = ("lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo")[objetivo.weekday()]
    print(f"Calendario objetivo: hora {objetivo.hour}, día {dia}, mes {objetivo.month}, "
          f"festivo {int(festivo[t])}")
    print(f"Meteorología observada objetivo: {cal[-1, -2]:g} °C; {cal[-1, -1]:g} mm")
    print(f"Entrada RNA: {X.shape[1]} variables (24 salidas + 46 de calendario y meteorología)")
    print(f"Respuesta real, usada solo para entrenar o evaluar: {int(real[0])} salidas")


if __name__ == "__main__":
    main()
