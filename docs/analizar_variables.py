"""Descriptivos reproducibles de la selección filtrada del 27 de noviembre.

Ejecutar desde la raíz: python docs/analizar_variables.py
Los contrastes son asociaciones observacionales, no efectos causales ni ablaciones.
"""
import csv
from collections import defaultdict
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATOS = ROOT / "data/processed/salidas_por_hora_sel60_filtrada.csv"
ESTACIONES = ROOT / "data/processed/estaciones_seleccionadas_filtradas.csv"
METEO = ROOT / "data/raw/meteo_horario.csv"
SALIDA = ROOT / "docs/resultados_variables_30nov.csv"


def main():
    with ESTACIONES.open(encoding="utf-8") as f:
        grupos = {r["id_estacion"]: r["grupo"] for r in csv.DictReader(f)}
    with METEO.open(encoding="utf-8") as f:
        meteo = {r["fecha_hora"]: (float(r["temperatura"]), float(r["precipitacion"]))
                 for r in csv.DictReader(f)}

    # Una observación es una hora. Se guardan las 60 salidas agregadas y las de cada grupo.
    horas = defaultdict(lambda: defaultdict(int))
    with DATOS.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            h = r["fecha_hora"]
            y = int(r["salidas"])
            horas[h]["todas"] += y
            horas[h][grupos[r["id_estacion"]]] += y
            horas[h]["n"] += 1
            horas[h]["festivo"] = int(r["festivo"])
    if any(v["n"] != 60 for v in horas.values()):
        raise ValueError("Cada hora debe contener exactamente 60 estaciones")
    if set(horas) - set(meteo):
        raise ValueError("Hay horas sin meteorología")

    acum = defaultdict(lambda: [0.0, 0])
    # Comparación lluvia/seco dentro de estratos mes × hora × tipo de día.
    estratos = defaultdict(lambda: [0.0, 0, 0.0, 0])
    for h, salidas in horas.items():
        fecha = datetime.strptime(h, "%Y-%m-%d %H:%M")
        temp, lluvia = meteo[h]
        festivo = fecha.weekday() < 5 and bool(salidas["festivo"])
        tipo_dia = "festivo_laborable" if festivo else ("fin_semana" if fecha.weekday() >= 5 else "laborable")
        rango_temp = ("<5" if temp < 5 else "5-10" if temp < 10 else "10-15" if temp < 15
                      else "15-20" if temp < 20 else "20-25" if temp < 25 else ">=25")
        llueve = lluvia > 0
        for grupo in ["todas", "demanda_alta", "demanda_baja", "centrica", "afueras", "facil", "dificil"]:
            divisor = 60 if grupo == "todas" else 10
            valor = salidas[grupo] / divisor
            for factor, categoria in (("hora", f"{fecha.hour:02}"), ("tipo_dia", tipo_dia),
                                      ("lluvia", "lluvia" if llueve else "seco"),
                                      ("temperatura", rango_temp), ("mes", f"{fecha.month:02}")):
                celda = acum[(grupo, factor, categoria)]
                celda[0] += valor
                celda[1] += 1
            if tipo_dia != "festivo_laborable":
                celda = estratos[(grupo, fecha.month, fecha.hour, tipo_dia)]
                i = 0 if llueve else 2
                celda[i] += valor
                celda[i + 1] += 1

    with SALIDA.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(("grupo", "factor", "categoria", "n_horas", "salidas_medias_estacion_hora"))
        for (grupo, factor, categoria), (suma, n) in sorted(acum.items()):
            w.writerow((grupo, factor, categoria, n, round(suma / n, 4)))
        for grupo in ["todas", "demanda_alta", "demanda_baja", "centrica", "afueras", "facil", "dificil"]:
            pares = [v for (g, _, _, _), v in estratos.items() if g == grupo and v[1] >= 3 and v[3] >= 3]
            n = sum(v[1] for v in pares)
            # Ambas medias usan idéntico peso, proporcional al número de horas lluviosas del estrato.
            lluvia = sum(v[0] for v in pares) / n if n else float("nan")
            seco = sum(v[2] / v[3] * v[1] for v in pares) / n if n else float("nan")
            w.writerow((grupo, "lluvia_ajustada", "lluvia", n, round(lluvia, 4)))
            w.writerow((grupo, "lluvia_ajustada", "seco", n, round(seco, 4)))
    print(f"{len(horas)} horas × 60 estaciones; resultados: {SALIDA}")


if __name__ == "__main__":
    main()
