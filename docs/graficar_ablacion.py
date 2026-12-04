"""Genera la figura de la ablación desde los CSV de resultados.

Uso: python docs/graficar_ablacion.py
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


BASE = Path(__file__).resolve().parent
RESUMEN = BASE / "resumen_ablacion_01dic.csv"
TTEST = BASE / "ttest_ablacion_01dic.csv"
SALIDA = BASE / "ablacion_calendario_meteo_01dic.png"


def main():
    with RESUMEN.open(encoding="utf-8") as f:
        valores = {r["configuracion"]: float(r["mae"]) for r in csv.DictReader(f)}
    with TTEST.open(encoding="utf-8") as f:
        contrastes = {r["modelo_b"]: r for r in csv.DictReader(f) if r["modelo_a"] == "completo"}
    orden = ["ninguna", "meteorologia", "calendario", "completo"]
    etiquetas = ["Solo historial", "+ meteorología", "+ calendario", "+ ambas"]
    colores = ["#8998a7", "#77a8bd", "#3e82a2", "#225674"]

    fig, ejes = plt.subplots(1, 2, figsize=(11.5, 4.5), gridspec_kw={"width_ratios": [1.1, 1]})
    ax = ejes[0]
    barras = ax.bar(etiquetas, [valores[k] for k in orden], color=colores)
    ax.set_ylabel("MAE (salidas por estación y hora)")
    ax.set_title("Error de las cuatro configuraciones")
    ax.set_ylim(0, max(valores.values()) * 1.17)
    ax.tick_params(axis="x", labelrotation=20)
    for barra, k in zip(barras, orden):
        ax.text(barra.get_x() + barra.get_width() / 2, barra.get_height() + .008,
                f"{valores[k]:.4f}".replace(".", ","), ha="center", fontsize=9)

    ax = ejes[1]
    otros = ["calendario", "meteorologia", "ninguna"]
    efectos = [-float(contrastes[k]["diferencia_a_menos_b"]) for k in otros]
    bajos = [-float(contrastes[k]["ic95_superior_sin_ajustar"]) for k in otros]
    altos = [-float(contrastes[k]["ic95_inferior_sin_ajustar"]) for k in otros]
    ax.errorbar(efectos, range(3), xerr=[[m - b for m, b in zip(efectos, bajos)],
                                      [a - m for m, a in zip(efectos, altos)]],
                fmt="o", color="#225674", ecolor="#7894a6", capsize=4)
    ax.axvline(0, color="#555", lw=1, ls="--")
    ax.set_yticks(range(3), ["Sin meteorología", "Sin calendario", "Sin ambas"])
    ax.invert_yaxis()
    ax.set_xlabel("Aumento de MAE frente a usar ambas")
    ax.set_title("Diferencia pareada por bloque (IC 95 % nominal)")
    ax.grid(axis="x", alpha=.2)
    fig.suptitle("Ablación de variables · RNA global · 60 estaciones · 29 bloques", fontsize=13)
    fig.text(.5, .01, "Meteorología observada en la hora objetivo. Los intervalos no ajustan comparaciones múltiples.",
             ha="center", fontsize=8, color="#555")
    fig.tight_layout(rect=(0, .04, 1, .95))
    fig.savefig(SALIDA, dpi=220)
    print(SALIDA)


if __name__ == "__main__":
    main()
