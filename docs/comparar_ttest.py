"""T-test pareado sobre MAE medio de cada bloque temporal (29 pares).

Uso:
  python docs/comparar_ttest.py --salida docs/ttest.csv A=/ruta/run1 B=/ruta/run2

El ajuste Holm cubre todas las comparaciones de una invocación. Los bloques
adyacentes comparten parte de sus entrenamientos: los p-valores son exploratorios.
"""
import argparse
import csv
import itertools
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats


def cargar(nombre, ruta):
    with (ruta / "resumen.csv").open(encoding="utf-8") as f:
        resumen = next(csv.DictReader(f))
    filas = {}
    with (ruta / "resultados_folds.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            clave = (r["bloque"], r["inicio_test"], r["id_estacion"])
            if clave in filas:
                raise ValueError(f"Par duplicado en {ruta}: {clave}")
            filas[clave] = (float(r["mae"]), float(r["mae_referencia"]), float(r["salidas_hora"]))
    if len(filas) != int(resumen["n_estaciones"]) * int(resumen["n_bloques"]):
        raise ValueError(f"Número de pares incorrecto en {ruta}")
    return nombre, resumen, filas


def por_bloque(filas, indice):
    valores = defaultdict(list)
    for (bloque, _, _), v in filas.items():
        valores[int(bloque)].append(v[indice])
    return {k: float(np.mean(v)) for k, v in valores.items()}


def holm(p_valores):
    n = len(p_valores)
    ajustados = [0.0] * n
    anterior = 0.0
    for orden, i in enumerate(sorted(range(n), key=lambda j: p_valores[j])):
        anterior = max(anterior, min(1.0, (n - orden) * p_valores[i]))
        ajustados[i] = anterior
    return ajustados


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--salida", required=True, type=Path)
    p.add_argument("--referencia", action="store_true", help="añade la referencia de ayer del primer run")
    p.add_argument("runs", nargs="+", help="NOMBRE=CARPETA_DE_EJECUCION")
    args = p.parse_args()
    ejecuciones = []
    for item in args.runs:
        if "=" not in item:
            p.error(f"se esperaba NOMBRE=RUTA: {item}")
        nombre, ruta = item.split("=", 1)
        ejecuciones.append(cargar(nombre, Path(ruta)))
    if len(ejecuciones) < 2 or len({e[0] for e in ejecuciones}) != len(ejecuciones):
        p.error("se necesitan al menos dos nombres de ejecución diferentes")
    primero = ejecuciones[0]
    fijo = ("datos", "ventana", "semanas", "n_estaciones", "n_bloques")
    for nombre, resumen, filas in ejecuciones[1:]:
        if any(resumen[k] != primero[1][k] for k in fijo):
            raise ValueError(f"Configuraciones de test incompatibles: {nombre}")
        if set(filas) != set(primero[2]):
            raise ValueError(f"Pares estación-bloque diferentes: {nombre}")
        if any(abs(filas[k][2] - primero[2][k][2]) > 1e-4 for k in filas):
            raise ValueError(f"Valores reales distintos: {nombre}")
    medias = {nombre: por_bloque(filas, 0) for nombre, _, filas in ejecuciones}
    if args.referencia:
        medias["referencia_ayer"] = por_bloque(primero[2], 1)
    bloques = sorted(next(iter(medias.values())))
    if any(sorted(m) != bloques for m in medias.values()):
        raise ValueError("Los bloques no coinciden")
    comparaciones = []
    for a, b in itertools.combinations(medias, 2):
        va = np.array([medias[a][k] for k in bloques])
        vb = np.array([medias[b][k] for k in bloques])
        diferencia = va - vb
        t, p_valor = stats.ttest_rel(va, vb)
        error = stats.sem(diferencia)
        ci = stats.t.interval(.95, len(diferencia) - 1, loc=float(diferencia.mean()), scale=error)
        comparaciones.append([a, b, len(bloques), int(np.count_nonzero(diferencia < 0)),
                              va.mean(), vb.mean(), diferencia.mean(), ci[0], ci[1], t, p_valor])
    ajustados = holm([fila[-1] for fila in comparaciones])
    args.salida.parent.mkdir(parents=True, exist_ok=True)
    with args.salida.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(("modelo_a", "modelo_b", "n_bloques", "bloques_a_mejor", "mae_a", "mae_b", "diferencia_a_menos_b",
                    "ic95_inferior_sin_ajustar", "ic95_superior_sin_ajustar", "t", "p", "p_holm",
                    "significativo_exploratorio_0_05"))
        for fila, ajustado in zip(comparaciones, ajustados):
            a, b, n, mejores, *numeros = fila
            w.writerow((a, b, n, mejores, *(f"{v:.8g}" for v in numeros), f"{ajustado:.8g}",
                        "sí" if ajustado < .05 else "no"))
    print(f"{len(comparaciones)} comparaciones, {len(bloques)} bloques: {args.salida}")


if __name__ == "__main__":
    main()
