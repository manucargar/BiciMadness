"""Elige directamente las 60 estaciones de la práctica final (6 grupos x 10).

Pasos:
  1. Candidatas: estaciones con al menos 30 salidas en cada uno de los 26 meses.
  2. Filtro de actividad: se descartan las que tienen dos semanas completas consecutivas por debajo
     del 10 % de su mediana semanal (cierres largos). La semana de Filomena (4-10 enero 2021) y las
     semanas parciales no cuentan.
  3. Con las candidatas que pasan el filtro se forman los seis grupos, en este orden y sin repetir
     estación:
       demanda_alta   las 10 con más salidas
       demanda_baja   las 10 con menos salidas
       centrica       la más cercana (a menos de 500 m) a cada uno de 10 lugares emblemáticos
       afueras        las 10 más lejos de la Puerta del Sol, separadas >= 1 km entre sí
       facil/dificil  las 10 con mayor y menor R² en la primera ronda (una RNA por estación,
                      results/primera_ronda/error_por_estacion.csv)

La primera ronda se reutiliza si existe; si falta se entrena automáticamente.
Uso: python src/bicimadness/preprocesamiento/select_stations_filtered.py [--jobs 1] [--repetir]
"""
import argparse
import csv
import gzip
import math
import statistics
import sys
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

PROYECTO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROYECTO / "src"))
from bicimadness.comun import datos as D
from bicimadness.comun.experimento import escalar_en_sitio

import numpy as np
from joblib import Parallel, delayed
from sklearn.metrics import r2_score
from sklearn.neural_network import MLPRegressor


CACHE = PROYECTO / "data" / "cache"
POR_GRUPO = 10
MIN_SALIDAS_MES = 30
SEPARACION_AFUERAS_KM = 1.0
RADIO_EMBLEMATICO_KM = 0.5
SOL = (40.41694, -3.70361)  # km 0, Puerta del Sol
# lugares emblemáticos (lat, lon); los dos últimos son de reserva por si alguno no tiene estación libre cerca
EMBLEMATICOS = {
    "Puerta del Sol": (40.41694, -3.70361),
    "Plaza Mayor": (40.41552, -3.70742),
    "Plaza de España": (40.42330, -3.71220),
    "Callao / Gran Vía": (40.41994, -3.70598),
    "Palacio Real / Ópera": (40.41799, -3.71432),
    "Cibeles": (40.41930, -3.69300),
    "Puerta de Alcalá / Retiro": (40.41999, -3.68877),
    "Museo del Prado": (40.41378, -3.69214),
    "Atocha": (40.40650, -3.68990),
    "Plaza de Colón": (40.42530, -3.69040),
    "Templo de Debod": (40.42400, -3.71780),
    "Plaza de Santa Ana": (40.41460, -3.70060),
}
MUESTRA = PROYECTO / "data" / "cache" / "salidas_por_hora_primera_ronda.csv"
PRIMERA_RONDA = PROYECTO / "results" / "primera_ronda"

SALIDA_EST = PROYECTO / "data" / "processed" / "estaciones_seleccionadas_filtradas.csv"
SALIDA_HORAS = PROYECTO / "data" / "processed" / "salidas_por_hora_sel60_filtrada.csv"
FILOMENA = datetime(2021, 1, 4)
UMBRAL = 0.10
GRUPOS = ("demanda_alta", "demanda_baja", "centrica", "afueras", "facil", "dificil")
CAMPOS = ("id_estacion", "nombre", "grupo", "motivo", "salidas_totales",
          "media_salidas_hora", "dist_sol_km", "lat", "lon", "r2_primera_ronda")


def km(a, b):
    """Distancia en km entre dos puntos (lat, lon) (fórmula del haversine)."""
    (la1, lo1), (la2, lo2) = (map(math.radians, p) for p in (a, b))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371 * math.asin(math.sqrt(h))


def cargar_estaciones():
    with open(CACHE / "estaciones_todas.csv", encoding="utf-8") as f:
        filas = list(csv.DictReader(f))
    meses = [k for k in filas[0] if k[:2] == "20"]
    est = {}
    for r in filas:
        if r["lat"] and all(int(r[m]) >= MIN_SALIDAS_MES for m in meses):
            pos = (float(r["lat"]), float(r["lon"]))
            est[r["id_estacion"]] = {"id_estacion": r["id_estacion"], "nombre": r["nombre"], "lat": pos[0], "lon": pos[1],
                                     "salidas_totales": int(r["salidas_totales"]), "dist_sol_km": km(pos, SOL)}
    print(f"{len(filas)} estaciones en los datos, {len(est)} candidatas (>= {MIN_SALIDAS_MES} salidas en los {len(meses)} meses)")
    return est


def cargar_conteo():
    conteo = defaultdict(dict)  # estación -> {hora 'YYYY-MM-DDTHH': salidas}
    with gzip.open(CACHE / "salidas_todas.csv.gz", "rt", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            conteo[r["id_estacion"]][r["fecha_hora"]] = int(r["salidas"])
    horas = sorted({h for c in conteo.values() for h in c})
    return conteo, *(datetime.strptime(h, "%Y-%m-%dT%H") for h in (horas[0], horas[-1]))


def escribir_salidas(fichero, ids, conteo, inicio, fin):
    """Escribe todas las horas y estaciones, también las de cero salidas."""
    calendario = PROYECTO / "data" / "raw" / "calendario_laboral.csv"
    with open(calendario, encoding="utf-8-sig") as f:
        tipo_dia = {datetime.strptime(r[0], "%d/%m/%Y").date(): r[2].strip().lower()
                    for r in csv.reader(f, delimiter=";") if r and r[0][:1].isdigit()}
    fichero.parent.mkdir(parents=True, exist_ok=True)
    with open(fichero, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["fecha_hora", "id_estacion", "dia_semana", "mes", "festivo", "salidas"])
        t = inicio
        while t <= fin:
            clave = t.strftime("%Y-%m-%dT%H")
            for e in ids:
                w.writerow([t.strftime("%Y-%m-%d %H:00"), e, t.isoweekday(), t.month,
                            int(tipo_dia[t.date()] == "festivo"), conteo[e].get(clave, 0)])
            t += timedelta(hours=1)




def semanas_completas(inicio, fin):
    """Lunes de las semanas enteras presentes en la serie, salvo Filomena."""
    lunes = datetime(inicio.year, inicio.month, inicio.day) - timedelta(days=inicio.weekday())
    if lunes < inicio:
        lunes += timedelta(days=7)
    while lunes + timedelta(days=7) <= fin + timedelta(hours=1):
        if lunes != FILOMENA:
            yield lunes
        lunes += timedelta(days=7)


def estaciones_activas(estaciones, conteo, inicio, fin):
    """-> (ids que pasan el filtro, {id descartado: (mediana, parejas de semanas bajas)}, nº de semanas)."""
    lunes = list(semanas_completas(inicio, fin))
    if not lunes:
        raise ValueError("no hay semanas completas para calcular el filtro")
    activos = set()
    incidencias = {}
    for id_estacion in estaciones:
        totales = defaultdict(int)
        for hora, salidas in conteo[id_estacion].items():
            fecha = datetime.fromisoformat(hora)
            semana = datetime(fecha.year, fecha.month, fecha.day) - timedelta(days=fecha.weekday())
            totales[semana] += salidas
        valores = [totales[semana] for semana in lunes]  # las semanas sin viajes valen 0
        mediana = statistics.median(valores)
        bajas = [n < UMBRAL * mediana for n in valores]
        parejas = [(lunes[i], lunes[i + 1]) for i in range(len(lunes) - 1)
                   if lunes[i + 1] - lunes[i] == timedelta(days=7) and bajas[i] and bajas[i + 1]]
        if parejas:
            incidencias[id_estacion] = (mediana, parejas)
        else:
            activos.add(id_estacion)
    return activos, incidencias, len(lunes)


def evaluar_dificultad(y, cal, bloques):
    """R² de la RNA original de selección, antes del 1 de agosto de 2022.

    Esta ronda conserva su validación aleatoria original (early_stopping).
    Los experimentos finales usan validación cronológica; no se mezclan ambos ajustes.
    """
    puntuaciones = []
    for _, inicio in bloques:
        tr = np.arange(inicio - 52 * 168, inicio)
        te = np.arange(inicio, inicio + D.TEST_H)
        X, objetivo = D.ventana(y, cal, 24, tr)
        Xt, real = D.ventana(y, cal, 24, te)
        X = X.astype(np.float32)
        media, desv = escalar_en_sitio(X)
        red = MLPRegressor(hidden_layer_sizes=(32, 16), early_stopping=True,
                           max_iter=500, random_state=0).fit(X, objetivo)
        pred = np.clip(red.predict((Xt.astype(np.float32) - media) / desv), 0, None)
        puntuaciones.append(r2_score(real, pred))
    return round(float(np.mean(puntuaciones)), 4)


def primera_ronda(candidatas, conteo, inicio, fin, jobs=1, repetir=False):
    """Calcula o reutiliza la dificultad, con las mismas candidatas que en el estudio original."""
    ruta = PRIMERA_RONDA / "error_por_estacion.csv"
    if repetir or not ruta.exists():
        primeras = seleccionar_demanda_ubicacion(candidatas)
        ids = sorted((e for e in candidatas if e not in primeras), key=int)
        escribir_salidas(MUESTRA, ids, conteo, inicio, fin)
        series, fechas, festivo = D.cargar(MUESTRA)
        cal = D.variables(list(D.VARIABLES), fechas, festivo, meteo="actual")
        bloques = [(k, t) for k, t in D.bloques(len(fechas)) if fechas[t] < D.CORTE_GRUPOS]
        print(f"Primera ronda: {len(ids)} estaciones, {len(bloques)} bloques; puede tardar varios minutos.", flush=True)
        valores = Parallel(n_jobs=jobs)(delayed(evaluar_dificultad)(series[e], cal, bloques) for e in ids)
        ruta.parent.mkdir(parents=True, exist_ok=True)
        with open(ruta, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["id_estacion", "r2"])
            w.writerows(zip(ids, valores))
    with open(ruta, newline="", encoding="utf-8") as f:
        return {r["id_estacion"]: float(r["r2"]) for r in csv.DictReader(f)}


def seleccionar_demanda_ubicacion(est):
    """Forma los cuatro primeros grupos de diez, sin repetir estaciones."""
    elegidas = {}
    libres = lambda: [e for e in est if e not in elegidas]
    pos = lambda e: (est[e]["lat"], est[e]["lon"])

    # 1-2. Demanda
    for e in sorted(libres(), key=lambda e: -est[e]["salidas_totales"])[:POR_GRUPO]:
        elegidas[e] = ("demanda_alta", f"{est[e]['salidas_totales']} salidas")
    for e in sorted(libres(), key=lambda e: est[e]["salidas_totales"])[:POR_GRUPO]:
        elegidas[e] = ("demanda_baja", f"{est[e]['salidas_totales']} salidas")

    # 3. Céntricas: la estación libre más cercana a cada lugar emblemático
    n = 0
    for lugar, sitio in EMBLEMATICOS.items():
        if n == POR_GRUPO:
            break
        e = min(libres(), key=lambda e: km(sitio, pos(e)))
        d = km(sitio, pos(e))
        if d <= RADIO_EMBLEMATICO_KM:
            elegidas[e] = ("centrica", f"{lugar} ({d * 1000:.0f} m)")
            n += 1

    # 4. Afueras: las más lejos de Sol, separadas entre sí para no coger 10 del mismo barrio
    afueras = []
    for e in sorted(libres(), key=lambda e: -est[e]["dist_sol_km"]):
        if all(km(pos(e), pos(o)) >= SEPARACION_AFUERAS_KM for o in afueras):
            afueras.append(e)
            elegidas[e] = ("afueras", f"{est[e]['dist_sol_km']:.1f} km de Sol")
        if len(afueras) == POR_GRUPO:
            break

    return elegidas


def seleccionar(est, r2):
    """Añade fácil/difícil a los cuatro grupos de demanda y ubicación."""
    elegidas = seleccionar_demanda_ubicacion(est)
    libres = lambda: [e for e in est if e not in elegidas]
    # 5-6. Dificultad predictiva: R² de la primera ronda entre las que quedan libres
    orden = sorted((e for e in libres() if e in r2), key=lambda e: (-r2[e], int(e)))
    for e in orden[:POR_GRUPO]:
        elegidas[e] = ("facil", f"R² = {r2[e]:.3f}")
    for e in orden[::-1][:POR_GRUPO]:
        elegidas[e] = ("dificil", f"R² = {r2[e]:.3f}")
    return elegidas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=1, help="procesos de la primera ronda")
    parser.add_argument("--repetir", action="store_true", help="reentrenar la primera ronda")
    args = parser.parse_args()
    candidatas = cargar_estaciones()  # >= 30 salidas en cada mes
    conteo, inicio, fin = cargar_conteo()
    activos, _, n_semanas = estaciones_activas(candidatas, conteo, inicio, fin)
    print(f"Filtro: {n_semanas} semanas completas, umbral {UMBRAL:.0%} de la mediana; "
          f"{len(activos)}/{len(candidatas)} candidatas sin cierres largos")

    est = {e: candidatas[e] for e in candidatas if e in activos}
    r2 = primera_ronda(candidatas, conteo, inicio, fin, args.jobs, args.repetir)
    elegidas = seleccionar(est, r2)
    if len(elegidas) != 60 or any(sum(g == grupo for g, _ in elegidas.values()) != POR_GRUPO
                                  for grupo in GRUPOS):
        raise ValueError("la selección no tiene seis grupos de diez estaciones distintas")

    SALIDA_EST.parent.mkdir(parents=True, exist_ok=True)
    horas_totales = int((fin - inicio).total_seconds() // 3600) + 1
    with open(SALIDA_EST, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CAMPOS)
        w.writeheader()
        for e, (grupo, motivo) in elegidas.items():
            x = est[e]
            w.writerow({"id_estacion": e, "nombre": x["nombre"], "grupo": grupo, "motivo": motivo,
                        "salidas_totales": x["salidas_totales"],
                        "media_salidas_hora": round(x["salidas_totales"] / horas_totales, 3),
                        "dist_sol_km": round(x["dist_sol_km"], 2), "lat": x["lat"], "lon": x["lon"],
                        "r2_primera_ronda": r2.get(e, "")})
    escribir_salidas(SALIDA_HORAS, list(elegidas), conteo, inicio, fin)

    print(f"\n{len(elegidas)} estaciones en {len(GRUPOS)} grupos:")
    for grupo in GRUPOS:
        print(f"  {grupo:13}", ", ".join(f"{est[e]['nombre']} ({e})"
                                         for e, (g, _) in elegidas.items() if g == grupo))
    print(f"\nGuardado: {SALIDA_EST.relative_to(PROYECTO)}")
    print(f"Guardado: {SALIDA_HORAS.relative_to(PROYECTO)}")


if __name__ == "__main__":
    main()
