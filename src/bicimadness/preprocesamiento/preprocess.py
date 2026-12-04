"""Prepara los datos de entrada de BiciMadness desde data/raw/.

Genera data/cache/estaciones_todas.csv y salidas_todas.csv.gz (todos los viajes
válidos, sin seleccionar estaciones), y data/raw/meteo_horario.csv.
Los CSV de viajes se interpretan en hora local; los JSON y Meteostat, en UTC.
Los CSV pueden estar extraídos o dentro de los ZIP originales *-csv.zip.
Si un mes tiene ambos, se usa el CSV extraído una sola vez.
La meteorología procede de Meteostat/AEMET, Madrid-Retiro 08222, CC BY-NC 4.0.

Uso: python src/bicimadness/preprocesamiento/preprocess.py
"""
import csv
import gzip
import io
import json
import re
import statistics
import urllib.request
import zipfile
from collections import Counter, defaultdict
from contextlib import ExitStack
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

PROYECTO = Path(__file__).resolve().parents[3]  # raíz del repositorio
CARPETAS = [PROYECTO / "data" / "raw" / f"bicimad_{anio}" for anio in (2021, 2022, 2023)]
MIN_SEGUNDOS = 120
MADRID = ZoneInfo("Europe/Madrid")
# Admite también el CSV de octubre de 2021, que contiene separadores corruptos.
PATRON = re.compile(
    r"([\d.]+)[;,]\{'type'.*?"                                       # trip_minutes
    r"(\d{4}-\d\d-\d\dT\d\d):\d\d:\d\d+[;,][A-Z_]*[;,][A-Z_]*[;,]"  # unlock_date (hora) + locktype + unlocktype
    r".*?\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d+[;,]"                        # geo/address lock + lock_date (octubre: '15;0' -> '150')
    r"(\d+)[;,]\d*[;,]([^;,]*)"                                      # station_unlock, dock, nombre
)


def ficheros_csv():
    """Prefiere el CSV extraído; si falta, lee el ZIP oficial de ese mes."""
    directos = sorted(f for carpeta in CARPETAS for f in carpeta.glob("*.csv"))
    meses = {m.group(1) for f in directos if (m := re.match(r"trips_(\d{2}_\d{2})_", f.name))}
    comprimidos = []
    for carpeta in CARPETAS:
        for fichero in sorted(carpeta.glob("trips_*-csv.zip")):
            mes = re.match(r"trips_(\d{2}_\d{2})_", fichero.name)
            if mes and mes.group(1) not in meses:
                comprimidos.append(fichero)
                meses.add(mes.group(1))
    return sorted([*directos, *comprimidos])


def ficheros_json(meses_csv):
    """Un fichero *_movements por mes (zip o json), solo de meses que no estén ya en los CSV."""
    elegidos = {}
    for f in sorted(f for c in CARPETAS for f in c.glob("*_movements*")):
        mes = f.name[:4] + "-" + f.name[4:6]
        if f.suffix in (".json", ".zip") and mes not in meses_csv:
            elegidos.setdefault(mes, f)
    return [elegidos[m] for m in sorted(elegidos)]


CACHE = PROYECTO / "data" / "cache"
COORDS = re.compile(r"'coordinates':\s*\[(-?\d+\.\d+),\s*(-?\d+\.\d+)\]")  # la 1ª es la de desbloqueo
MAX_PUNTOS = 1000  # posiciones guardadas por estación para la mediana (de sobra)

conteo = Counter()  # (hora 'YYYY-MM-DDTHH', estación) -> salidas
nombres = {}
puntos = defaultdict(list)  # estación -> [(lat, lon)]


def leer_csv(fichero):
    """Lee viajes CSV y recoge hasta 1.000 coordenadas válidas por estación."""
    with ExitStack() as archivos:
        if fichero.suffix == ".zip":
            archivo = archivos.enter_context(zipfile.ZipFile(fichero))
            nombre = fichero.name.removesuffix("-csv.zip") + ".csv"
            candidatos = [n for n in archivo.namelist()
                          if Path(n).name == nombre and not n.startswith("__MACOSX/")]
            if len(candidatos) != 1:
                raise ValueError(f"{fichero}: se esperaba un único {nombre} dentro del ZIP")
            f = archivos.enter_context(io.TextIOWrapper(archivo.open(candidatos[0]),
                                                           encoding="utf-8", errors="replace"))
        else:
            f = archivos.enter_context(open(fichero, encoding="utf-8", errors="replace"))
        corrupto = f.readline().lstrip("\ufeff").startswith("fecha,")
        for linea in f:
            if corrupto:
                linea = linea.replace(";", "").replace('"', "")
            m = PATRON.search(linea)
            if not m or float(m.group(1)) * 60 < MIN_SEGUNDOS:
                continue
            est = m.group(3)
            c = COORDS.search(linea)
            if c and len(puntos[est]) < MAX_PUNTOS:
                lon, lat = float(c.group(1)), float(c.group(2))
                if 40.2 < lat < 40.6 and -3.9 < lon < -3.5:  # descarta GPS sin señal (0,0) o fuera de Madrid
                    puntos[est].append((lat, lon))
            yield m.group(2), est, re.sub(r"^\d+ - ", "", m.group(4).strip())


def leer_json(fichero):
    """Lee JSON línea a línea, filtra viajes cortos y convierte UTC a Madrid."""
    with ExitStack() as archivos:
        if fichero.suffix == ".zip":
            z = archivos.enter_context(zipfile.ZipFile(fichero))
            nombre = next(n for n in z.namelist() if n.endswith(".json") and not n.startswith("__MACOSX"))
            lineas = archivos.enter_context(io.TextIOWrapper(z.open(nombre), encoding="utf-8"))
        else:
            lineas = archivos.enter_context(open(fichero, encoding="utf-8"))
        for linea in lineas:
            if not linea.strip():
                continue
            r = json.loads(linea)
            if r["travel_time"] >= MIN_SEGUNDOS:
                utc = datetime.strptime(r["unplug_hourTime"][:13], "%Y-%m-%dT%H").replace(tzinfo=timezone.utc)
                yield utc.astimezone(MADRID).strftime("%Y-%m-%dT%H"), str(r["idunplug_station"]), None


def sumar(fichero, viajes):
    n = 0
    for hora, est, nombre in viajes:
        conteo[hora, est] += 1
        if nombre:
            nombres.setdefault(est, nombre)
        n += 1
    print(f"{fichero.name}: {n} viajes", flush=True)


def preparar_viajes():
    """Genera los dos recuentos intermedios necesarios para seleccionar estaciones."""
    conteo.clear()
    nombres.clear()
    puntos.clear()
    for fichero in ficheros_csv():
        sumar(fichero, leer_csv(fichero))
    for fichero in ficheros_json({h[:7] for h, _ in conteo}):
        sumar(fichero, leer_json(fichero))

    CACHE.mkdir(exist_ok=True)
    total, por_mes = Counter(), defaultdict(Counter)
    for (hora, est), n in conteo.items():
        total[est] += n
        por_mes[est][hora[:7]] += n
    meses = sorted({h[:7] for h, _ in conteo})

    with open(CACHE / "estaciones_todas.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id_estacion", "nombre", "lat", "lon", "n_posiciones", "salidas_totales", *meses])
        for est, _ in total.most_common():
            p = puntos.get(est, [])
            lat = round(statistics.median(x for x, _ in p), 6) if p else ""
            lon = round(statistics.median(y for _, y in p), 6) if p else ""
            w.writerow([est, nombres.get(est, ""), lat, lon, len(p), total[est], *(por_mes[est][m] for m in meses)])

    with gzip.open(CACHE / "salidas_todas.csv.gz", "wt", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["fecha_hora", "id_estacion", "salidas"])
        for (hora, est), n in sorted(conteo.items()):
            w.writerow([hora, est, n])
    print(f"{len(total)} estaciones, {len(meses)} meses -> {CACHE}/", flush=True)


CARPETA_METEO = PROYECTO / "data" / "raw" / "meteo"
SALIDA_METEO = PROYECTO / "data" / "raw" / "meteo_horario.csv"
ESTACION = "08222"
INICIO, FIN = datetime(2021, 1, 1), datetime(2023, 2, 28, 23)
URL = "https://bulk.meteostat.net/v2/hourly/{anio}/{estacion}.csv.gz"


def descargar_meteo():
    CARPETA_METEO.mkdir(exist_ok=True)
    for anio in range(INICIO.year, FIN.year + 1):
        fichero = CARPETA_METEO / f"{ESTACION}_{anio}.csv.gz"
        if not fichero.exists():
            print(f"descargando {anio}")
            urllib.request.urlretrieve(URL.format(anio=anio, estacion=ESTACION), fichero)


def leer_meteo():
    """-> {hora local 'YYYY-MM-DD HH:00': ([temperaturas], [precipitaciones])}"""
    datos = defaultdict(lambda: ([], []))
    for fichero in sorted(CARPETA_METEO.glob(f"{ESTACION}_*.csv.gz")):
        with gzip.open(fichero, "rt") as f:
            # columnas: date, hour (UTC), temp, dwpt, rhum, prcp, snow, wdir, wspd, wpgt, pres, tsun, coco
            for fila in csv.reader(f):
                utc = datetime.strptime(fila[0], "%Y-%m-%d").replace(hour=int(fila[1]), tzinfo=timezone.utc)
                temp, prec = datos[utc.astimezone(MADRID).strftime("%Y-%m-%d %H:00")]
                if fila[2]:
                    temp.append(float(fila[2]))
                if fila[5]:
                    prec.append(float(fila[5]))
    return datos


def preparar_meteo():
    descargar_meteo()
    datos = leer_meteo()
    filas, huecos = [], []
    t = INICIO
    while t <= FIN:
        clave = t.strftime("%Y-%m-%d %H:00")
        temp, prec = datos.get(clave, ([], []))
        # en el cambio de hora de octubre dos horas UTC caen en la misma hora local: media de temperatura, suma de lluvia
        fila = [round(sum(temp) / len(temp), 1) if temp else None, round(sum(prec), 1) if prec else None]
        if None in fila:
            huecos.append(clave)
        filas.append([clave, *fila])
        t += timedelta(hours=1)

    # huecos (horas sin observación o las 02:00 que no existen en marzo): valor de la hora anterior,
    # o de la siguiente si falta al principio
    for col in (1, 2):
        for orden in (filas, filas[::-1]):
            anterior = None
            for fila in orden:
                if fila[col] is None:
                    fila[col] = anterior
                anterior = fila[col]

    with open(SALIDA_METEO, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["fecha_hora", "temperatura", "precipitacion"])
        w.writerows(filas)
    print(f"{SALIDA_METEO.name}: {len(filas)} horas, {len(huecos)} rellenadas con la hora más cercana")


if __name__ == "__main__":
    preparar_viajes()
    preparar_meteo()
