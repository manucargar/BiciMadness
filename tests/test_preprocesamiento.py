"""Casos límite de los raw, cierres y reconstrucción de la primera ronda."""
import csv
import json
import sys
import tempfile
import unittest
import zipfile
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bicimadness.preprocesamiento import preprocess as P
from bicimadness.preprocesamiento import select_stations_filtered as S


class PreprocesamientoTest(unittest.TestCase):
    def test_csv_duration_coordinates_and_corrupt_separator(self):
        def row(minutes, station="43", coords="[-3.7, 40.4]"):
            return (f"{minutes};{{'type': 'Point', 'coordinates': {coords}}};;"
                    f"2022-01-15T18:02:00;STATION;STATION;{{}};;"
                    f"2022-01-15T18:04:00;{station};1;43 - Plaza\n")
        with tempfile.TemporaryDirectory() as directory, patch.object(P, "puntos", P.defaultdict(list)):
            path = Path(directory) / "trips.csv"
            path.write_text("fecha;cabecera\n" + row(1.99) + row(2) + row(3, "9", "[0.0, 0.0]"))
            self.assertEqual(list(P.leer_csv(path)), [
                ("2022-01-15T18", "43", "Plaza"), ("2022-01-15T18", "9", "Plaza")])
            self.assertEqual(P.puntos["43"], [(40.4, -3.7)])
            self.assertEqual(P.puntos["9"], [])
            path.write_text("fecha,cabecera\n" + row(2).replace(";", ","))
            self.assertEqual(list(P.leer_csv(path)), [("2022-01-15T18", "43", "Plaza")])

    def test_csv_zip_fallback_and_precedence(self):
        linea = ("2;{'type': 'Point', 'coordinates': [-3.7, 40.4]};;"
                 "2022-01-15T18:02:00;STATION;STATION;{};;"
                 "2022-01-15T18:04:00;43;1;43 - Plaza\n")
        with tempfile.TemporaryDirectory() as directory, patch.object(P, "CARPETAS", [Path(directory)]), \
                patch.object(P, "puntos", P.defaultdict(list)):
            folder = Path(directory)
            archive = folder / "trips_22_01_January-csv.zip"
            with zipfile.ZipFile(archive, "w") as z:
                z.writestr("__MACOSX/._trips_22_01_January.csv", "metadata")
                z.writestr("trips_22_01_January.csv", "fecha;cabecera\n" + linea)
            self.assertEqual(P.ficheros_csv(), [archive])
            self.assertEqual(list(P.leer_csv(archive)), [("2022-01-15T18", "43", "Plaza")])
            direct = folder / "trips_22_01_January.csv"
            direct.write_text("fecha;cabecera\n" + linea)
            self.assertEqual(P.ficheros_csv(), [direct])

    def test_json_zip_filter_and_madrid_timezone(self):
        rows = [dict(travel_time=119, unplug_hourTime="2021-01-01T00:00:00", idunplug_station=43),
                dict(travel_time=120, unplug_hourTime="2021-01-01T00:00:00", idunplug_station=43),
                dict(travel_time=180, unplug_hourTime="2021-07-01T00:00:00", idunplug_station=43)]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "202101_movements.zip"
            with zipfile.ZipFile(path, "w") as z:
                z.writestr("__MACOSX/metadata.json", "ignorar")
                z.writestr("movements.json", "\n".join(json.dumps(r) for r in rows))
            self.assertEqual(list(P.leer_json(path)), [
                ("2021-01-01T01", "43", None), ("2021-07-01T02", "43", None)])
            with patch.object(P, "CARPETAS", [Path(directory)]):
                self.assertEqual(P.ficheros_json({"2021-01"}), [])
                self.assertEqual(P.ficheros_json(set()), [path])

    def test_closures_require_adjacent_full_weeks_and_ignore_filomena(self):
        start = datetime(2021, 1, 4)
        counts = {"activa": {}, "cerrada": {}}
        for i in range(8):
            key = (start + timedelta(weeks=i)).strftime("%Y-%m-%dT%H")
            # Filomena y la semana siguiente son bajas: no deben excluir la activa.
            counts["activa"][key] = 0 if i < 2 else 100
            # Dos semanas completas consecutivas sin viajes sí son un cierre.
            counts["cerrada"][key] = 0 if i in (3, 4) else 100
        active, excluded, weeks = S.estaciones_activas(counts, counts, start, start + timedelta(weeks=8) - timedelta(hours=1))
        self.assertEqual(active, {"activa"})
        self.assertEqual(set(excluded), {"cerrada"})
        self.assertEqual(weeks, 7)

    def test_first_round_missing_trains_once_then_reuses(self):
        import numpy as np
        dates = [datetime(2021, 1, 1) + timedelta(hours=i) for i in range(18676)]
        series = {"2": np.zeros(len(dates)), "3": np.ones(len(dates))}
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            with patch.object(S, "PRIMERA_RONDA", folder), \
                    patch.object(S, "seleccionar_demanda_ubicacion", return_value={"1": ("demanda_alta", "")}), \
                    patch.object(S, "escribir_salidas") as write, \
                    patch.object(S.D, "cargar", return_value=(series, dates, [])), \
                    patch.object(S.D, "variables", return_value=np.zeros((len(dates), 0))), \
                    patch.object(S, "evaluar_dificultad", side_effect=[0.5, 0.2, 0.5, 0.2]) as evaluate:
                args = ({"1": {}, "2": {}, "3": {}}, {}, dates[0], dates[-1])
                self.assertEqual(S.primera_ronda(*args), {"2": 0.5, "3": 0.2})
                self.assertEqual(write.call_args.args[1], ["2", "3"])
                self.assertTrue(all(dates[t] < datetime(2022, 8, 1)
                                    for _, t in evaluate.call_args.args[2]))
                S.primera_ronda(*args)
                self.assertEqual(evaluate.call_count, 2)
                S.primera_ronda(*args, repetir=True)
                self.assertEqual(evaluate.call_count, 4)


if __name__ == "__main__":
    unittest.main()
