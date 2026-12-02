"""La interfaz de entrenamiento permite ablaciones reproducibles."""
import contextlib
import importlib
import io
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


class ArgumentosTest(unittest.TestCase):
    def test_data_options_and_fixed_settings(self):
        for name in ("rna", "gradient_boosting", "lstm"):
            module = importlib.import_module(f"bicimadness.{name}.entrenar")
            mode = "multivariante" if name == "lstm" else "estacion"
            argv = ["entrenar.py", "sel60_filtrada", "--modo", mode,
                    "--ventana", "48", "--semanas", "26", "--jobs", "2"]
            with self.subTest(model=name), patch.object(sys, "argv", argv), patch.object(module, "ejecutar") as run:
                module.main()
                args = run.call_args.args[1]
                self.assertEqual((args.datos, args.modo, args.ventana, args.semanas, args.jobs),
                                 ("sel60_filtrada", mode, 48, 26, 2))
                self.assertEqual((args.meteo, args.variables, args.semilla, args.validacion_h),
                                 ("actual", "todas", 0, 168))
                self.assertFalse(args.con_id_estacion)
                self.assertIsNone(args.hasta)
                if name == "rna":
                    self.assertEqual((args.ocultas, args.iteraciones, args.perdida), ([32, 16], 500, "squared_error"))
                elif name == "gradient_boosting":
                    self.assertEqual((args.iteraciones, args.tasa, args.profundidad, args.perdida),
                                     (300, 0.1, None, "squared_error"))
                else:
                    self.assertEqual((args.oculta, args.capas, args.dropout, args.epocas, args.paciencia,
                                      args.lote, args.lr, args.weight_decay),
                                     (64, 1, 0.1, 30, 5, 256, 1e-3, 1e-5))

    def test_ablation_options(self):
        for name in ("rna", "gradient_boosting", "lstm"):
            module = importlib.import_module(f"bicimadness.{name}.entrenar")
            for variables in ("todas", "calendario", "meteorologia", "ninguna"):
                argv = ["entrenar.py", "sel60_filtrada", "--variables", variables, "--meteo", "anterior"]
                with self.subTest(model=name, variables=variables), patch.object(sys, "argv", argv), \
                        patch.object(module, "ejecutar") as run:
                    module.main()
                    args = run.call_args.args[1]
                    self.assertEqual((args.variables, args.meteo), (variables, "anterior"))

    def test_ablation_groups_select_expected_columns(self):
        from bicimadness.comun.experimento import _validar, argumentos
        esperadas = {
            "todas": ["hora", "dia_semana", "mes", "festivo", "temperatura", "precipitacion"],
            "calendario": ["hora", "dia_semana", "mes", "festivo"],
            "meteorologia": ["temperatura", "precipitacion"],
            "ninguna": [],
        }
        parser = argumentos("Entrenamiento")
        for grupo, columnas in esperadas.items():
            with self.subTest(grupo=grupo):
                args = parser.parse_args(["sel60_filtrada", "--variables", grupo])
                _validar(args)
                self.assertEqual(args.lista_variables, columnas)

    def test_removed_options_are_rejected(self):
        options = ["--semilla", "--hasta", "--carpeta", "--nombre",
                   "--con-id-estacion", "--validacion", "--validacion-h", "--ocultas", "--iteraciones",
                   "--perdida", "--tasa", "--profundidad", "--oculta", "--capas", "--dropout",
                   "--epocas", "--paciencia", "--lote", "--lr", "--weight-decay", "--mod"]
        for name in ("rna", "gradient_boosting", "lstm"):
            module = importlib.import_module(f"bicimadness.{name}.entrenar")
            for option in options:
                with self.subTest(model=name, option=option), \
                        patch.object(sys, "argv", ["entrenar.py", "sel60_filtrada", option, "actual"]), \
                        patch.object(module, "ejecutar") as run, \
                        contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as error:
                        module.main()
                    self.assertEqual(error.exception.code, 2)
                    run.assert_not_called()

    def test_help_lists_ablation_options(self):
        from bicimadness.comun.experimento import argumentos
        for multivariate in (False, True):
            parser = argumentos("Entrenamiento", multivariante=multivariate)
            self.assertEqual(set(parser._option_string_actions),
                             {"-h", "--help", "--modo", "--ventana", "--semanas", "--jobs",
                              "--variables", "--meteo"})


if __name__ == "__main__":
    unittest.main()
