"""RNA para predecir las salidas de la hora siguiente.

Modelo global sin identificador de estación o una red por estación.
Calendario y meteorología actual; validación cronológica de una semana.

Uso:
  python src/bicimadness/rna/entrenar.py sel60_filtrada
  python src/bicimadness/rna/entrenar.py sel60_filtrada --modo estacion --ventana 48 --semanas 26 --jobs 2
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/, para importar bicimadness

import copy

import numpy as np
from sklearn.neural_network import MLPRegressor  # noqa: E402
from sklearn.metrics import mean_poisson_deviance  # noqa: E402

from bicimadness.comun.experimento import (
    argumentos, ejecutar, escalar_en_sitio, validacion_cronologica,
)  # noqa: E402

OCULTAS = {"global": [64, 32], "estacion": [32, 16]}  # la red global ve muchos más datos -> algo más grande
ITERACIONES = {"global": 200, "estacion": 500}


class RedEscalada:
    """La red con la estandarización de las entradas que se calculó al entrenar."""

    def __init__(self, media, desv, red):
        self.media, self.desv, self.red = media, desv, red

    def predict(self, X):
        return self.red.predict((X - self.media) / self.desv)


def entrenar(X, y, args):
    val = validacion_cronologica(len(y), args)
    media, desv = escalar_en_sitio(X, entrenamiento=~val)
    opciones = dict(hidden_layer_sizes=tuple(args.ocultas or OCULTAS[args.modo]),
                    max_iter=1, random_state=args.semilla)
    if args.perdida == "poisson":
        opciones["loss"] = "poisson"
    red = MLPRegressor(**opciones)
    Xa, ya, Xv, yv = X[~val], y[~val], X[val], y[val]
    mejor, estado, sin_mejora = np.inf, None, 0
    for _ in range(args.iteraciones or ITERACIONES[args.modo]):
        red.partial_fit(Xa, ya)
        pred_val = red.predict(Xv)
        error = (float(mean_poisson_deviance(yv, np.maximum(pred_val, 1e-12)))
                 if args.perdida == "poisson" else float(np.mean((pred_val - yv) ** 2)))
        if error < mejor - 1e-4:
            mejor, sin_mejora = error, 0
            estado = copy.deepcopy((red.coefs_, red.intercepts_))
        else:
            sin_mejora += 1
            if sin_mejora >= 10:
                break
    red.coefs_, red.intercepts_ = estado
    return RedEscalada(media, desv, red)


def main():
    p = argumentos(__doc__)
    p.set_defaults(perdida="squared_error")
    args = p.parse_args()
    args.ocultas = OCULTAS[args.modo]
    args.iteraciones = ITERACIONES[args.modo]
    ejecutar("rna", args, entrenar)


if __name__ == "__main__":
    main()
