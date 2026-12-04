"""LSTM para predecir las salidas de la hora siguiente.

Por defecto es multivariante: recibe el historial de todas las estaciones y
predice una salida por estación. También admite global y estacion.
Estado de 64, una capa, dropout 0,1, AdamW (lr 1e-3, weight decay 1e-5),
pérdida L1, lotes de 256, hasta 30 épocas y paciencia 5. La última semana
se reserva para validación cronológica. Escalado por estación en multivariante.

Uso:
  python src/bicimadness/lstm/entrenar.py sel60_filtrada
  python src/bicimadness/lstm/entrenar.py sel60_filtrada --modo multivariante --ventana 48 --semanas 26 --jobs 1
"""
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/, para importar bicimadness

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

from bicimadness.comun.experimento import argumentos, ejecutar, validacion_cronologica  # noqa: E402

# En la GPU del Mac (mps) la LSTM se queda sin memoria con 8 GB: CPU por defecto (LSTM_DISPOSITIVO=mps para probar)
DISPOSITIVO = os.environ.get("LSTM_DISPOSITIVO", "cpu")
LOTE_PREDICCION = 8192


class Red(nn.Module):
    def __init__(self, n_canales, n_estaticas, n_salidas, oculta, capas, dropout):
        super().__init__()
        self.lstm = nn.LSTM(n_canales, oculta, num_layers=capas, batch_first=True,
                            dropout=dropout if capas > 1 else 0.0)
        self.salida = nn.Sequential(nn.Linear(oculta + n_estaticas, oculta), nn.ReLU(), nn.Dropout(dropout),
                                    nn.Linear(oculta, n_salidas))

    def forward(self, seq, estaticas):
        _, (h, _) = self.lstm(seq)
        return self.salida(torch.cat([h[-1], estaticas], dim=1))


class LSTMEscalada:
    """La red con la normalización calculada al entrenar.

    X: [historial (n horas x c canales, hora a hora), variables]; c = 1 (una estación) o nº de estaciones."""

    def __init__(self, red, n, c, media_y, desv_y, media_e, desv_e):
        self.red, self.n, self.c = red, n, c
        self.media_y, self.desv_y, self.media_e, self.desv_e = media_y, desv_y, media_e, desv_e

    def tensores(self, X):
        nc = self.n * self.c
        seq = (X[:, :nc].reshape(len(X), self.n, self.c) - self.media_y) / self.desv_y
        est = (X[:, nc:] - self.media_e) / self.desv_e
        return (torch.from_numpy(np.ascontiguousarray(seq, dtype=np.float32)),
                torch.from_numpy(np.ascontiguousarray(est, dtype=np.float32)))

    def predict(self, X):
        seq, est = self.tensores(X)
        self.red.eval()
        with torch.no_grad():
            p = [self.red(seq[i:i + LOTE_PREDICCION].to(DISPOSITIVO), est[i:i + LOTE_PREDICCION].to(DISPOSITIVO)).cpu()
                 for i in range(0, len(seq), LOTE_PREDICCION)]
        p = torch.cat(p).numpy() * self.desv_y + self.media_y
        return p if self.c > 1 else p[:, 0]


def entrenar(X, y, args):
    torch.manual_seed(args.semilla)
    if args.modo == "estacion":
        torch.set_num_threads(1)  # muchos modelos pequeños en paralelo (joblib): un hilo cada uno
    y = y.reshape(len(y), -1)  # (filas x estaciones); 1 columna salvo en multivariante
    n, c = args.ventana, y.shape[1]
    val = validacion_cronologica(len(y), args)
    ent = ~val
    # escalado solo con la parte de entrenamiento; historial y objetivo con la misma escala (por estación)
    media_y, desv_y = y[ent].mean(axis=0), y[ent].std(axis=0)
    desv_y[desv_y < 1e-8] = 1
    media_e, desv_e = X[ent, n * c:].mean(axis=0), X[ent, n * c:].std(axis=0)
    desv_e[desv_e < 1e-8] = 1
    red = Red(c, X.shape[1] - n * c, c, args.oculta, args.capas, args.dropout).to(DISPOSITIVO)
    modelo = LSTMEscalada(red, n, c, media_y, desv_y, media_e, desv_e)
    seq, est = (t.to(DISPOSITIVO) for t in modelo.tensores(X))
    obj = torch.from_numpy(((y - media_y) / desv_y).astype(np.float32)).to(DISPOSITIVO)
    i_val = torch.from_numpy(np.flatnonzero(val)).to(DISPOSITIVO)
    i_ent = torch.from_numpy(np.flatnonzero(ent)).to(DISPOSITIVO)
    gen = torch.Generator().manual_seed(args.semilla)
    opt = torch.optim.AdamW(red.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    perdida_l1 = nn.L1Loss()
    inicio = time.perf_counter()

    mejor, estado, sin_mejora = float("inf"), None, 0
    for epoca in range(1, args.epocas + 1):
        red.train()
        for lote in i_ent[torch.randperm(len(i_ent), generator=gen).to(DISPOSITIVO)].split(args.lote):
            opt.zero_grad(set_to_none=True)
            perdida = perdida_l1(red(seq[lote], est[lote]), obj[lote])
            perdida.backward()
            nn.utils.clip_grad_norm_(red.parameters(), max_norm=1.0)
            opt.step()
        red.eval()
        with torch.no_grad():
            pv = torch.cat([red(seq[l], est[l]) for l in i_val.split(LOTE_PREDICCION)])
        error = float((pv - obj[i_val]).abs().mean())
        if error < mejor:
            mejor, sin_mejora = error, 0
            estado = {k: v.detach().clone() for k, v in red.state_dict().items()}
        else:
            sin_mejora += 1
            if sin_mejora >= args.paciencia:
                break
    red.load_state_dict(estado)
    if args.modo != "estacion":
        print(f"  bloque entrenado: {epoca} épocas, {time.perf_counter() - inicio:.0f} s", file=sys.stderr, flush=True)
    return modelo


def main():
    p = argumentos(__doc__, multivariante=True)
    p.set_defaults(oculta=64, capas=1, dropout=0.1, epocas=30, paciencia=5,
                   lote=256, lr=1e-3, weight_decay=1e-5)
    args = p.parse_args()
    if args.jobs is None and args.modo == "global":
        args.jobs = 1  # un bloque cada vez, usando todos los núcleos
    ejecutar("lstm", args, entrenar)


if __name__ == "__main__":
    main()
