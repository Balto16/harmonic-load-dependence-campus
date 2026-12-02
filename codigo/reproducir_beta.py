# -*- coding: utf-8 -*-
"""
Reproduce el exponente de crecimiento armonico beta y los coeficientes de
Spearman del articulo a partir de las series publicas de 10 min.

Autor: Ing. Irving Nieto - Universidad Tecnologica de Panama
Uso (desde la carpeta del conjunto de datos):
    python codigo/reproducir_beta.py --datos .

Requiere: numpy, pandas, scipy.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

BLOQUE = 72        # intervalos de 10 min por bloque (12 h)
N_BOOT = 2000
SEMILLA = 2026
DIAS_MIN = 3.0


def indices_bloques(n, rng, bloque=BLOQUE):
    b = min(bloque, max(2, n // 5))
    nb = int(np.ceil(n / b))
    return (rng.integers(0, n - b + 1, size=nb)[:, None] + np.arange(b)).ravel()[:n]


def beta(i1, ih, rng):
    lx, ly = np.log(i1), np.log(ih)
    b = np.polyfit(lx, ly, 1)[0]
    bs = [np.polyfit(lx[i], ly[i], 1)[0] for i in (indices_bloques(len(lx), rng) for _ in range(N_BOOT))]
    return b, np.percentile(bs, 5), np.percentile(bs, 95), np.corrcoef(lx, ly)[0, 1] ** 2, stats.theilslopes(ly, lx)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datos", type=Path, default=Path("."))
    a = ap.parse_args()
    rng = np.random.default_rng(SEMILLA)
    puntos = pd.read_csv(a.datos / "puntos.csv")
    filas = []
    for p in puntos.itertuples():
        s = pd.read_csv(a.datos / p.archivo_serie, parse_dates=["inicio_intervalo"], index_col="inicio_intervalo")
        s = s[s["operando"] == 1]
        dias = (s.index.max() - s.index.min()).total_seconds() / 86400
        r = dict(codigo=p.codigo, uso=p.uso, n=len(s), dias=round(dias, 1),
                 rho_THD=stats.spearmanr(s["carga_pu"], s["THDI_3f"]).statistic,
                 rho_IH=stats.spearmanr(s["carga_pu"], s["IH_3f"]).statistic)
        if dias >= DIAS_MIN:
            r["beta"], r["IC90_inf"], r["IC90_sup"], r["R2"], r["beta_TheilSen"] = beta(
                s["I1_3f"].values, s["IH_3f"].values, rng)
        filas.append(r)
    t = pd.DataFrame(filas)
    print(t.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    t.to_csv(a.datos / "resultados_reproducidos.csv", index=False, float_format="%.4f")


if __name__ == "__main__":
    main()
