# -*- coding: utf-8 -*-
"""
Pruebas de robustez del exponente beta, a partir de las series publicas de 10 min:
  1. Sensibilidad del intervalo de confianza al tamano del bloque del bootstrap (6, 12 y 24 h).
  2. Validacion temporal fuera de muestra: beta se ajusta con la primera mitad del registro y
     se predice la corriente armonica de la segunda mitad; se compara con dos modelos de
     referencia (corriente armonica constante y THD constante, es decir beta = 1).

Autor: Ing. Irving Nieto - Universidad Tecnologica de Panama
Uso: python robustez_beta.py --datos ../datos_publicos --salida ..
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SEMILLA = 2026
N_BOOT = 2000


def indices_bloques(n, rng, bloque):
    b = min(bloque, max(2, n // 5))
    nb = int(np.ceil(n / b))
    return (rng.integers(0, n - b + 1, size=nb)[:, None] + np.arange(b)).ravel()[:n]


def ic_beta(lx, ly, rng, bloque):
    bs = [np.polyfit(lx[i], ly[i], 1)[0] for i in (indices_bloques(len(lx), rng, bloque) for _ in range(N_BOOT))]
    return np.percentile(bs, [5, 95])


def mape(real, pred):
    return np.median(np.abs(pred - real) / real) * 100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datos", type=Path, default=Path("../datos_publicos"))
    ap.add_argument("--salida", type=Path, default=Path(".."))
    a = ap.parse_args()
    rng = np.random.default_rng(SEMILLA)
    puntos = pd.read_csv(a.datos / "puntos.csv")
    filas = []
    for p in puntos.itertuples():
        s = pd.read_csv(a.datos / p.archivo_serie, parse_dates=["inicio_intervalo"], index_col="inicio_intervalo")
        s = s[s["operando"] == 1]
        dias = (s.index.max() - s.index.min()).total_seconds() / 86400
        if dias < 3:
            continue
        lx, ly = np.log(s["I1_3f"].values), np.log(s["IH_3f"].values)
        b = np.polyfit(lx, ly, 1)[0]
        r = dict(codigo=p.codigo, dias=round(dias, 1), beta=b, bloques_12h=round(dias * 2, 0))
        for horas in (6, 12, 24):
            lo, hi = ic_beta(lx, ly, rng, horas * 6)
            r[f"ic{horas}_lo"], r[f"ic{horas}_hi"] = lo, hi
        # validacion temporal: primera mitad para ajustar, segunda para predecir
        corte = s.index.min() + (s.index.max() - s.index.min()) / 2
        ent, pru = s[s.index <= corte], s[s.index > corte]
        bx, ax_ = np.polyfit(np.log(ent["I1_3f"]), np.log(ent["IH_3f"]), 1)
        pred_beta = np.exp(ax_) * pru["I1_3f"] ** bx
        pred_const = np.full(len(pru), ent["IH_3f"].median())
        pred_thd = pru["I1_3f"] * (ent["IH_3f"] / ent["I1_3f"]).median()
        r.update(beta_ent=bx, beta_pru=np.polyfit(np.log(pru["I1_3f"]), np.log(pru["IH_3f"]), 1)[0],
                 err_beta=mape(pru["IH_3f"].values, pred_beta.values),
                 err_const=mape(pru["IH_3f"].values, pred_const),
                 err_thd=mape(pru["IH_3f"].values, pred_thd.values),
                 n_ent=len(ent), n_pru=len(pru),
                 mae_beta=np.mean(np.abs(pred_beta.values - pru["IH_3f"].values)),
                 mae_const=np.mean(np.abs(pred_const - pru["IH_3f"].values)),
                 sesgo_beta=np.median((pred_beta.values - pru["IH_3f"].values) / pru["IH_3f"].values) * 100,
                 IH_pru_med=pru["IH_3f"].median())
        # dias habiles para ajustar, fin de semana para predecir
        hab, fds = s[s.index.dayofweek < 5], s[s.index.dayofweek >= 5]
        if len(fds) >= 144:
            bh, ah = np.polyfit(np.log(hab["I1_3f"]), np.log(hab["IH_3f"]), 1)
            r.update(n_fds=len(fds),
                     err_fds_beta=mape(fds["IH_3f"].values, (np.exp(ah) * fds["I1_3f"] ** bh).values),
                     err_fds_const=mape(fds["IH_3f"].values, np.full(len(fds), hab["IH_3f"].median())),
                     err_fds_thd=mape(fds["IH_3f"].values, (fds["I1_3f"] * (hab["IH_3f"] / hab["I1_3f"]).median()).values))
        # prediccion a carga alta con beta ajustado solo con la mitad inferior del rango de carga
        med, q_b, q_a = s["I1_3f"].quantile([0.5, 0.2, 0.8])
        mitad_baja, baja, alta = s[s["I1_3f"] <= med], s[s["I1_3f"] <= q_b], s[s["I1_3f"] >= q_a]
        b_baja = np.polyfit(np.log(mitad_baja["I1_3f"]), np.log(mitad_baja["IH_3f"]), 1)[0]
        ref_i1, ref_ih = baja["I1_3f"].median(), baja["IH_3f"].median()
        r["beta_mitad_baja"] = b_baja
        r["err_alta_beta"] = mape(alta["IH_3f"].values, (ref_ih * (alta["I1_3f"] / ref_i1) ** b_baja).values)
        r["err_alta_const"] = mape(alta["IH_3f"].values, np.full(len(alta), ref_ih))
        r["err_alta_thd"] = mape(alta["IH_3f"].values, (ref_ih * alta["I1_3f"] / ref_i1).values)
        filas.append(r)
    t = pd.DataFrame(filas)
    t.to_csv(a.salida / "tablas" / "robustez_beta.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 250)
    print(t.round(3).to_string(index=False))
    print("ancho IC medio (6/12/24 h):", [round((t[f"ic{h}_hi"] - t[f"ic{h}_lo"]).median(), 3) for h in (6, 12, 24)])
    print("cambio de lado de 1 entre bloques:",
          int(((t["ic6_lo"] > 1) != (t["ic24_lo"] > 1)).sum() + ((t["ic6_hi"] < 1) != (t["ic24_hi"] < 1)).sum()))
    print("mediana error fuera de muestra beta/const/thd:", t[["err_beta", "err_const", "err_thd"]].median().round(1).to_dict())
    print("carga alta desde baja beta/const/thd:", t[["err_alta_beta", "err_alta_const", "err_alta_thd"]].median().round(1).to_dict())
    print("beta gana a const (temporal):", int((t.err_beta < t.err_const).sum()), "a thd:", int((t.err_beta < t.err_thd).sum()), "de", len(t))
    print("beta gana a const (alta):", int((t.err_alta_beta < t.err_alta_const).sum()), "a thd:", int((t.err_alta_beta < t.err_alta_thd).sum()))
    f = t.dropna(subset=["err_fds_beta"])
    print("fin de semana (n=%d) beta/const/thd:" % len(f), f[["err_fds_beta", "err_fds_const", "err_fds_thd"]].median().round(1).to_dict(),
          "beta gana a const:", int((f.err_fds_beta < f.err_fds_const).sum()), "a thd:", int((f.err_fds_beta < f.err_fds_thd).sum()))
    print("sesgo beta mediana:", round(t.sesgo_beta.median(), 1), "rango:", round(t.sesgo_beta.min(), 1), round(t.sesgo_beta.max(), 1))

    def g(x, d=1):
        return "--" if pd.isna(x) else f"{x:.{d}f}".replace("-", "$-$")
    lin = [r"\begin{tabular}{@{}lrrrrrrrr@{}}", r"\toprule",
           r"& \multicolumn{6}{c}{\textbf{Primera mitad $\rightarrow$ segunda mitad}} & \multicolumn{2}{c}{\textbf{Hábiles $\rightarrow$ fin de semana}} \\",
           r"\cmidrule(lr){2-7}\cmidrule(l){8-9}",
           r"\textbf{Punto} & \textbf{$n$ ajuste/prueba} & \textbf{$\beta$ (\%)} & \textbf{$I_H$ const. (\%)} & \textbf{$THD_I$ const. (\%)} & "
           r"\textbf{MAE $\beta$ (A)} & \textbf{Sesgo $\beta$ (\%)} & \textbf{$\beta$ (\%)} & \textbf{$I_H$ const. (\%)} \\", r"\midrule"]
    for _, q in t.iterrows():
        lin.append(f"{q.codigo} & {int(q.n_ent)}/{int(q.n_pru)} & {g(q.err_beta)} & {g(q.err_const)} & {g(q.err_thd)} & "
                   f"{g(q.mae_beta, 2)} & {g(q.sesgo_beta)} & {g(q.get('err_fds_beta'))} & {g(q.get('err_fds_const'))} \\\\")
    lin += [r"\midrule",
            f"Mediana & & {g(t.err_beta.median())} & {g(t.err_const.median())} & {g(t.err_thd.median())} & & {g(t.sesgo_beta.median())} & "
            f"{g(f.err_fds_beta.median())} & {g(f.err_fds_const.median())} \\\\",
            r"\bottomrule", r"\end{tabular}",
            r"\par\vspace{2pt}\parbox{0.95\textwidth}{\footnotesize Errores en \% son la mediana del error absoluto relativo (MAPE mediano) de la corriente armónica trifásica. "
            r"$I_H$ const.: se predice la mediana de $I_H$ del período de ajuste; $THD_I$ const.: se predice con el $THD_I$ mediano del ajuste. "
            r"MAE: error absoluto medio. Sesgo: mediana del error relativo con signo (positivo: sobreestima). --: sin días de fin de semana suficientes.}"]
    (a.salida / "tablas" / "tabla_validacion.tex").write_text("\n".join(lin), encoding="utf-8")


if __name__ == "__main__":
    main()
