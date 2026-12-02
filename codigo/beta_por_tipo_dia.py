# -*- coding: utf-8 -*-
"""
Sensibilidad del exponente beta al tipo de dia (habil frente a fin de semana).

Autor: Ing. Irving Nieto - Universidad Tecnologica de Panama
Uso: python beta_por_tipo_dia.py CARPETA_CSV PUNTOS.csv --salida ..
Reutiliza la lectura y el procesamiento de analisis_armonicos.py.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import analisis_armonicos as aa

MIN_INTERVALOS = 144   # al menos 1 dia de registro en cada tipo de dia


def beta_subconjunto(s, rng):
    if len(s) < MIN_INTERVALOS:
        return dict(n=len(s), beta=np.nan, lo=np.nan, hi=np.nan, R2=np.nan, rango=np.nan)
    b = aa.beta_ic(s["I1"], s["IH"], rng)
    return dict(n=len(s), beta=b["beta"], lo=b["b_lo"], hi=b["b_hi"], R2=b["R2"],
                rango=s["I1"].quantile(0.95) / s["I1"].quantile(0.05))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("carpeta", type=Path)
    ap.add_argument("puntos", type=Path)
    ap.add_argument("--salida", type=Path, default=Path(".."))
    a = ap.parse_args()
    rng = np.random.default_rng(aa.SEMILLA)
    res = pd.read_csv(a.salida / "tablas" / "resultados_por_punto.csv").set_index("id")
    filas = []
    for p in pd.read_csv(a.puntos).itertuples():
        ruta = a.carpeta / p.archivo_original
        s = aa.preparar(aa.leer_fluke(ruta) if ruta.suffix == ".txt" else aa.leer_pqbox(ruta))
        hab = beta_subconjunto(s[s.index.dayofweek < 5], rng)
        fds = beta_subconjunto(s[s.index.dayofweek >= 5], rng)
        r = res.loc[p.id]
        filas.append(dict(id=p.id, nombre=aa.NOMBRES[p.id], grupo=aa.GRUPO[p.uso], robusto=r.get("robusto"),
                          beta=r.get("beta"), **{f"hab_{k}": v for k, v in hab.items()},
                          **{f"fds_{k}": v for k, v in fds.items()}))
        print(p.id, "ok")
    t = pd.DataFrame(filas)
    t["dif"] = t["fds_beta"] - t["hab_beta"]
    t["solapan"] = (t["fds_lo"] <= t["hab_hi"]) & (t["hab_lo"] <= t["fds_hi"])
    t["mismo_lado_de_1"] = np.sign(t["hab_beta"] - 1) == np.sign(t["fds_beta"] - 1)
    t.to_csv(a.salida / "tablas" / "beta_tipo_dia.csv", index=False, float_format="%.4f")

    v = t.dropna(subset=["hab_beta", "fds_beta"])
    rho = stats.spearmanr(v["hab_beta"], v["fds_beta"]).statistic
    w = stats.wilcoxon(v["hab_beta"], v["fds_beta"], method="exact")
    resumen = dict(n_puntos=len(v), rho_spearman=rho, wilcoxon_p=w.pvalue,
                   mediana_dif=v["dif"].median(), mediana_abs_dif=v["dif"].abs().median(),
                   mismo_lado=int(v["mismo_lado_de_1"].sum()), solapan=int(v["solapan"].sum()))
    pd.Series(resumen).to_csv(a.salida / "tablas" / "beta_tipo_dia_resumen.csv", header=["valor"])

    # tabla LaTeX
    f = aa.f
    lin = [r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
           r"\textbf{Punto} & \textbf{$\beta$ (todos)} & \textbf{$\beta$ hábil [IC 90 \%]} & "
           r"\textbf{$\beta$ fin de semana [IC 90 \%]} & \textbf{Diferencia} & \textbf{$n$ fin de semana} \\", r"\midrule"]
    for g in ["Climatización", "Edificio"]:
        sub = t[(t.grupo == g) & t.hab_beta.notna() & t.fds_beta.notna()]
        if sub.empty:
            continue
        lin.append(rf"\multicolumn{{6}}{{@{{}}l}}{{\textit{{{g}}}}} \\")
        for _, s in sub.sort_values("beta", na_position="last").iterrows():
            if pd.isna(s.hab_beta) or pd.isna(s.fds_beta):
                continue
            lin.append(f"{s.nombre} & {f(s.beta)} & {f(s.hab_beta)} [{f(s.hab_lo)}, {f(s.hab_hi)}] & "
                       f"{f(s.fds_beta)} [{f(s.fds_lo)}, {f(s.fds_hi)}] & {f(s.dif)} & {int(s.fds_n)} \\\\")
    lin += [r"\bottomrule", r"\end{tabular}",
            rf"\par\vspace{{2pt}}\parbox{{0.8\textwidth}}{{\footnotesize Puntos con al menos un día de registro en fin de semana. "
            rf"Spearman entre $\beta$ hábil y de fin de semana: {f(rho)}; Wilcoxon exacto: $p$ = {f(w.pvalue, 3)}. "
            rf"{resumen['mismo_lado']} de los {len(v)} puntos conservan el lado de $\beta = 1$.}}"]
    (a.salida / "tablas" / "tabla_tipo_dia.tex").write_text("\n".join(lin), encoding="utf-8")
    pd.set_option("display.width", 220)
    print(t[["nombre", "grupo", "robusto", "beta", "hab_beta", "hab_lo", "hab_hi", "fds_beta", "fds_lo", "fds_hi",
             "fds_n", "fds_rango", "fds_R2", "dif", "solapan", "mismo_lado_de_1"]].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(resumen)


if __name__ == "__main__":
    main()
