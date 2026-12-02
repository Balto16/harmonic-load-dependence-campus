# -*- coding: utf-8 -*-
"""
Dependencia de la distorsion y la emision armonica de corriente respecto del
nivel de carga en distintos usos finales de la energia.

Autor: Ing. Irving Nieto - Universidad Tecnologica de Panama
Proyecto final - Metodos de Investigacion Aplicada (2026)

Uso:
    python analisis_armonicos.py CARPETA_CSV PUNTOS.csv --salida ..

Entradas:
  CARPETA_CSV : exportaciones de los analizadores (Fluke 1775 .txt; A-Eberle PQ-Box .csv)
  PUNTOS.csv  : id, edificio, acometida, uso, equipo, archivo_original

Procedimiento (resumen):
  1. Lectura de cada registro y calculo por fase de la corriente fundamental
     I1 = I / sqrt(1 + THD^2) y de la corriente armonica Ih = I1 * THD.
  2. Agregacion comun de 10 min (valor eficaz de I1 e Ih en el intervalo).
  3. Magnitudes trifasicas: I1s = sqrt(mean(I1p^2)), Ihs = sqrt(mean(Ihp^2)),
     THDs = Ihs / I1s, IL = P95 de la corriente total, TDD = Ihs / IL.
  4. Exclusion de intervalos con I1s < 10 % de IL (equipo detenido).
  5. Por punto: Spearman de THD e Ih con el nivel de carga, exponente de
     crecimiento armonico beta (Ih = a * I1^beta) por minimos cuadrados en
     log-log y Theil-Sen, IC 90 % por bootstrap de bloques moviles (12 h),
     R^2 y estabilidad de beta entre la mitad inferior y superior del rango.
  6. Comparacion entre grupos (climatizacion frente a edificios): Mann-Whitney
     exacto y delta de Cliff; concordancia de rankings con tau de Kendall.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

INTERVALO = "10min"
UMBRAL_OPERACION = 0.10     # fraccion de IL bajo la cual el equipo se considera detenido
BLOQUE = 72                 # intervalos de 10 min por bloque (12 h)
N_BOOT = 2000
DIAS_MIN = 3.0              # duracion minima para estimar beta
SEMILLA = 2026
# transformador de alimentacion: (codigo, kVA, secundario)
TRANSFORMADOR = {
    "investigacion_eli": ("T1", 500, "208Y/120 V"), "laboratorio_docentes": ("T2", 300, "208Y/120 V"),
    "ditic": ("T3", 750, "208Y/120 V"), "edificio_1": ("T4", 750, "208Y/120 V"),
    "vipe_edificio": ("T5", 750, "208Y/120 V"), "vipe_uma": ("T5", 750, "208Y/120 V"),
    "vipe_bombas_chiller": ("T5", 750, "208Y/120 V"), "aulas_edificio_4": ("T6", 500, "208Y/120 V"),
    "facilidades": ("T7", 500, "208Y/120 V"), "rectoria": ("T8", 750, "208Y/120 V"),
    "edificio_3": ("T9", 750, "208Y/120 V"), "chiller_edificio_3": ("T10", 1000, "480 V delta"),
    "chiller_rectoria": ("T11", 500, "480Y/277 V"), "chiller_edificio_1": ("T12", 1000, "480Y/277 V"),
    "casa_maquinas_4": ("T13", 1000, "480Y/277 V"),
}
# alimentaciones de tres hilos en delta no aterrizada: sin conductor de neutro
TRES_HILOS = {"chiller_rectoria", "chiller_edificio_1", "vipe_bombas_chiller", "chiller_edificio_3"}

VERDE_OSC, VERDE, VERDE_MED, VERDE_CLARO = "#14342B", "#4D816E", "#6CA893", "#BEE6DB"
GRIS, GRIS_CLARO, GRIS_PIE = "#7F807F", "#BFBFBF", "#595959"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8.5, "mathtext.fontset": "stix", "axes.edgecolor": GRIS,
    "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300,
})

NOMBRES = {   # etiqueta generica (codigo y uso); correspondencia interna en tablas/tabla_correspondencia.tex
    "chiller_edificio_3": "C1 Agua helada", "chiller_edificio_1": "C2 Agua helada", "chiller_rectoria": "C3 Agua helada",
    "casa_maquinas_4": "C4 Casa de máquinas", "vipe_bombas_chiller": "C5 Bombas y chiller", "vipe_uma": "C6 UMA",
    "edificio_1": "E1 Uso mixto", "edificio_3": "E2 Uso mixto", "aulas_edificio_4": "E3 Aulas",
    "rectoria": "E4 Administrativo y auditorio", "vipe_edificio": "E5 Administrativo", "facilidades": "E6 Servicios",
    "ditic": "E7 Centro de datos y oficinas", "investigacion_eli": "E8 Investigación", "laboratorio_docentes": "E9 Laboratorio",
    "cafeteria_central": "E10 Cafetería",
}
GRUPO = {"climatizacion": "Climatización", "edificio": "Edificio"}


# ------------------------------------------------------------------ lectura
def num(s):
    return pd.to_numeric(s, errors="coerce")


def leer_fluke(ruta):
    d = pd.read_csv(ruta, sep=";", encoding="latin-1", low_memory=False)
    t = pd.to_datetime(d.iloc[:, 0], errors="coerce")
    out = pd.DataFrame(index=t)
    for k, f in enumerate("ABC"):
        out[f"I_{f}"] = num(d[f"Irms_{f}_avg"]).values
        out[f"THD_{f}"] = num(d[f"Ithd_{f}_avg"]).values
        out[f"I1M_{f}"] = num(d[f"Irms_Fundamental_{f}_avg"]).values   # fundamental medida (control)
    vthd = "Vthd_AN_avg" if "Vthd_AN_avg" in d else "Vthd_AB_avg"
    out["THDV"] = num(d[vthd]).values
    out["IN"] = num(d["Irms_N_avg"]).values if "Irms_N_avg" in d else np.nan
    return out


def leer_pqbox(ruta):
    sep = "\t" if "\t" in open(ruta, encoding="latin-1").readline() else ";"
    d = pd.read_csv(ruta, sep=sep, encoding="latin-1", low_memory=False)
    t = pd.to_datetime(d["Fecha"] + " " + d["Hora"], format="%d.%m.%Y %H:%M:%S.%f", errors="coerce")
    out = pd.DataFrame(index=t)
    for k, f in enumerate("ABC", start=1):
        out[f"I_{f}"] = num(d[f"IL{k}_[A]"]).values
        out[f"THD_{f}"] = num(d[f"THD_I{k}_[%]"]).values
        out[f"IHA_{f}"] = num(d[f"THD_(A)_I{k}_[A]"]).values   # corriente armonica exportada (control)
    out["THDV"] = num(d["THDL1_[%]"]).values
    out["IN"] = num(d["I_Neutral_[A]"]).values if "I_Neutral_[A]" in d else np.nan
    return out


def preparar(d):
    """Agregacion de 10 min y magnitudes trifasicas."""
    d = d[d.index.notna()].sort_index()
    for f in "ABC":
        thd = d[f"THD_{f}"] / 100
        d[f"I1_{f}"] = d[f"I_{f}"] / np.sqrt(1 + thd ** 2)
        d[f"IH_{f}"] = d[f"I1_{f}"] * thd
    cuad = [c for c in d if c.startswith(("I_", "I1_", "IH_", "IHA_", "I1M_", "IN"))]
    lin = ["THDV"]
    g = d.resample(INTERVALO, label="left", closed="left")
    a = np.sqrt((d[cuad] ** 2).resample(INTERVALO, label="left", closed="left").mean())
    a[lin] = g[lin].mean()
    a = a.dropna(subset=["I1_A", "IH_A"])
    a["I"] = np.sqrt((a[["I_A", "I_B", "I_C"]] ** 2).mean(axis=1))
    a["I1"] = np.sqrt((a[["I1_A", "I1_B", "I1_C"]] ** 2).mean(axis=1))
    a["IH"] = np.sqrt((a[["IH_A", "IH_B", "IH_C"]] ** 2).mean(axis=1))
    a["THD"] = a["IH"] / a["I1"] * 100
    il = a["I"].quantile(0.95)
    a["IL"] = il
    a["carga"] = a["I1"] / il
    a["TDD"] = a["IH"] / il * 100
    a["IN_I"] = a["IN"] / a["I"] if "IN" in a else np.nan
    return a[a["I1"] >= UMBRAL_OPERACION * il]


# ------------------------------------------------------------------ estadistica
def indices_bloques(n, rng, bloque=BLOQUE):
    b = min(bloque, max(2, n // 5))
    nb = int(np.ceil(n / b))
    return (rng.integers(0, n - b + 1, size=nb)[:, None] + np.arange(b)).ravel()[:n]


def spearman_ic(x, y, rng):
    x, y = np.asarray(x), np.asarray(y)
    rho = stats.spearmanr(x, y).statistic
    bs = [stats.spearmanr(x[i], y[i]).statistic for i in (indices_bloques(len(x), rng) for _ in range(N_BOOT // 2))]
    return rho, *np.nanpercentile(bs, [5, 95])


def beta_ic(i1, ih, rng):
    lx, ly = np.log(np.asarray(i1)), np.log(np.asarray(ih))
    ok = np.isfinite(lx) & np.isfinite(ly)
    lx, ly = lx[ok], ly[ok]
    b, a = np.polyfit(lx, ly, 1)
    r2 = np.corrcoef(lx, ly)[0, 1] ** 2
    bs = []
    for _ in range(N_BOOT):
        i = indices_bloques(len(lx), rng)
        bs.append(np.polyfit(lx[i], ly[i], 1)[0])
    ts = stats.theilslopes(ly, lx)[0]
    med = np.median(lx)
    b_inf = np.polyfit(lx[lx <= med], ly[lx <= med], 1)[0]
    b_sup = np.polyfit(lx[lx > med], ly[lx > med], 1)[0]
    return dict(beta=b, alfa=a, b_lo=np.percentile(bs, 5), b_hi=np.percentile(bs, 95), R2=r2,
                beta_ts=ts, beta_inf=b_inf, beta_sup=b_sup)


def cliff_delta(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return (np.sign(a[:, None] - b[None, :])).mean()


def resumir_punto(p, a, rng):
    dias = (a.index.max() - a.index.min()).total_seconds() / 86400
    q = a["carga"].quantile([0.05, 0.95])
    baja = a[a["carga"] <= a["carga"].quantile(0.20)]
    alta = a[a["carga"] >= a["carga"].quantile(0.80)]
    r = dict(id=p.id, nombre=NOMBRES[p.id], grupo=GRUPO[p.uso], equipo=p.equipo.replace("A-Eberle ", ""),
             n=len(a), dias=dias, IL=a["IL"].iloc[0], carga_p05=q.iloc[0], carga_p95=q.iloc[1],
             rango=a["I1"].quantile(0.95) / a["I1"].quantile(0.05),
             THD_med=a["THD"].median(), THD_p95=a["THD"].quantile(0.95),
             TDD_med=a["TDD"].median(), TDD_p95=a["TDD"].quantile(0.95), IH_p95=a["IH"].quantile(0.95),
             THD_baja=baja["THD"].median(), THD_alta=alta["THD"].median(),
             TDD_baja=baja["TDD"].median(), TDD_alta=alta["TDD"].median(),
             IH_baja=baja["IH"].median(), IH_alta=alta["IH"].median(),
             THDV_p95=a["THDV"].quantile(0.95), IN_I=a["IN_I"].median())
    r["rho_THD"], r["rho_THD_lo"], r["rho_THD_hi"] = spearman_ic(a["carga"], a["THD"], rng)
    r["rho_IH"], r["rho_IH_lo"], r["rho_IH_hi"] = spearman_ic(a["carga"], a["IH"], rng)
    if dias >= DIAS_MIN:
        r.update(beta_ic(a["I1"], a["IH"], rng))
        # beta por fase (robustez)
        bf = [np.polyfit(np.log(a[f"I1_{f}"]), np.log(a[f"IH_{f}"]), 1)[0] for f in "ABC"]
        r["beta_fase_min"], r["beta_fase_max"] = min(bf), max(bf)
        # sensibilidad al umbral de operacion
        for u in (0.05, 0.20):
            s = a[a["I1"] >= u * a["IL"]]
            r[f"beta_u{int(u * 100)}"] = np.polyfit(np.log(s["I1"]), np.log(s["IH"]), 1)[0]
    if "I1M_A" in a and a["I1M_A"].notna().any():
        thd_f = np.sqrt(np.clip((a["I_A"] / a["I1M_A"]) ** 2 - 1, 0, None)) * 100
        r["err_THD_fluke"] = (thd_f - a["IH_A"] / a["I1_A"] * 100).abs().median()
    if "beta" in r:
        r["dbeta"] = r["beta_sup"] - r["beta_inf"]
        r["robusto"] = bool(r["rango"] >= 2.0 and r["R2"] >= 0.5 and abs(r["beta"] - r["beta_ts"]) < 0.15)
    # control de consistencia en el PQ-Box: Ih calculada frente a Ih exportada
    if "IHA_A" in a and a["IHA_A"].notna().any():
        r["err_IH_pqbox"] = ((a["IH_A"] - a["IHA_A"]) / a["IHA_A"]).abs().median() * 100
    return r


def perfil_horario(a):
    lab = a[a.index.dayofweek < 5]
    return lab.groupby(lab.index.hour)[["THD", "TDD", "carga"]].median()


# ------------------------------------------------------------------ figuras
def guardar(fig, ruta):
    fig.savefig(ruta, bbox_inches="tight")
    plt.close(fig)


def fig_curvas(series, res, ruta):
    orden = res.sort_values(["grupo", "beta"], na_position="last")["id"].tolist()
    fig, axs = plt.subplots(4, 4, figsize=(7.1, 6.6))
    for ax, pid in zip(axs.flat, orden):
        a = series[pid]
        b = pd.qcut(a["carga"], 10, duplicates="drop")
        g = a.groupby(b, observed=True)[["carga", "THD", "TDD"]].median()
        ax.plot(g["carga"] * 100, g["THD"], color=VERDE_OSC, marker="o", ms=2.5, lw=1.0, label="THD")
        ax.plot(g["carga"] * 100, g["TDD"], color=VERDE_MED, marker="s", ms=2.5, lw=1.0, ls="--", label="TDD")
        r = res.set_index("id").loc[pid]
        tb = "" if pd.isna(r.get("beta")) else rf"  $\beta$={r['beta']:.2f}"
        ax.set_title(f"{r['nombre']}{tb}", fontsize=7.5, color=VERDE_OSC if r["grupo"] == "Climatización" else "black")
        ax.tick_params(labelsize=6.5)
        ax.grid(color=GRIS_CLARO, lw=0.3)
        ax.set_ylim(bottom=0)
    for ax in axs[-1]:
        ax.set_xlabel("Carga (% de $I_L$)", fontsize=7)
    for ax in axs[:, 0]:
        ax.set_ylabel("%", fontsize=7)
    axs[0, 0].legend(frameon=False, fontsize=6.5, loc="upper right")
    fig.tight_layout(h_pad=0.6, w_pad=0.4)
    guardar(fig, ruta)


def fig_loglog(series, res, ids, ruta):
    fig, axs = plt.subplots(1, len(ids), figsize=(7.1, 2.2))
    for ax, pid in zip(axs, ids):
        a = series[pid]
        r = res.set_index("id").loc[pid]
        ax.scatter(a["I1"], a["IH"], s=1.5, color=VERDE_MED, alpha=0.35, lw=0)
        x = np.linspace(a["I1"].min(), a["I1"].max(), 50)
        ax.plot(x, np.exp(r["alfa"]) * x ** r["beta"], color=VERDE_OSC, lw=1.1)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_title(f"{r['nombre']}\n" + rf"$\beta$ = {r['beta']:.2f}, $R^2$ = {r['R2']:.2f}", fontsize=7.5)
        ax.set_xlabel("$I_1$ (A)", fontsize=7)
        ax.tick_params(labelsize=6.5, which="both")
        ax.grid(color=GRIS_CLARO, lw=0.3, which="both")
    axs[0].set_ylabel("$I_H$ (A)", fontsize=7)
    fig.tight_layout(w_pad=0.5)
    guardar(fig, ruta)


def fig_beta(res, ruta):
    r = res.dropna(subset=["beta"]).sort_values(["grupo", "beta"])
    fig, ax = plt.subplots(figsize=(3.45, 3.3))
    y = np.arange(len(r))
    col = [VERDE_OSC if g == "Climatización" else VERDE_MED for g in r["grupo"]]
    mk = ["o" if q >= 0.5 else "o" for q in r["R2"]]
    for yi, (_, s), c in zip(y, r.iterrows(), col):
        ax.plot([s.b_lo, s.b_hi], [yi, yi], color=c, lw=1.4)
        ax.scatter(s.beta, yi, color=c if s.robusto else "white", edgecolor=c, s=18, zorder=3, lw=1.0)
    ax.axvline(1, color=GRIS, ls=":", lw=0.9)
    ax.set_yticks(y, r["nombre"], fontsize=7)
    ax.set_xlabel(r"Exponente de crecimiento armónico $\beta$")
    ax.grid(axis="x", color=GRIS_CLARO, lw=0.3)
    n_cl = (r["grupo"] == "Climatización").sum()
    ax.axhline(n_cl - 0.5, color=GRIS_CLARO, lw=0.8)
    ax.text(ax.get_xlim()[1], 0, "Climatización", ha="right", va="center", fontsize=7, color=VERDE_OSC)
    ax.text(ax.get_xlim()[1], n_cl, "Edificios", ha="right", va="center", fontsize=7, color=VERDE)
    guardar(fig, ruta)


def fig_rankings(res, ruta):
    r = res.copy()
    ind = [("THD_p95", r"$THD_I$ P95"), ("TDD_p95", "TDD P95"), ("IH_p95", r"$I_H$ P95 (A)")]
    for c, _ in ind:
        r[f"rk_{c}"] = r[c].rank(ascending=False)
    fig, ax = plt.subplots(figsize=(3.45, 3.3))
    xs = np.arange(len(ind))
    for _, s in r.iterrows():
        c = VERDE_OSC if s.grupo == "Climatización" else VERDE_MED
        ax.plot(xs, [s[f"rk_{k}"] for k, _ in ind], color=c, lw=0.9, marker="o", ms=3)
        ax.text(xs[-1] + 0.08, s[f"rk_{ind[-1][0]}"], s.nombre, fontsize=6, va="center")
    ax.set_xticks(xs, [e for _, e in ind], fontsize=7)
    ax.invert_yaxis()
    ax.set_ylabel("Posición (1 = más crítico)")
    ax.set_xlim(-0.2, len(ind) - 0.2 + 0.9)
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="x", length=0)
    guardar(fig, ruta)


def fig_perfil(series, res, ids, ruta):
    fig, axs = plt.subplots(1, len(ids), figsize=(7.1, 2.1), sharey=False)
    for ax, pid in zip(axs, ids):
        p = perfil_horario(series[pid])
        r = res.set_index("id").loc[pid]
        ax.plot(p.index, p["THD"], color=VERDE_OSC, lw=1.1, label="THD")
        ax.plot(p.index, p["TDD"], color=VERDE_MED, lw=1.1, ls="--", label="TDD")
        ax2 = ax.twinx()
        ax2.fill_between(p.index, p["carga"] * 100, color=GRIS_CLARO, alpha=0.35, lw=0)
        ax2.set_ylim(0, 300); ax2.set_yticks([])
        ax2.spines["right"].set_visible(False); ax2.spines["top"].set_visible(False)
        ax.set_zorder(ax2.get_zorder() + 1); ax.patch.set_visible(False)
        ax.set_title(r["nombre"], fontsize=7.5)
        ax.set_xlabel("Hora (día hábil)", fontsize=7)
        ax.set_xticks([0, 6, 12, 18, 23])
        ax.tick_params(labelsize=6.5)
        ax.grid(color=GRIS_CLARO, lw=0.3)
        ax.set_ylim(bottom=0)
    axs[0].set_ylabel("%", fontsize=7)
    axs[0].legend(frameon=False, fontsize=6.5)
    fig.tight_layout(w_pad=0.6)
    guardar(fig, ruta)


# ------------------------------------------------------------------ tablas LaTeX
def f(x, d=2):
    return "--" if pd.isna(x) else f"{x:.{d}f}".replace("-", "$-$")


def tabla_puntos(res, ruta):
    lin = [r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{@{}llrrrrrrrr@{}}", r"\toprule",
           r"\textbf{Punto} & \textbf{Equipo} & \textbf{$S_T$ (kVA)} & \textbf{Días} & \textbf{$n$} & \textbf{$I_L$ (A)} & "
           r"\textbf{Carga P5--P95 (\%)} & \textbf{$THD_I$ med. (\%)} & \textbf{$THD_V$ P95 (\%)} & \textbf{$I_N/I$} \\",
           r"\midrule"]
    for g, sub in res.groupby("grupo", sort=False, observed=True):
        lin.append(rf"\multicolumn{{10}}{{@{{}}l}}{{\textit{{{g}}}}} \\")
        for _, s in sub.iterrows():
            kva = TRANSFORMADOR.get(s.id, (None, None, None))[1]
            lin.append(f"{s.nombre} & {s.equipo} & {kva if kva else '--'} & {s.dias:.1f} & {s.n} & {s.IL:.0f} & "
                       f"{s.carga_p05 * 100:.0f}--{s.carga_p95 * 100:.0f} & {f(s.THD_med, 1)} & {f(s.THDV_p95, 2)} & {f(s.IN_I, 2)} \\\\")
    lin += [r"\bottomrule", r"\end{tabular}}"]
    ruta.write_text("\n".join(lin), encoding="utf-8")


def tabla_resultados(res, ruta):
    lin = [r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{@{}lrrrrrrrrr@{}}", r"\toprule",
           r"\textbf{Punto} & \textbf{$P_{95}/P_5$} & \textbf{$\rho_{THD}$} & \textbf{$\rho_{I_H}$} & \textbf{$THD_I$ baja/alta (\%)} & "
           r"\textbf{TDD baja/alta (\%)} & \textbf{$\beta$ [IC 90 \%]} & \textbf{$R^2$} & \textbf{$\beta$ por fase} & \textbf{$\beta_{inf}$/$\beta_{sup}$} \\",
           r"\midrule"]
    for g, sub in res.groupby("grupo", sort=False, observed=True):
        lin.append(rf"\multicolumn{{10}}{{@{{}}l}}{{\textit{{{g}}}}} \\")
        for _, s in sub.sort_values("beta", na_position="last").iterrows():
            if pd.isna(s.get("beta")):
                bt, fa, bb = "--", "--", "--"
            else:
                marca = "" if s.robusto else r"$^{\dagger}$"
                bt = f"{f(s.beta)}{marca} [{f(s.b_lo)}, {f(s.b_hi)}]"
                fa = f"{f(s.beta_fase_min)}--{f(s.beta_fase_max)}"
                bb = f"{f(s.beta_inf)}/{f(s.beta_sup)}"
            lin.append(f"{s.nombre} & {f(s.rango, 1)} & {f(s.rho_THD)} & {f(s.rho_IH)} & {f(s.THD_baja, 1)}/{f(s.THD_alta, 1)} & "
                       f"{f(s.TDD_baja, 1)}/{f(s.TDD_alta, 1)} & {bt} & {f(s.get('R2'))} & {fa} & {bb} \\\\")
    lin += [r"\bottomrule", r"\end{tabular}}",
            r"\par\vspace{2pt}\parbox{0.95\textwidth}{\footnotesize $P_{95}/P_5$: relación entre los percentiles 95 y 5 de $I_1$ (rango de carga). "
            r"$\rho$: coeficiente de Spearman con el nivel de carga. Baja y alta: mediana en el quintil inferior y superior de carga. "
            r"$\beta$: pendiente de $\ln I_H$ frente a $\ln I_1$ con las tres fases agregadas; IC por \textit{bootstrap} de bloques de 12~h. "
            r"$^{\dagger}$: estimación no robusta ($P_{95}/P_5 < 2$, $R^2 < 0.5$ o diferencia con Theil-Sen $\geq 0.15$). "
            r"$\beta_{inf}$ y $\beta_{sup}$: pendiente en la mitad inferior y superior del rango de $I_1$. "
            r"--: registro de menos de 3~días.}"]
    ruta.write_text("\n".join(lin), encoding="utf-8")


def tabla_grupos(res, comp, ruta):
    lin = [r"\resizebox{\linewidth}{!}{%", r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
           r"\textbf{Indicador} & \textbf{Climatización} & \textbf{Edificios} & \textbf{$\delta$ de Cliff} & \textbf{$p$ (exacto)} \\",
           r"\midrule"]
    for k, et in [("beta", r"$\beta$"), ("dbeta", r"$\beta_{sup}-\beta_{inf}$"), ("rho_THD", r"$\rho_{THD}$"), ("THD_med", r"$THD_I$ mediano (\%)"),
                  ("TDD_med", r"TDD mediana (\%)"), ("IN_I", r"$I_N/I$")]:
        c = comp[k]
        cl = f"{f(c['med_cl'])} [{f(c['min_cl'])}, {f(c['max_cl'])}]" if c['n_cl'] > 1 else f"{f(c['med_cl'])} ($n$ = 1)"
        lin.append(f"{et} & {cl} & {f(c['med_ed'])} [{f(c['min_ed'])}, {f(c['max_ed'])}] & "
                   f"{f(c['delta'])} & {f(c['p'], 3)} \\\\")
    lin += [r"\bottomrule", r"\end{tabular}}",
            r"\par\vspace{2pt}\parbox{\linewidth}{\footnotesize Mediana [mínimo, máximo] por grupo. "
            r"$\delta$ de Cliff: probabilidad de que un valor de climatización supere a uno de edificios menos la inversa. "
            r"$p$: Mann-Whitney exacto bilateral. $I_N/I$ excluye los cuatro puntos de climatización de tres hilos, sin neutro.}"]
    ruta.write_text("\n".join(lin), encoding="utf-8")


# ------------------------------------------------------------------ principal
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("carpeta", type=Path)
    ap.add_argument("puntos", type=Path)
    ap.add_argument("--salida", type=Path, default=Path(".."))
    a = ap.parse_args()
    rng = np.random.default_rng(SEMILLA)
    (a.salida / "figuras").mkdir(parents=True, exist_ok=True)
    (a.salida / "tablas").mkdir(parents=True, exist_ok=True)

    puntos = pd.read_csv(a.puntos)
    series, filas = {}, []
    for p in puntos.itertuples():
        ruta = a.carpeta / p.archivo_original
        d = leer_fluke(ruta) if ruta.suffix == ".txt" else leer_pqbox(ruta)
        s = preparar(d)
        if p.id in TRES_HILOS:
            s["IN"] = np.nan
            s["IN_I"] = np.nan
        series[p.id] = s
        filas.append(resumir_punto(p, s, rng))
        print(f"{p.id}: {len(s)} intervalos")
    res = pd.DataFrame(filas)
    res["grupo"] = pd.Categorical(res["grupo"], ["Climatización", "Edificio"])
    res["orden"] = res["nombre"].str.extract(r"^[CE](\d+)")[0].astype(int)
    res = res.sort_values(["grupo", "orden"]).reset_index(drop=True)

    # comparacion entre grupos
    comp = {}
    res["beta_rob"] = res["beta"].where(res["robusto"] == True)
    for k in ["beta", "beta_rob", "dbeta", "rho_THD", "THD_med", "TDD_med", "IN_I"]:
        cl = res.loc[res.grupo == "Climatización", k].dropna().values.astype(float)
        ed = res.loc[res.grupo == "Edificio", k].dropna().values.astype(float)
        p = stats.mannwhitneyu(cl, ed, alternative="two-sided", method="exact").pvalue
        comp[k] = dict(med_cl=np.median(cl), min_cl=cl.min(), max_cl=cl.max(), med_ed=np.median(ed),
                       min_ed=ed.min(), max_ed=ed.max(), delta=cliff_delta(cl, ed), p=p, n_cl=len(cl), n_ed=len(ed))
    # concordancia de rankings
    tau = {}
    for x, y in [("THD_p95", "IH_p95"), ("THD_p95", "TDD_p95"), ("TDD_p95", "IH_p95")]:
        tau[f"{x}~{y}"] = stats.kendalltau(res[x], res[y]).statistic
    # dispersion dentro de edificios frente a diferencia entre grupos (H3)
    bv = res.dropna(subset=["beta"])
    disp = dict(iqr_cl=stats.iqr(bv.loc[bv.grupo == "Climatización", "beta"]),
                iqr_ed=stats.iqr(bv.loc[bv.grupo == "Edificio", "beta"]),
                dif_med=comp["beta"]["med_ed"] - comp["beta"]["med_cl"],
                n_beta_mayor_1=int(((bv.grupo == "Edificio") & (bv.b_lo > 1)).sum()),
                n_beta_menor_1=int((bv.b_hi < 1).sum()))

    res.to_csv(a.salida / "tablas" / "resultados_por_punto.csv", index=False, float_format="%.4f")
    pd.DataFrame(comp).T.to_csv(a.salida / "tablas" / "comparacion_grupos.csv", float_format="%.4f")
    pd.Series({**tau, **disp}).to_csv(a.salida / "tablas" / "indicadores_globales.csv", header=["valor"])

    tabla_puntos(res, a.salida / "tablas" / "tabla_puntos.tex")
    tabla_resultados(res, a.salida / "tablas" / "tabla_resultados.tex")
    tabla_grupos(res, comp, a.salida / "tablas" / "tabla_grupos.tex")

    fig_curvas(series, res, a.salida / "figuras" / "fig_curvas_carga.png")
    fig_loglog(series, res, ["chiller_rectoria", "vipe_bombas_chiller", "vipe_edificio", "edificio_3"],
               a.salida / "figuras" / "fig_loglog.png")
    fig_beta(res, a.salida / "figuras" / "fig_beta.png")
    fig_rankings(res, a.salida / "figuras" / "fig_rankings.png")
    fig_perfil(series, res, ["chiller_rectoria", "vipe_edificio", "edificio_3"], a.salida / "figuras" / "fig_perfil.png")

    pd.set_option("display.width", 250)
    cols = ["nombre", "grupo", "n", "dias", "rango", "THD_baja", "THD_alta", "TDD_baja", "TDD_alta", "rho_THD",
            "rho_THD_lo", "rho_THD_hi", "rho_IH", "beta", "b_lo", "b_hi", "R2", "beta_ts", "beta_inf", "beta_sup",
            "beta_fase_min", "beta_fase_max", "beta_u5", "beta_u20", "THDV_p95", "IN_I", "TDD_p95", "IH_p95", "err_IH_pqbox"]
    print(res[[c for c in cols if c in res]].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(pd.DataFrame(comp).T.to_string(float_format=lambda x: f"{x:.3f}"))
    print(tau, disp)


if __name__ == "__main__":
    main()
