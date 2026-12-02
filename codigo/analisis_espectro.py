# -*- coding: utf-8 -*-
"""
Composicion armonica por orden y exponente de crecimiento por armonico.

Autor: Ing. Irving Nieto - Universidad Tecnologica de Panama
Uso:
    python analisis_espectro.py CARPETA_CSV CARPETA_ESPECTROS PUNTOS.csv ESPECTROS.csv --salida ..

Lee las exportaciones con armonicos de corriente por orden (Fluke 1775: Iharm_Hxx;
PQ-Box: Hh_Ip_[A]) de los ordenes 1 a 25, verifica que correspondan a la misma
campana del analisis principal y calcula:
  - fraccion de la corriente armonica debida a armonicos triples (3, 9, 15, 21)
    y a los ordenes 5 y 7;
  - exponente de crecimiento beta_h de los armonicos 3, 5 y 7 (I_h = a I1^beta_h);
  - fraccion del valor eficaz del neutro debida a armonicos triples.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import analisis_armonicos as aa

ORDENES = list(range(1, 26))
TRIPLES = [3, 9, 15, 21]
FASES = ["A", "B", "C"]
MIN_RELATIVO = 0.005        # beta_h solo si la mediana de I_h supera 0.5 % de I1
N_BOOT = 1000
DESPLAZA = {"E10": (-14, 3), "E9": (3, 3), "E3": (3, -8), "E7": (-9, 5), "E6": (-10, 5), "C4": (-12, -3),
            "C6": (3, 2), "E4": (4, -8), "E1": (-12, 3), "E8": (3, 2), "E5": (-12, 3), "E2": (3, 2), "C1": (3, 2)}


def leer_espectro(ruta):
    if ruta.suffix == ".txt":
        d = pd.read_csv(ruta, sep=";", encoding="latin-1", low_memory=False)
        t = pd.to_datetime(d.iloc[:, 0], errors="coerce")
        col = lambda h, p: f"Iharm_H{h:02d}_{p}_avg"
    else:
        sep = "\t" if "\t" in open(ruta, encoding="latin-1").readline() else ";"
        d = pd.read_csv(ruta, sep=sep, encoding="latin-1", low_memory=False)
        t = pd.to_datetime(d["Fecha"] + " " + d["Hora"], format="%d.%m.%Y %H:%M:%S.%f", errors="coerce")
        mapa = {"A": "1", "B": "2", "C": "3", "N": "N"}
        col = lambda h, p: f"H{h}_I{mapa[p]}_[A]"
    out = pd.DataFrame(index=t)
    for p in FASES + ["N"]:
        for h in ORDENES:
            c = col(h, p)
            out[f"h{h}_{p}"] = pd.to_numeric(d[c], errors="coerce").values if c in d else np.nan
    out = out[out.index.notna()].sort_index()
    return np.sqrt((out ** 2).resample(aa.INTERVALO, label="left", closed="left").mean()).dropna(subset=["h1_A"])


def trifasico(e, h):
    return np.sqrt((e[[f"h{h}_{p}" for p in FASES]] ** 2).mean(axis=1))


def beta_simple(i1, ih, rng):
    ok = (i1 > 0) & (ih > 0)
    lx, ly = np.log(i1[ok].values), np.log(ih[ok].values)
    b = np.polyfit(lx, ly, 1)[0]
    r2 = np.corrcoef(lx, ly)[0, 1] ** 2
    bs = [np.polyfit(lx[i], ly[i], 1)[0] for i in (aa.indices_bloques(len(lx), rng) for _ in range(N_BOOT))]
    return b, *np.percentile(bs, [5, 95]), r2


def analizar(pid, e, ref, rng):
    i1 = trifasico(e, 1)
    ih = {h: trifasico(e, h) for h in ORDENES[1:]}
    ih2 = sum(v ** 2 for v in ih.values())
    itot = np.sqrt(i1 ** 2 + ih2)
    m = i1 >= aa.UMBRAL_OPERACION * itot.quantile(0.95)
    i1, ih2 = i1[m], ih2[m]
    ih = {h: v[m] for h, v in ih.items()}
    r = dict(id=pid, n_esp=int(m.sum()))
    # verificacion contra la corriente armonica del analisis principal (derivada del THD)
    j = pd.concat([np.sqrt(ih2).rename("esp"), ref["IH"].rename("thd")], axis=1, join="inner").dropna()
    r["solape"] = len(j) / max(len(ref), 1)
    if len(j) > 50:
        r["razon_esp_thd"] = (j["esp"] / j["thd"]).median()
        r["corr_esp_thd"] = j.corr().iloc[0, 1]
    r["frac_triples"] = (sum(ih[h] ** 2 for h in TRIPLES) / ih2).median()
    r["frac_5_7"] = ((ih[5] ** 2 + ih[7] ** 2) / ih2).median()
    r["orden_dom"] = int(max(ORDENES[1:], key=lambda h: ih[h].median()))
    for h in (3, 5, 7):
        if (ih[h] / i1).median() >= MIN_RELATIVO:
            r[f"b{h}"], r[f"b{h}_lo"], r[f"b{h}_hi"], r[f"r2_{h}"] = beta_simple(i1, ih[h], rng)
            hab = i1.index.dayofweek < 5
            if hab.sum() > 144 and (~hab).sum() > 144:
                r[f"b{h}_hab"] = np.polyfit(np.log(i1[hab]), np.log(ih[h][hab]), 1)[0]
                r[f"b{h}_fds"] = np.polyfit(np.log(i1[~hab]), np.log(ih[h][~hab]), 1)[0]
        else:
            r[f"b{h}"] = np.nan
    # neutro
    en = e.loc[m.index[m]]
    if en["h1_N"].notna().any() and en["h1_N"].median() > 0:
        n_tot = sum(en[f"h{h}_N"] ** 2 for h in ORDENES)
        r["neutro_triples"] = (sum(en[f"h{h}_N"] ** 2 for h in TRIPLES) / n_tot).median()
    # composicion en el quintil superior de carga (para la figura)
    alta = i1 >= i1.quantile(0.80)
    comp = {h: (ih[h][alta] ** 2).mean() for h in ORDENES[1:]}
    tot = sum(comp.values())
    r["comp"] = {k: v / tot for k, v in comp.items()}
    return r


def fig_composicion(t, ruta):
    grupos = [("3", [3]), ("5", [5]), ("7", [7]), ("9, 15, 21", [9, 15, 21]), ("11, 13", [11, 13]),
              ("Otros", [h for h in ORDENES[1:] if h not in (3, 5, 7, 9, 15, 21, 11, 13)])]
    colores = ["#14342B", "#4D816E", "#6CA893", "#31836C", "#BEE6DB", "#BFBFBF"]
    t = t.sort_values(["grupo", "frac_triples"], ascending=[True, False])
    fig, axs = plt.subplots(1, 2, figsize=(7.1, 3.0), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axs[0]
    y = np.arange(len(t))
    izq = np.zeros(len(t))
    for (et, hs), c in zip(grupos, colores):
        v = np.array([sum(r[h] for h in hs) for r in t["comp"]]) * 100
        ax.barh(y, v, left=izq, color=c, edgecolor="white", lw=0.4, label=et, height=0.75)
        izq += v
    ax.set_yticks(y, t["nombre"], fontsize=6.8)
    ax.invert_yaxis()
    ax.set_xlabel(r"Contribución a $I_H^2$ en carga alta (%)", fontsize=7.5)
    ax.set_xlim(0, 100)
    ax.legend(title="Orden", fontsize=6.3, title_fontsize=6.5, frameon=False, ncol=3, loc="upper center",
              bbox_to_anchor=(0.45, 1.20))
    n_cl = (t["grupo"] == "Climatización").sum()
    ax.axhline(n_cl - 0.5, color="#7F807F", lw=0.8)
    ax.tick_params(axis="x", labelsize=6.5)
    ax = axs[1]
    for g, c, mk in [("Climatización", "#14342B", "s"), ("Edificio", "#6CA893", "o")]:
        s = t[(t["grupo"] == g) & t["b3"].notna() & t["b5"].notna()]
        ax.scatter(s["b5"], s["b3"], color=c, marker=mk, s=18, label=g, zorder=3)
        for _, q in s.iterrows():
            cod = q["nombre"].split()[0]
            dx, dy = DESPLAZA.get(cod, (3, 2))
            ax.annotate(cod, (q["b5"], q["b3"]), fontsize=6, xytext=(dx, dy), textcoords="offset points")
    lim = [min(t["b3"].min(), t["b5"].min(), 0) - 0.1, max(t["b3"].max(), t["b5"].max(), 1.2) + 0.1]
    ax.plot(lim, lim, color="#BFBFBF", lw=0.8, ls="--")
    ax.axhline(1, color="#7F807F", lw=0.7, ls=":"); ax.axvline(1, color="#7F807F", lw=0.7, ls=":")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel(r"$\beta_5$", fontsize=7.5); ax.set_ylabel(r"$\beta_3$", fontsize=7.5)
    ax.tick_params(labelsize=6.5)
    ax.legend(fontsize=6.3, frameon=False, loc="upper left")
    ax.grid(color="#BFBFBF", lw=0.3)
    fig.tight_layout(w_pad=0.8)
    fig.savefig(ruta, bbox_inches="tight", dpi=300)
    plt.close(fig)


def tabla(t, ruta):
    f = aa.f
    lin = [r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{@{}lrrrrrrrr@{}}", r"\toprule",
           r"\textbf{Punto} & \textbf{Orden dom.} & \textbf{Triples (\%)} & \textbf{5.\textsuperscript{o} y 7.\textsuperscript{o} (\%)} & "
           r"\textbf{$\beta_3$ [IC 90 \%]} & \textbf{$\beta_5$ [IC 90 \%]} & \textbf{$\beta_7$} & "
           r"\textbf{Neutro triples (\%)} & \textbf{$I_H^{esp}/I_H^{THD}$} \\", r"\midrule"]
    for g in ["Climatización", "Edificio"]:
        sub = t[t.grupo == g].sort_values("frac_triples", ascending=False)
        if sub.empty:
            continue
        lin.append(rf"\multicolumn{{9}}{{@{{}}l}}{{\textit{{{g}}}}} \\")
        for _, s in sub.iterrows():
            bb = lambda h: "--" if pd.isna(s.get(f"b{h}")) else f"{f(s[f'b{h}'])} [{f(s[f'b{h}_lo'])}, {f(s[f'b{h}_hi'])}]"
            lin.append(f"{s.nombre} & {s.orden_dom} & {f(s.frac_triples * 100, 1)} & {f(s.frac_5_7 * 100, 1)} & "
                       f"{bb(3)} & {bb(5)} & {f(s.get('b7'))} & {f(s.get('neutro_triples', np.nan) * 100, 1)} & "
                       f"{f(s.get('razon_esp_thd'), 3)} \\\\")
    lin += [r"\bottomrule", r"\end{tabular}}",
            r"\par\vspace{2pt}\parbox{0.95\textwidth}{\footnotesize Órdenes 2 a 25, magnitudes trifásicas. "
            r"Triples: armónicos 3, 9, 15 y 21; porcentajes sobre $I_H^2$ (mediana de los intervalos). "
            r"$\beta_h$: pendiente de $\ln I_h$ frente a $\ln I_1$; IC por \textit{bootstrap} de bloques de 12~h; "
            r"--: armónico menor que 0.5~\% de $I_1$ o punto sin neutro. Neutro triples: fracción del valor eficaz cuadrático del neutro. "
            r"$I_H^{esp}/I_H^{THD}$: razón mediana entre la corriente armónica de los espectros y la derivada del $THD_I$.}"]
    ruta.write_text("\n".join(lin), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("carpeta", type=Path)
    ap.add_argument("espectros_dir", type=Path)
    ap.add_argument("puntos", type=Path)
    ap.add_argument("espectros", type=Path)
    ap.add_argument("--salida", type=Path, default=Path(".."))
    a = ap.parse_args()
    rng = np.random.default_rng(aa.SEMILLA)
    puntos = pd.read_csv(a.puntos).set_index("id")
    esp = pd.read_csv(a.espectros).set_index("id")
    res = pd.read_csv(a.salida / "tablas" / "resultados_por_punto.csv").set_index("id")
    filas = []
    for pid, fila in esp.iterrows():
        if pd.isna(fila["archivo_espectro"]):
            print(pid, "sin espectro")
            continue
        p = puntos.loc[pid]
        ruta = a.carpeta / p.archivo_original
        ref = aa.preparar(aa.leer_fluke(ruta) if ruta.suffix == ".txt" else aa.leer_pqbox(ruta))
        e = leer_espectro(a.espectros_dir / fila["archivo_espectro"])
        r = analizar(pid, e, ref, rng)
        r.update(nombre=aa.NOMBRES[pid], grupo=aa.GRUPO[p.uso], beta=res.loc[pid, "beta"])
        if r["solape"] < 0.5:
            print(pid, f"ADVERTENCIA: solape con la campana principal {r['solape']:.0%}")
        filas.append(r)
        print(pid, "ok")
    t = pd.DataFrame(filas)
    t.drop(columns="comp").to_csv(a.salida / "tablas" / "espectro_por_punto.csv", index=False, float_format="%.4f")
    t["valido"] = (t["solape"] >= 0.5) & t["razon_esp_thd"].between(0.9, 1.1)
    for _, q in t[~t.valido].iterrows():
        print(f"EXCLUIDO {q['id']}: solape {q['solape']:.2f}, razon {q.get('razon_esp_thd', np.nan)}")
    t.drop(columns="comp").to_csv(a.salida / "tablas" / "espectro_por_punto.csv", index=False, float_format="%.4f")
    tabla(t[t.valido], a.salida / "tablas" / "tabla_espectro.tex")
    fig_composicion(t[t.valido].copy(), a.salida / "figuras" / "fig_espectro.png")
    pd.set_option("display.width", 250)
    cols = ["nombre", "grupo", "solape", "razon_esp_thd", "corr_esp_thd", "orden_dom", "frac_triples", "frac_5_7",
            "beta", "b3", "b3_lo", "b3_hi", "r2_3", "b5", "b5_lo", "b5_hi", "r2_5", "b7", "b3_hab", "b3_fds",
            "b5_hab", "b5_fds", "neutro_triples"]
    print(t[[c for c in cols if c in t]].to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
