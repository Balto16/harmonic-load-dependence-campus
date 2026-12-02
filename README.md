# Distorsión y emisión armónica de corriente frente al nivel de carga en 16 usos finales

Conjunto de datos del artículo *Dependencia de la distorsión y la emisión armónica de corriente respecto del nivel de carga en distintos usos finales de la energía* (I. Nieto, W. Cheng y A. Testa, Facultad de Ingeniería Eléctrica, Universidad Tecnológica de Panamá, 2026).

Contiene mediciones de campo de 16 tableros principales de baja tensión de un campus universitario en clima tropical, registradas con analizadores de calidad de energía Clase A (IEC 61000-4-30): seis puntos de climatización (C1 a C6) y diez edificios (E1 a E10).

## Contenido

| Ruta | Descripción |
|---|---|
| `puntos.csv` | Un registro por punto: código, uso, grupo, analizador, conexión, transformador, período, número de intervalos y corriente de referencia $I_L$. |
| `series_10min/` | Una serie de 10 min por punto (16 archivos). |
| `espectros_10min/` | Corrientes armónicas por orden, de 1 a 25, en intervalos de 10 min (13 archivos). |
| `codigo/` | Scripts de análisis en Python. |

Los puntos C2, C3 y C5 no tienen espectro por orden: el analizador, configurado en tres hilos, no exportó los armónicos de corriente individuales.

## Nomenclatura de archivos

`<código>.csv`, por ejemplo `E7.csv`. Los códigos C1 a C6 corresponden a climatización y E1 a E10 a edificios, igual que en el artículo; el uso de cada punto está en `puntos.csv`.

## Columnas de `series_10min/`

| Columna | Unidad | Descripción |
|---|---|---|
| `inicio_intervalo` | fecha y hora local | Inicio del intervalo de 10 min (UTC−5). |
| `I_A`, `I_B`, `I_C` | A | Corriente eficaz por fase. |
| `I1_A`, `I1_B`, `I1_C` | A | Corriente fundamental por fase, $I_1 = I/\sqrt{1+THD_I^2}$. |
| `IH_A`, `IH_B`, `IH_C` | A | Corriente armónica por fase, $I_H = I_1 \cdot THD_I$ (órdenes 2 a 50). |
| `THDI_A`, `THDI_B`, `THDI_C` | % | Distorsión armónica total de corriente por fase, referida a la fundamental. |
| `IN` | A | Corriente de neutro; vacía en los puntos de tres hilos. |
| `THDV` | % | Distorsión armónica total de tensión de la fase A. |
| `I1_3f`, `IH_3f` | A | Magnitudes trifásicas: $\sqrt{\tfrac{1}{3}\sum_p x_p^2}$. |
| `THDI_3f` | % | $I_{H,3f} / I_{1,3f}$. |
| `carga_pu` | p.u. | Nivel de carga, $I_{1,3f} / I_L$, con $I_L$ en `puntos.csv`. |
| `TDD` | % | $I_{H,3f} / I_L$. Usa el percentil 95 del registro como $I_L$, no la demanda de 12 meses de IEEE 519. |
| `operando` | 0/1 | 1 si $I_{1,3f} \geq 0.10\,I_L$; el artículo analiza solo estos intervalos. |

## Columnas de `espectros_10min/`

`hNN_F`: corriente armónica de orden `NN` (01 a 25) en la fase `F` (A, B, C) o en el neutro (N), en amperios eficaces. `h01` es la componente fundamental.

## Procesamiento

Los registros originales (Fluke 1775 a 1 s, 10 s o 10 min; A-Eberle PQ-Box 150 y 300 a 10 min) se agregaron en intervalos de 10 min calculando el valor eficaz de cada magnitud de corriente dentro del intervalo. La corriente armónica calculada coincide con la exportada por los analizadores (diferencia mediana menor que 0.2 %).

## Reproducir los resultados

Con Python 3.10 o posterior y los paquetes de `requirements.txt`:

```
pip install -r requirements.txt
python codigo/reproducir_beta.py --datos .
```

El script calcula, para cada punto, los coeficientes de Spearman entre el nivel de carga y el $THD_I$ o la corriente armónica, y el exponente de crecimiento armónico $\beta$ ($I_H = a\,I_1^{\beta}$, regresión en escala logarítmica), con intervalo de confianza del 90 % por *bootstrap* de bloques de 12 h y la verificación de Theil-Sen. Reproduce los valores de la Tabla 4 del artículo.

Los demás scripts de `codigo/` son los usados en el artículo y leen las exportaciones originales de los analizadores, que no se incluyen por su tamaño.

## Cita

I. Nieto, W. Cheng y A. Testa, "Dependencia de la distorsión y la emisión armónica de corriente respecto del nivel de carga en distintos usos finales de la energía," Universidad Tecnológica de Panamá, 2026.
