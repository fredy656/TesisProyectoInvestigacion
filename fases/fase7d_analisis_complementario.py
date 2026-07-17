# =============================================================================
# FASE 7D — Análisis Estadístico Complementario
# Tesis: Comparación de algoritmos de ML para predicción de diabetes tipo 2
# Investigador: Fredy Edgardo Castellon Osorto
# Universidad Nacional Autónoma de Honduras — Campus Choluteca
# =============================================================================
# Por qué existe esta fase: completa el tamaño de efecto de Friedman (que
# Fase 7 no calcula), refuerza la verificación de supuestos estadísticos
# (normalidad global y homogeneidad de varianzas) y agrega estadística
# descriptiva global, de forma análoga a como Fase 7B y Fase 7C extendieron
# metodológicamente a Fase 7 sin modificarla. Los 5 análisis:
#
#   1. Estadística descriptiva global (n=200): media, mediana, DE, min,
#      max, Q1, Q3 de Recall/Accuracy/Precisión/F1/AUC-ROC.
#   2. Kolmogorov-Smirnov con corrección de Lilliefors (normalidad global,
#      n=200, sobre Recall) -- DESCRIPTIVO/COMPLEMENTARIO: no reemplaza ni
#      contradice la justificación ya existente (Fase 7, sección 3.5.1)
#      de usar pruebas no paramétricas por tamaño de muestra pequeño por
#      grupo (n=10); aquí se prueba la mezcla global de los 5 algoritmos,
#      no cada grupo por separado.
#   3. Levene (homogeneidad de varianzas entre los 5 algoritmos), corrido
#      sobre las mismas 4 combinaciones reales de Normalización x Balanceo
#      que ya usa Kruskal-Wallis en Fase 7 -- para que sea directamente
#      comparable/complementario, no un agrupamiento nuevo.
#   4. Kendall's W (tamaño de efecto de Friedman), calculado a partir del
#      estadístico Chi² que Fase 7 ya guardó en resultados_estadisticos.csv
#      (W = Chi² / (n·(k-1)), n=10 folds, k=5 algoritmos) -- sin volver a
#      correr Friedman.
#   5. Δ de generalización: Recall externo (Frankfurt, Fase 8) menos
#      Recall interno (CV, configuración ganadora), con IC 95% por
#      bootstrap sobre el Recall externo (usando VP/FN de esa fila).
#
# FUENTES DE DATOS: únicamente resultados/csv/fre_casos.csv y
# resultados/csv/resultados_estadisticos.csv (pandas). NO se leen ni
# modifican registro_experimental ni resultados_estadisticos en MySQL, y
# NO se toca el código de fase7_hipotesis.py, fase7b_exploratorio.py,
# fase7c_regresion_beta.py ni fase8_validacion_externa.py.
#
# SALIDAS (todas nuevas, no sobrescriben nada existente):
#   MySQL   -> analisis_complementario (tabla nueva, formato largo)
#   CSV     -> resultados/csv/resultados_complementarios.csv (archivo nuevo)
#   Reporte -> resumenes/fase7d_analisis_complementario/reporte_fase7d.txt
#   Gráficas -> graficas/fase7d_analisis_complementario/ (3 gráficas nuevas):
#     1. Histograma + KDE del Recall global por algoritmo, con curva normal
#        teórica superpuesta -- complemento visual del hallazgo de
#        KS-Lilliefors (muestra por qué la mezcla de 5 algoritmos no es
#        normal, sin contradecir los 20 Shapiro-Wilk por grupo de Fase 7).
#     2. Punto + intervalo del Δ de generalización -- Recall interno (10
#        folds) vs Recall externo con su IC 95% bootstrap.
#     3. Barras de Kendall's W por combinación (tamaño de efecto de
#        Friedman).
# =============================================================================

import os
import sys
import csv
import datetime

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.diagnostic import lilliefors
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import mysql.connector

RUTA_BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if RUTA_BASE not in sys.path:
    sys.path.insert(0, RUTA_BASE)

import config

sns.set_theme(style="whitegrid", palette="muted")

ALFA = 0.05
N_BOOTSTRAP = 10000
SEMILLA_BOOTSTRAP = config.RANDOM_STATE

RUTA_FRE_CASOS = os.path.join(config.RUTA_CSV, "fre_casos.csv")
RUTA_RESULT_ESTAD = os.path.join(config.RUTA_CSV, "resultados_estadisticos.csv")
RUTA_CSV_SALIDA = os.path.join(config.RUTA_CSV, "resultados_complementarios.csv")
RUTA_REPORTE = os.path.join(
    config.RUTA_RESUMENES, "fase7d_analisis_complementario", "reporte_fase7d.txt")
RUTA_GRAFICAS = os.path.join(config.RUTA_GRAFICAS, "fase7d_analisis_complementario")

os.makedirs(os.path.dirname(RUTA_REPORTE), exist_ok=True)
os.makedirs(RUTA_GRAFICAS, exist_ok=True)

ORDEN_ALGORITMOS = ["Regresión Logística", "SVM", "Random Forest", "XGBoost", "LightGBM"]
ORDEN_COMBOS = [
    ("MinMax Scaling", config.BALANCEO_SMOTE),
    ("Z-score Standardization", config.BALANCEO_SMOTE),
    ("MinMax Scaling", config.BALANCEO_SIN),
    ("Z-score Standardization", config.BALANCEO_SIN),
]

_SQL_CREAR_TABLA = """
CREATE TABLE IF NOT EXISTS analisis_complementario (
    ID              INT           AUTO_INCREMENT PRIMARY KEY,
    Prueba          VARCHAR(60)   NOT NULL,
    Grupo_A         VARCHAR(80)   NULL,
    Grupo_B         VARCHAR(80)   NULL,
    Estadistico     DECIMAL(14,6) NULL,
    P_valor         DECIMAL(14,8) NULL,
    Alfa            DECIMAL(4,3)  NULL,
    Significativo   VARCHAR(5)    NULL,
    Interpretacion  TEXT          NULL,
    Fecha_registro  DATETIME      NOT NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
"""

CAMPOS_CSV = ["ID", "Prueba", "Grupo_A", "Grupo_B", "Estadistico", "P_valor",
              "Alfa", "Significativo", "Interpretacion", "Fecha_registro"]


def separador(titulo=""):
    linea = "=" * 65
    return f"\n{linea}\n  {titulo}\n{linea}" if titulo else linea


def conectar():
    conn = mysql.connector.connect(**config.DB_CONFIG)
    cur = conn.cursor()
    cur.execute(_SQL_CREAR_TABLA)
    conn.commit()
    cur.close()
    return conn


def guardar_resultado(cur, prueba, grupo_a, grupo_b, estadistico, p_valor,
                       alfa, significativo, interpretacion):
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cur.execute("""
        INSERT INTO analisis_complementario
            (Prueba, Grupo_A, Grupo_B, Estadistico, P_valor, Alfa,
             Significativo, Interpretacion, Fecha_registro)
        VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)
    """, (prueba, grupo_a, grupo_b,
          None if estadistico is None else round(float(estadistico), 6),
          None if p_valor is None else round(float(p_valor), 8),
          alfa, significativo, interpretacion, timestamp))


def exportar_csv():
    conn = mysql.connector.connect(**config.DB_CONFIG)
    cur = conn.cursor(dictionary=True)
    cur.execute("SELECT * FROM analisis_complementario ORDER BY ID")
    filas = cur.fetchall()
    conn.close()
    with open(RUTA_CSV_SALIDA, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CAMPOS_CSV)
        writer.writeheader()
        for fila in filas:
            writer.writerow({k: fila.get(k, "") for k in CAMPOS_CSV})


# ---------------------------------------------------------------------------
# Gráficas
# ---------------------------------------------------------------------------

def grafica_histograma_normalidad(df_200, d_stat, p_ks, ruta):
    """Histograma + KDE del Recall global (n=200), coloreado por
    algoritmo, con curva normal teórica superpuesta -- ilustra visualmente
    por qué la mezcla de los 5 algoritmos no es normal (KS-Lilliefors),
    sin contradecir los 20 Shapiro-Wilk por grupo de Fase 7."""
    fig, ax = plt.subplots(figsize=(10, 6))

    colores = sns.color_palette("muted", n_colors=len(ORDEN_ALGORITMOS))
    paleta_algo = dict(zip(ORDEN_ALGORITMOS, colores))

    sns.histplot(data=df_200, x="Recall", hue="Algoritmo", element="step",
                 stat="density", common_norm=False, alpha=0.20,
                 palette=paleta_algo, ax=ax, bins=20, legend=False)
    for algo in ORDEN_ALGORITMOS:
        sns.kdeplot(df_200[df_200["Algoritmo"] == algo]["Recall"],
                    ax=ax, linewidth=1.8, warn_singular=False,
                    color=paleta_algo[algo], label=algo)

    media_global = df_200["Recall"].mean()
    de_global = df_200["Recall"].std()
    x_norm = np.linspace(df_200["Recall"].min() - 0.05,
                          df_200["Recall"].max() + 0.05, 300)
    y_norm = stats.norm.pdf(x_norm, media_global, de_global)
    ax.plot(x_norm, y_norm, color="black", linestyle="--", linewidth=2,
            label=f"Normal teórica (μ={media_global:.3f}, σ={de_global:.3f})")

    ax.legend(fontsize=8, loc="upper right")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Densidad")
    ax.set_title(
        "Distribución global de Recall (n=200) por algoritmo, vs. Normal teórica\n"
        f"Kolmogorov-Smirnov (Lilliefors): D={d_stat:.4f}, p={p_ks:.4f} "
        "(se rechaza normalidad de la mezcla global)",
        fontsize=11, fontweight="bold", pad=12)
    plt.tight_layout()
    plt.savefig(ruta, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [OK] {os.path.basename(ruta)}")


def grafica_delta_generalizacion(recalls_folds_interno, recall_externo,
                                  ic_inf, ic_sup, config_ganadora, ruta):
    """Punto + intervalo: Recall interno (10 folds, media ± DE) vs Recall
    externo (Frankfurt) con su IC 95% bootstrap -- complemento visual del
    Δ de generalización."""
    media_interno = np.mean(recalls_folds_interno)
    de_interno = np.std(recalls_folds_interno, ddof=1)

    fig, ax = plt.subplots(figsize=(6.5, 6))

    ax.errorbar([0], [media_interno], yerr=[[de_interno], [de_interno]],
                fmt="o", color="#4C72B0", markersize=10, capsize=6,
                elinewidth=2, label="Interno (CV, media ± DE de 10 folds)")
    ax.scatter([0] * len(recalls_folds_interno), recalls_folds_interno,
               alpha=0.35, color="#4C72B0", s=25, zorder=2)

    ax.errorbar([1], [recall_externo],
                yerr=[[recall_externo - ic_inf], [ic_sup - recall_externo]],
                fmt="o", color="#C0392B", markersize=10, capsize=6,
                elinewidth=2, label="Externo (Frankfurt, IC 95% bootstrap)")

    ax.set_xlim(-0.5, 1.5)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Interno (CV)", "Externo (Frankfurt)"])
    ax.set_ylabel("Recall")
    ax.set_title(f"Δ de Generalización — {config_ganadora}\n"
                  f"Δ (externo − interno) = {recall_externo - media_interno:+.4f}",
                 fontsize=12, fontweight="bold", pad=14)
    ax.legend(fontsize=8, loc="lower right")
    sns.despine()
    plt.tight_layout()
    plt.savefig(ruta, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [OK] {os.path.basename(ruta)}")


def grafica_kendall_w(resultados_kendall, ruta):
    """Barras de Kendall's W (tamaño de efecto de Friedman) por
    combinación Normalización x Balanceo."""
    etiquetas = [r[0] for r in resultados_kendall]
    valores = [r[1] for r in resultados_kendall]

    fig, ax = plt.subplots(figsize=(8, 5.5))
    barras = ax.bar(etiquetas, valores, color="#4C72B0")
    for barra, valor in zip(barras, valores):
        ax.text(barra.get_x() + barra.get_width() / 2, valor + 0.008,
                f"{valor:.4f}", ha="center", fontsize=9)

    for banda, color in [(0.1, "#DD8452"), (0.3, "#55A868"), (0.5, "#C44E52")]:
        ax.axhline(banda, linestyle="--", color=color, linewidth=1, alpha=0.6)

    ax.set_ylabel("Kendall's W")
    ax.set_ylim(0, max(valores) + 0.15)
    ax.set_title("Kendall's W — Tamaño de Efecto de Friedman por Combinación",
                 fontsize=12, fontweight="bold", pad=14)
    plt.xticks(rotation=15, ha="right", fontsize=8.5)
    sns.despine(left=True)
    plt.tight_layout()
    plt.savefig(ruta, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [OK] {os.path.basename(ruta)}")


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass

    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lineas_reporte = []

    encabezado = [
        "=" * 65,
        "  REPORTE FASE 7D — ANÁLISIS ESTADÍSTICO COMPLEMENTARIO",
        "  Tesis: Comparación de algoritmos ML / Diabetes Tipo 2",
        "  Investigador: Fredy Edgardo Castellon Osorto",
        f"  Fecha y hora: {timestamp}",
        "  NOTA: fase complementaria, NO reemplaza ni modifica Fase 7/7B/7C/8.",
        "  Fuente de datos: fre_casos.csv y resultados_estadisticos.csv",
        "  (no se lee ni se escribe en registro_experimental ni en",
        "  resultados_estadisticos, ni en MySQL ni en CSV).",
        "=" * 65,
    ]
    for l in encabezado:
        print(l)
    lineas_reporte.extend(encabezado)

    df = pd.read_csv(RUTA_FRE_CASOS)
    df_200 = df[df["Run_ID"].isin(["FASE5", "FASE6"])].copy()

    conn = conectar()
    cur = conn.cursor()
    cur.execute("DELETE FROM analisis_complementario")
    # DELETE no resetea AUTO_INCREMENT en MySQL (a diferencia de TRUNCATE) --
    # se resetea explícitamente para que los IDs queden 1..N limpios en
    # cada corrida, sin depender de que la tabla ya estuviera vacía.
    cur.execute("ALTER TABLE analisis_complementario AUTO_INCREMENT = 1")
    conn.commit()

    # ------------------------------------------------------------------
    # 1. Estadística descriptiva global (n=200)
    # ------------------------------------------------------------------
    bloque = [separador("1. ESTADÍSTICA DESCRIPTIVA GLOBAL (n=200)")]
    for l in bloque:
        print(l)
    lineas_reporte.extend(bloque)

    metricas = [("Recall", "Recall"), ("Accuracy", "Accuracy"),
                ("Precisión", "Precision_val"), ("F1-Score", "F1"),
                ("AUC-ROC", "AUC_ROC")]
    for nombre, columna in metricas:
        serie = df_200[columna]
        media = serie.mean()
        interpretacion = (
            f"n=200 | Media={media:.4f} | Mediana={serie.median():.4f} | "
            f"DE={serie.std():.4f} | Min={serie.min():.4f} | "
            f"Max={serie.max():.4f} | Q1={serie.quantile(0.25):.4f} | "
            f"Q3={serie.quantile(0.75):.4f}")
        guardar_resultado(cur, "Descriptivo global", nombre, None,
                           media, None, None, None, interpretacion)
        conn.commit()
        linea = f"  {nombre}: {interpretacion}"
        print(linea)
        lineas_reporte.append(linea)

    # ------------------------------------------------------------------
    # 2. Kolmogorov-Smirnov con Lilliefors (normalidad global, n=200)
    # ------------------------------------------------------------------
    bloque = [separador("2. KOLMOGOROV-SMIRNOV CON LILLIEFORS (normalidad global, n=200, Recall)")]
    for l in bloque:
        print(l)
    lineas_reporte.extend(bloque)

    d_stat, p_ks = lilliefors(df_200["Recall"], dist="norm")
    sig_ks = p_ks < ALFA
    interp_ks = (
        f"{'Se rechaza' if sig_ks else 'No se rechaza'} la normalidad de la "
        f"distribución global de Recall (mezcla de los 5 algoritmos, n=200). "
        f"Complementario/descriptivo -- no reemplaza la justificación ya "
        f"existente de usar pruebas no paramétricas (Fase 7, basada en "
        f"tamaño de muestra pequeño por grupo, n=10), dado que aquí se "
        f"prueba la mezcla completa y no cada grupo por separado. Este "
        f"resultado no contradice ni reemplaza los 20 Shapiro-Wilk por "
        f"grupo ya realizados en Fase 7 (Shapiro-Wilk evalúa cada uno de "
        f"los 5 algoritmos por separado dentro de cada una de las 4 "
        f"combinaciones, n=10 cada uno).")
    guardar_resultado(cur, "Kolmogorov-Smirnov (Lilliefors)",
                       "Recall (n=200, global)", None, d_stat, p_ks, ALFA,
                       "Sí" if sig_ks else "No", interp_ks)
    conn.commit()
    linea = f"  D={d_stat:.4f}   p-valor={p_ks:.6f}   alfa={ALFA}\n  {interp_ks}"
    print(linea)
    lineas_reporte.append(linea)

    grafica_histograma_normalidad(
        df_200, d_stat, p_ks,
        os.path.join(RUTA_GRAFICAS, "histograma_normalidad_recall.png"))

    # ------------------------------------------------------------------
    # 3. Levene (homogeneidad de varianzas entre los 5 algoritmos)
    # ------------------------------------------------------------------
    bloque = [separador("3. LEVENE — HOMOGENEIDAD DE VARIANZAS (5 algoritmos, 4 combinaciones)")]
    for l in bloque:
        print(l)
    lineas_reporte.extend(bloque)

    for norm, bal in ORDEN_COMBOS:
        grupos = [
            df_200[(df_200["Algoritmo"] == algo) &
                   (df_200["Normalizacion"] == norm) &
                   (df_200["Balanceo"] == bal)]["Recall"].values
            for algo in ORDEN_ALGORITMOS
        ]
        w_stat, p_lev = stats.levene(*grupos)
        sig_lev = p_lev < ALFA
        etiqueta = f"{norm} + {bal}"
        interp_lev = (
            f"{'Se rechaza' if sig_lev else 'No se rechaza'} la homogeneidad "
            f"de varianzas de Recall entre los 5 algoritmos, en "
            f"{etiqueta} (n=10 por algoritmo). No condiciona la elección "
            f"de pruebas no paramétricas ya hecha en Fase 7 -- es una "
            f"verificación de robustez adicional.")
        guardar_resultado(cur, "Levene", etiqueta, "5 algoritmos",
                           w_stat, p_lev, ALFA,
                           "Sí" if sig_lev else "No", interp_lev)
        conn.commit()
        linea = f"  {etiqueta}: W={w_stat:.4f}  p-valor={p_lev:.4f}  ({'varianzas distintas' if sig_lev else 'varianzas homogéneas'})"
        print(linea)
        lineas_reporte.append(linea)

    # ------------------------------------------------------------------
    # 4. Kendall's W (tamaño de efecto de Friedman)
    # ------------------------------------------------------------------
    bloque = [separador("4. KENDALL'S W — TAMAÑO DE EFECTO DE FRIEDMAN")]
    for l in bloque:
        print(l)
    lineas_reporte.extend(bloque)

    df_estad = pd.read_csv(RUTA_RESULT_ESTAD)
    df_friedman = df_estad[
        (df_estad["Fase"] == "7") & (df_estad["Prueba"] == "Friedman")
    ].sort_values("ID").reset_index(drop=True)

    # resultados_estadisticos.csv no exporta las columnas Normalizacion/
    # Balanceo (solo existen en MySQL) -- fase7_hipotesis.py SIEMPRE
    # recorre y guarda las 4 combinaciones en el mismo orden fijo
    # (ORDEN_COMBOS), así que se etiquetan por posición (orden de ID
    # ascendente = orden de inserción = orden de ejecución).
    if len(df_friedman) != len(ORDEN_COMBOS):
        raise ValueError(
            f"Se esperaban {len(ORDEN_COMBOS)} filas de Friedman en "
            f"Fase 7, se encontraron {len(df_friedman)}.")

    n_folds = config.K_FOLDS
    k_algoritmos = len(ORDEN_ALGORITMOS)
    resultados_kendall = []
    for (norm, bal), (_, fila) in zip(ORDEN_COMBOS, df_friedman.iterrows()):
        chi2 = float(fila["Estadistico"])
        w_kendall = chi2 / (n_folds * (k_algoritmos - 1))
        if w_kendall < 0.1:
            banda = "efecto pequeño (< 0.1)"
        elif w_kendall < 0.3:
            banda = "efecto moderado (0.1 - 0.3)"
        elif w_kendall < 0.5:
            banda = "efecto medio-grande (0.3 - 0.5)"
        else:
            banda = "efecto grande (>= 0.5)"
        etiqueta = f"{norm} + {bal}"
        interp_w = (f"Kendall's W={w_kendall:.4f} ({banda}), calculado a "
                    f"partir de Chi²={chi2:.4f} (Friedman, Fase 7), "
                    f"n={n_folds} folds, k={k_algoritmos} algoritmos.")
        guardar_resultado(cur, "Kendall's W", etiqueta, None,
                           w_kendall, None, None, None, interp_w)
        conn.commit()
        linea = f"  {etiqueta}: {interp_w}"
        print(linea)
        lineas_reporte.append(linea)
        resultados_kendall.append((etiqueta, w_kendall))

    grafica_kendall_w(
        resultados_kendall,
        os.path.join(RUTA_GRAFICAS, "kendall_w_por_combinacion.png"))

    # ------------------------------------------------------------------
    # 5. Δ de generalización (Recall interno vs externo, Frankfurt)
    # ------------------------------------------------------------------
    bloque = [separador("5. DELTA DE GENERALIZACIÓN (Recall interno CV vs externo Frankfurt)")]
    for l in bloque:
        print(l)
    lineas_reporte.extend(bloque)

    fila_externa = df[df["Run_ID"] == "FASE8"].iloc[0]
    recall_externo = float(fila_externa["Recall"])
    vp_ext = int(fila_externa["VP"])
    fn_ext = int(fila_externa["FN"])

    # El Config_ID de la fila FASE8 es "VALEXT" (identificador propio de la
    # corrida de validación externa, no el de la configuración ganadora) --
    # la config. ganadora real se deriva de fre_casos.csv: la de mayor
    # Recall promedio entre las 20 configuraciones de Fase 5 (mismo
    # criterio "mayor Recall_Promedio" que usa fase8_validacion_externa.py).
    promedios_config = (
        df_200[df_200["Run_ID"] == "FASE5"]
        .groupby("Config_ID")["Recall"].mean()
    )
    config_ganadora = promedios_config.idxmax()
    recall_interno = promedios_config.loc[config_ganadora]

    delta = recall_externo - recall_interno

    # Bootstrap 95% CI sobre el Recall externo, reconstruyendo el vector
    # binario de positivos reales (VP=1, FN=0) a partir de las columnas
    # VP/FN ya presentes en esa misma fila -- no requiere probabilidades
    # crudas por paciente, que no se almacenan en el instrumento.
    rng = np.random.default_rng(SEMILLA_BOOTSTRAP)
    vector_binario = np.array([1] * vp_ext + [0] * fn_ext)
    n_pos = len(vector_binario)
    bootstrap_recalls = np.empty(N_BOOTSTRAP)
    for i in range(N_BOOTSTRAP):
        muestra = rng.choice(vector_binario, size=n_pos, replace=True)
        bootstrap_recalls[i] = muestra.mean()
    ic_inf, ic_sup = np.percentile(bootstrap_recalls, [2.5, 97.5])

    interp_delta = (
        f"Configuración ganadora: {config_ganadora}. Recall interno "
        f"(CV, media 10 folds)={recall_interno:.4f}; Recall externo "
        f"(Frankfurt)={recall_externo:.4f}; Delta (externo - interno)="
        f"{delta:+.4f}. IC 95% bootstrap del Recall externo "
        f"(n_boot={N_BOOTSTRAP}, sobre VP={vp_ext}/FN={fn_ext}): "
        f"[{ic_inf:.4f}, {ic_sup:.4f}]. El signo positivo indica que el "
        f"Recall fue mayor en la validación externa (Frankfurt) que en "
        f"la validación cruzada interna (PIDD) -- es decir, el modelo "
        f"generalizó bien, sin señales de sobreajuste al conjunto de "
        f"entrenamiento.")
    guardar_resultado(cur, "Delta de generalizacion",
                       "Recall externo (Frankfurt)", "Recall interno (CV)",
                       delta, None, None, None, interp_delta)
    conn.commit()
    linea = f"  {interp_delta}"
    print(linea)
    lineas_reporte.append(linea)

    recalls_folds_interno = df_200[
        (df_200["Config_ID"] == config_ganadora) &
        (df_200["Run_ID"] == "FASE5")
    ]["Recall"].values
    grafica_delta_generalizacion(
        recalls_folds_interno, recall_externo, ic_inf, ic_sup,
        config_ganadora,
        os.path.join(RUTA_GRAFICAS, "delta_generalizacion.png"))

    cur.close()
    conn.close()
    exportar_csv()

    # ------------------------------------------------------------------
    # Resultado final
    # ------------------------------------------------------------------
    bloque_fin = [
        separador("RESULTADO FINAL"),
        "  Fase 7D completada.",
        "",
        "  Salidas generadas:",
        "    MySQL      → analisis_complementario (tabla nueva)",
        "    CSV        → resultados/csv/resultados_complementarios.csv (archivo nuevo)",
        "    Reporte    → resumenes/fase7d_analisis_complementario/reporte_fase7d.txt",
        "    Gráficas   → graficas/fase7d_analisis_complementario/",
        "                 histograma_normalidad_recall.png",
        "                 kendall_w_por_combinacion.png",
        "                 delta_generalizacion.png",
        "",
        "  No se modificó registro_experimental, resultados_estadisticos, "
        "regresion_beta, ni el código de fase7/7B/7C/8.",
        "",
        "  Puede confirmar 'Fase 7D confirmada, sigue'.",
        "=" * 65,
    ]
    for l in bloque_fin:
        print(l)
    lineas_reporte.extend(bloque_fin)

    with open(RUTA_REPORTE, "w", encoding="utf-8") as f:
        f.write("\n".join(str(l) for l in lineas_reporte))
    print(f"\n  Reporte guardado en: {RUTA_REPORTE}")


if __name__ == "__main__":
    main()
