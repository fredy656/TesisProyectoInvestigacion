# =============================================================================
# FASE 7 — Prueba de Hipótesis Principal
# Tesis: Comparación de algoritmos de ML para predicción de diabetes tipo 2
# Investigador: Fredy Edgardo Castellon Osorto
# Universidad Nacional Autónoma de Honduras — Campus Choluteca
# =============================================================================

#
# La prueba de Friedman (folds pareados, Demšar 2006) es el CONTRASTE
# PRINCIPAL de la hipótesis Hi/H0 de este estudio (ver Capítulo III,
# apartado 3.5.2 de la tesis), aplicada de forma independiente sobre cada
# una de las 4 combinaciones reales de Normalización x Balanceo, con
# corrección de Bonferroni por las 4 comparaciones (α ajustado = 0.05/4 =
# 0.0125). Kruskal-Wallis se corre en paralelo como ANÁLISIS EXPLORATORIO
# SECUNDARIO (trata las observaciones como independientes, sin aprovechar
# que los 5 algoritmos comparten las mismas particiones de fold) — se
# reporta a nivel nominal (α=0.05) como referencia de tendencia, sin
# sustituir el criterio de decisión formal basado en Friedman.
#
#   Análisis 1: MinMax Scaling            + Con SMOTE   (Run_ID='FASE5')
#   Análisis 2: Z-score Standardization   + Con SMOTE   (Run_ID='FASE5')
#   Análisis 3: MinMax Scaling            + Sin SMOTE   (Run_ID='FASE6')
#   Análisis 4: Z-score Standardization   + Sin SMOTE   (Run_ID='FASE6')
#
# Cada análisis: 5 algoritmos x 10 folds = 50 observaciones, n=10 por
# grupo (algoritmo). Los 4 análisis son independientes entre sí — cada
# uno tiene su propio Shapiro-Wilk, Kruskal-Wallis (+ε² +Mann-Whitney post
# hoc con Bonferroni si aplica), Friedman (+Kendall's W +Nemenyi post hoc
# si aplica). La columna Significativo de cada fila de Friedman refleja el
# criterio NOMINAL (α=0.05); la columna Significativo_Bonferroni refleja
# el criterio FORMAL corregido (α=0.0125) que determina el veredicto
# Hi/H0 reportado en el Capítulo IV.
# =============================================================================

import os
import sys
import datetime
import itertools

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from scipy import stats
import scikit_posthocs as sp
import mysql.connector

RUTA_BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if RUTA_BASE not in sys.path:
    sys.path.insert(0, RUTA_BASE)

import config

ALFA = 0.05

RUTA_GRAFICAS = os.path.join(config.RUTA_GRAFICAS, "fase7_estadistico")
RUTA_REPORTE  = os.path.join(config.RUTA_RESUMENES, "fase7_hipotesis", "reporte_fase7.txt")
RUTA_CSV_RESULTADOS = os.path.join(config.RUTA_CSV, "resultados_estadisticos.csv")

os.makedirs(RUTA_GRAFICAS, exist_ok=True)
os.makedirs(os.path.dirname(RUTA_REPORTE), exist_ok=True)

sns.set_theme(style="whitegrid", palette="muted")

# Los 4 análisis reales — cada uno con su propio Run_ID (la combinación
# Normalizacion+Balanceo ya identifica de forma única el subconjunto de
# registro_experimental, el Run_ID es una verificación adicional).
ANALISIS = [
    {"id": "MM-SM", "normalizacion": "MinMax Scaling",
     "balanceo": config.BALANCEO_SMOTE, "run_id": "FASE5",
     "titulo": "MinMax Scaling + Con SMOTE"},
    {"id": "ZS-SM", "normalizacion": "Z-score Standardization",
     "balanceo": config.BALANCEO_SMOTE, "run_id": "FASE5",
     "titulo": "Z-score Standardization + Con SMOTE"},
    {"id": "MM-NS", "normalizacion": "MinMax Scaling",
     "balanceo": config.BALANCEO_SIN, "run_id": "FASE6",
     "titulo": "MinMax Scaling + Sin SMOTE"},
    {"id": "ZS-NS", "normalizacion": "Z-score Standardization",
     "balanceo": config.BALANCEO_SIN, "run_id": "FASE6",
     "titulo": "Z-score Standardization + Sin SMOTE"},
]

_SQL_CREAR_TABLA_RESULTADOS = """
CREATE TABLE IF NOT EXISTS resultados_estadisticos (
    ID              INT           AUTO_INCREMENT PRIMARY KEY,
    Fase            VARCHAR(10)   NOT NULL,
    Prueba          VARCHAR(40)   NOT NULL,
    Grupo_A         VARCHAR(40)   NOT NULL,
    Grupo_B         VARCHAR(40)   NULL,
    Estadistico     DECIMAL(14,6) NULL,
    P_valor         DECIMAL(14,8) NULL,
    Alfa            DECIMAL(6,4)  NULL,
    Significativo   VARCHAR(5)    NULL,
    Interpretacion  VARCHAR(200)  NULL,
    Fecha_registro  DATETIME      NOT NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
"""

# Columnas que identifican a cuál de los 4 análisis pertenece cada fila
# de Fase 7 (NULL para las filas de Fase 7B, que son transversales y no
# pertenecen a una sola combinación Normalización x Balanceo).
_COLUMNAS_ANALISIS = [
    ("Normalizacion", "VARCHAR(30) NULL"),
    ("Balanceo",       "VARCHAR(30) NULL"),
    # Solo se puebla para las filas de Friedman: refleja el criterio
    # FORMAL corregido por Bonferroni (α=0.05/4=0.0125), que es el que
    # determina el veredicto Hi/H0 del Capítulo IV -- distinto de la
    # columna Significativo, que refleja el criterio nominal (α=0.05).
    ("Significativo_Bonferroni", "VARCHAR(5) NULL"),
]

CSV_CAMPOS_RESULTADOS = [
    "ID", "Fase", "Prueba", "Normalizacion", "Balanceo", "Grupo_A", "Grupo_B",
    "Estadistico", "P_valor", "Alfa", "Significativo", "Significativo_Bonferroni",
    "Interpretacion", "Fecha_registro",
]


def separador(titulo=""):
    linea = "=" * 65
    return f"\n{linea}\n  {titulo}\n{linea}" if titulo else linea


def conectar():
    return mysql.connector.connect(**config.DB_CONFIG)


def interpretar_biserial(r):
    """Bandas convencionales para |r| biserial por rangos:
    pequeño ~0.10, mediano ~0.30, grande ~0.50."""
    abs_r = abs(r)
    if abs_r < 0.10:
        return "insignificante (< 0.10)"
    elif abs_r < 0.30:
        return "pequeño (~0.10)"
    elif abs_r < 0.50:
        return "mediano (~0.30)"
    else:
        return "grande (~0.50 o más)"


def preparar_tabla_resultados(cur):
    cur.execute(_SQL_CREAR_TABLA_RESULTADOS)
    cur.execute("""
        SELECT COLUMN_NAME FROM INFORMATION_SCHEMA.COLUMNS
        WHERE TABLE_SCHEMA=%s AND TABLE_NAME='resultados_estadisticos'
    """, (config.DB_CONFIG["database"],))
    columnas_existentes = {fila[0] for fila in cur.fetchall()}
    for nombre_col, definicion in _COLUMNAS_ANALISIS:
        if nombre_col not in columnas_existentes:
            cur.execute(
                f"ALTER TABLE resultados_estadisticos ADD COLUMN "
                f"{nombre_col} {definicion}")
    cur.execute("DELETE FROM resultados_estadisticos WHERE Fase = '7'")


def guardar_resultado(cur, fase, prueba, normalizacion, balanceo, grupo_a,
                       grupo_b, estadistico, p_valor, alfa, significativo,
                       interpretacion, significativo_bonferroni=None):
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cur.execute("""
        INSERT INTO resultados_estadisticos
            (Fase, Prueba, Normalizacion, Balanceo, Grupo_A, Grupo_B,
             Estadistico, P_valor, Alfa, Significativo,
             Significativo_Bonferroni, Interpretacion, Fecha_registro)
        VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
    """, (fase, prueba, normalizacion, balanceo, grupo_a, grupo_b,
          None if estadistico is None else round(float(estadistico), 6),
          None if p_valor is None else round(float(p_valor), 8),
          alfa, significativo, significativo_bonferroni, interpretacion,
          timestamp))


def exportar_resultados_csv():
    conn = conectar()
    cur = conn.cursor(dictionary=True)
    cur.execute("SELECT * FROM resultados_estadisticos ORDER BY ID")
    filas = cur.fetchall()
    conn.close()

    import csv
    with open(RUTA_CSV_RESULTADOS, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_CAMPOS_RESULTADOS)
        writer.writeheader()
        for fila in filas:
            writer.writerow({k: fila.get(k, "") for k in CSV_CAMPOS_RESULTADOS})


def obtener_recall_por_algoritmo(cur, normalizacion, balanceo, run_id):
    """Datos CRUDOS de registro_experimental — sin promediar nada."""
    cur.execute("""
        SELECT Algoritmo, Fold, Recall
        FROM registro_experimental
        WHERE Normalizacion = %s AND Balanceo = %s AND Run_ID = %s
        ORDER BY Algoritmo, Fold
    """, (normalizacion, balanceo, run_id))
    filas = cur.fetchall()
    datos = {}
    for algoritmo, fold, recall in filas:
        datos.setdefault(algoritmo, []).append(float(recall))
    return datos


# ---------------------------------------------------------------------------
# Ejecuta el análisis completo (1.1 a 1.4) para UNA combinación
# ---------------------------------------------------------------------------

def ejecutar_analisis(cur, analisis, lineas_reporte):
    titulo = analisis["titulo"]
    bloque = [separador(f"ANÁLISIS — {titulo} (Run_ID={analisis['run_id']})")]
    for l in bloque:
        print(l)
    lineas_reporte.extend(bloque)

    datos_por_algoritmo = obtener_recall_por_algoritmo(
        cur, analisis["normalizacion"], analisis["balanceo"], analisis["run_id"])

    for algoritmo, valores in datos_por_algoritmo.items():
        linea = f"  {algoritmo:22s}: {valores}  (n={len(valores)})"
        print(linea)
        lineas_reporte.append(linea)

    # --- 1.1 Shapiro-Wilk ---
    lineas_reporte.append("")
    print()
    linea = "  --- 1.1 Shapiro-Wilk (normalidad por algoritmo) ---"
    print(linea)
    lineas_reporte.append(linea)

    for algoritmo, valores in datos_por_algoritmo.items():
        w_stat, p_val = stats.shapiro(valores)
        normal = p_val >= ALFA
        interpretacion = "Distribución normal" if normal else "Distribución NO normal"
        guardar_resultado(cur, "7", "Shapiro-Wilk", analisis["normalizacion"],
                           analisis["balanceo"], algoritmo, None,
                           w_stat, p_val, ALFA,
                           "No" if normal else "Sí", interpretacion)
        linea = f"    {algoritmo:22s}: W={w_stat:.4f}  p={p_val:.4f}  -> {interpretacion}"
        print(linea)
        lineas_reporte.append(linea)

    # --- 1.2 Kruskal-Wallis ---
    lineas_reporte.append("")
    print()
    linea = "  --- 1.2 Kruskal-Wallis (diferencia entre los 5 algoritmos) ---"
    print(linea)
    lineas_reporte.append(linea)

    nombres_grupos = list(datos_por_algoritmo.keys())
    grupos = list(datos_por_algoritmo.values())
    h_stat, p_kw = stats.kruskal(*grupos)
    kw_significativo = p_kw < ALFA

    linea = f"    H = {h_stat:.4f}   p-valor = {p_kw:.6f}   alfa = {ALFA}"
    print(linea)
    lineas_reporte.append(linea)
    linea = ("    Resultado: " +
             ("Se RECHAZA H0 -- diferencia significativa entre algoritmos."
              if kw_significativo else
              "NO se rechaza H0 -- sin diferencia significativa."))
    print(linea)
    lineas_reporte.append(linea)

    guardar_resultado(cur, "7", "Kruskal-Wallis", analisis["normalizacion"],
                       analisis["balanceo"], "5 algoritmos", None,
                       h_stat, p_kw, ALFA,
                       "Sí" if kw_significativo else "No",
                       "Diferencia significativa entre algoritmos" if kw_significativo
                       else "Sin diferencia significativa entre algoritmos")

    # --- 1.3 Epsilon-cuadrado ---
    n_total = sum(len(g) for g in grupos)
    eps2 = h_stat / ((n_total ** 2 - 1) / (n_total + 1))
    if eps2 < 0.01:
        banda = "insignificante (< 0.01)"
    elif eps2 < 0.06:
        banda = "pequeño (~0.01)"
    elif eps2 < 0.14:
        banda = "mediano (~0.06)"
    else:
        banda = "grande (~0.14 o más)"

    lineas_reporte.append("")
    print()
    linea = "  --- 1.3 Epsilon-cuadrado (tamaño del efecto) ---"
    print(linea)
    lineas_reporte.append(linea)
    linea = f"    ε² = {eps2:.4f}  ->  tamaño del efecto: {banda}"
    print(linea)
    lineas_reporte.append(linea)

    guardar_resultado(cur, "7", "Epsilon-cuadrado", analisis["normalizacion"],
                       analisis["balanceo"], "5 algoritmos", None,
                       eps2, None, None, None, f"Tamaño del efecto: {banda}")

    # --- 1.4 Mann-Whitney U post hoc (solo si KW significativo) ---
    lineas_reporte.append("")
    print()
    linea = "  --- 1.4 Mann-Whitney U post hoc (Bonferroni) ---"
    print(linea)
    lineas_reporte.append(linea)

    resultados_posthoc = []
    if kw_significativo:
        pares = list(itertools.combinations(nombres_grupos, 2))
        alfa_ajustado = ALFA / len(pares)
        linea = (f"    Kruskal-Wallis significativo -> {len(pares)} comparaciones. "
                  f"Alfa ajustado = {ALFA}/{len(pares)} = {alfa_ajustado:.4f}")
        print(linea)
        lineas_reporte.append(linea)

        for algo_a, algo_b in pares:
            n1 = len(datos_por_algoritmo[algo_a])
            n2 = len(datos_por_algoritmo[algo_b])
            u_stat, p_mw = stats.mannwhitneyu(
                datos_por_algoritmo[algo_a], datos_por_algoritmo[algo_b],
                alternative="two-sided")
            sig = p_mw < alfa_ajustado
            interpretacion = "Diferencia significativa" if sig else "Sin diferencia significativa"
            resultados_posthoc.append((algo_a, algo_b, u_stat, p_mw, sig))

            guardar_resultado(cur, "7", "Mann-Whitney U", analisis["normalizacion"],
                               analisis["balanceo"], algo_a, algo_b,
                               u_stat, p_mw, alfa_ajustado,
                               "Sí" if sig else "No", interpretacion)

            linea = (f"    {algo_a:22s} vs {algo_b:22s} | U={u_stat:8.2f}  "
                      f"p={p_mw:.4f}  -> {interpretacion}")
            print(linea)
            lineas_reporte.append(linea)

            # Tamaño del efecto: correlación biserial por rangos,
            # r = 1 - (2U) / (n1*n2) -- calculada sobre el mismo U ya
            # obtenido, no es una prueba nueva. Fila aparte, vinculada
            # al mismo par Grupo_A/Grupo_B de su Mann-Whitney.
            r_biserial = 1 - (2 * u_stat) / (n1 * n2)
            banda_r = interpretar_biserial(r_biserial)
            guardar_resultado(cur, "7", "Correlación biserial por rangos",
                               analisis["normalizacion"], analisis["balanceo"],
                               algo_a, algo_b, r_biserial, None, None, None,
                               f"Tamaño del efecto: {banda_r}")
            linea = f"      -> r biserial por rangos = {r_biserial:.4f}  ({banda_r})"
            print(linea)
            lineas_reporte.append(linea)
    else:
        linea = "    Kruskal-Wallis NO significativo -> no se ejecuta el post hoc."
        print(linea)
        lineas_reporte.append(linea)

    # --- 1.5 Friedman (folds pareados — Demšar, 2006) ---
    # Se prefiere sobre Kruskal-Wallis cuando el Fold N es la MISMA
    # partición para los 5 algoritmos (StratifiedKFold con random_state
    # fijo, que es exactamente el caso aquí). Complementa, no reemplaza,
    # el resultado de Kruskal-Wallis ya calculado arriba.
    lineas_reporte.append("")
    print()
    linea = "  --- 1.5 Prueba de Friedman (folds pareados, Demšar 2006) ---"
    print(linea)
    lineas_reporte.append(linea)

    # Matriz folds x algoritmos, alineada EXPLÍCITAMENTE por número de
    # Fold (no se asume que el orden de las listas ya coincide entre
    # algoritmos, aunque en la práctica sí debería por venir del mismo
    # StratifiedKFold).
    cur.execute("""
        SELECT Algoritmo, Fold, Recall
        FROM registro_experimental
        WHERE Normalizacion=%s AND Balanceo=%s AND Run_ID=%s
    """, (analisis["normalizacion"], analisis["balanceo"], analisis["run_id"]))
    recall_por_fold = {}
    for algo, fold, recall in cur.fetchall():
        recall_por_fold.setdefault(fold, {})[algo] = float(recall)
    folds_ordenados = sorted(recall_por_fold.keys())

    columnas_friedman = {
        algo: [recall_por_fold[f][algo] for f in folds_ordenados]
        for algo in nombres_grupos
    }

    friedman_stat, p_friedman = stats.friedmanchisquare(
        *[columnas_friedman[a] for a in nombres_grupos])
    friedman_significativo = p_friedman < ALFA
    # Criterio FORMAL: Friedman es el contraste principal de Hi/H0 (Cap.
    # III, 3.5.2), corregido por Bonferroni sobre las 4 combinaciones
    # (α ajustado = 0.05/4 = 0.0125) -- este es el que determina el
    # veredicto Hi/H0 reportado en el Capítulo IV, no el nominal de arriba.
    alfa_bonferroni = ALFA / len(ANALISIS)
    friedman_significativo_bonferroni = p_friedman < alfa_bonferroni

    linea = f"    chi² = {friedman_stat:.4f}   p-valor = {p_friedman:.6f}   alfa = {ALFA}"
    print(linea)
    lineas_reporte.append(linea)
    linea = ("    Resultado (nominal, α=0.05): " +
             ("Se RECHAZA H0 -- diferencia significativa entre algoritmos "
              "(folds pareados)." if friedman_significativo else
              "NO se rechaza H0 -- sin diferencia significativa (folds pareados)."))
    print(linea)
    lineas_reporte.append(linea)
    linea = (f"    Resultado (formal, α={alfa_bonferroni:.4f} Bonferroni): " +
             ("Se RECHAZA H0 -- diferencia significativa entre algoritmos "
              "(folds pareados)." if friedman_significativo_bonferroni else
              "NO se rechaza H0 -- sin diferencia significativa (folds pareados)."))
    print(linea)
    lineas_reporte.append(linea)

    guardar_resultado(cur, "7", "Friedman", analisis["normalizacion"],
                       analisis["balanceo"], "5 algoritmos", None,
                       friedman_stat, p_friedman, ALFA,
                       "Sí" if friedman_significativo else "No",
                       "Diferencia significativa entre algoritmos (folds pareados)"
                       if friedman_significativo else
                       "Sin diferencia significativa entre algoritmos (folds pareados)",
                       significativo_bonferroni=(
                           "Sí" if friedman_significativo_bonferroni else "No"))

    # --- 1.6 Nemenyi post hoc (solo si Friedman fue significativo) ---
    lineas_reporte.append("")
    print()
    linea = "  --- 1.6 Nemenyi post hoc (solo si Friedman fue significativo) ---"
    print(linea)
    lineas_reporte.append(linea)

    if friedman_significativo:
        matriz_df = pd.DataFrame({a: columnas_friedman[a] for a in nombres_grupos})
        p_nemenyi = sp.posthoc_nemenyi_friedman(matriz_df.values)
        p_nemenyi.index = nombres_grupos
        p_nemenyi.columns = nombres_grupos

        for i, algo_a in enumerate(nombres_grupos):
            for j, algo_b in enumerate(nombres_grupos):
                if j <= i:
                    continue
                p_val = float(p_nemenyi.loc[algo_a, algo_b])
                sig = p_val < ALFA
                interpretacion = "Diferencia significativa" if sig else "Sin diferencia significativa"
                guardar_resultado(cur, "7", "Nemenyi", analisis["normalizacion"],
                                   analisis["balanceo"], algo_a, algo_b,
                                   None, p_val, ALFA,
                                   "Sí" if sig else "No", interpretacion)
                linea = f"    {algo_a:22s} vs {algo_b:22s} | p={p_val:.4f}  -> {interpretacion}"
                print(linea)
                lineas_reporte.append(linea)
    else:
        linea = "    Friedman NO significativo -> no se ejecuta Nemenyi."
        print(linea)
        lineas_reporte.append(linea)

    return {
        "id": analisis["id"], "titulo": titulo,
        "datos_por_algoritmo": datos_por_algoritmo,
        "h_stat": h_stat, "p_kw": p_kw, "kw_significativo": kw_significativo,
        "eps2": eps2, "banda": banda,
        "posthoc": resultados_posthoc,
        "friedman_stat": friedman_stat, "p_friedman": p_friedman,
        "friedman_significativo": friedman_significativo,
        "friedman_significativo_bonferroni": friedman_significativo_bonferroni,
    }


# ---------------------------------------------------------------------------
# Gráficas
# ---------------------------------------------------------------------------

def generar_boxplots_4paneles(resultados):
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    for ax, r in zip(axes.flat, resultados):
        nombres = list(r["datos_por_algoritmo"].keys())
        valores = [r["datos_por_algoritmo"][n] for n in nombres]
        ax.boxplot(valores, tick_labels=nombres, patch_artist=True,
                   boxprops=dict(facecolor="#4C72B0", alpha=0.7),
                   medianprops=dict(color="#1F3864", linewidth=2))
        sig_txt = "significativo" if r["p_kw"] < ALFA else "no significativo"
        ax.set_title(f"{r['titulo']}\nH={r['h_stat']:.3f}, p={r['p_kw']:.4f} "
                     f"({sig_txt})", fontsize=10, fontweight="bold")
        ax.set_ylabel("Recall")
        ax.tick_params(axis="x", rotation=15, labelsize=8)

    fig.suptitle("Recall por Algoritmo — 4 análisis independientes "
                  "(Normalización x Balanceo)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    ruta = os.path.join(RUTA_GRAFICAS, "g1_boxplot_recall_4analisis.png")
    plt.savefig(ruta, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [OK] {os.path.basename(ruta)}")


def generar_grafico_efecto_comparativo(resultados):
    fig, ax = plt.subplots(figsize=(8, 5.5))
    etiquetas = [r["titulo"].replace(" + ", "\n+ ") for r in resultados]
    valores_eps2 = [r["eps2"] for r in resultados]
    colores = ["#4C72B0" if v < 0.06 else ("#DD8452" if v < 0.14 else "#55A868")
               for v in valores_eps2]

    barras = ax.bar(etiquetas, valores_eps2, color=colores, width=0.55)
    for barra, v in zip(barras, valores_eps2):
        ax.text(barra.get_x() + barra.get_width() / 2, v + 0.003,
                f"{v:.4f}", ha="center", fontsize=9, fontweight="bold")

    for banda, y in [("Pequeño (0.01)", 0.01), ("Mediano (0.06)", 0.06),
                      ("Grande (0.14)", 0.14)]:
        ax.axhline(y, linestyle="--", linewidth=1, color="#808080")
        ax.text(3.6, y, banda, fontsize=8, va="center", color="#404040")

    ax.set_ylabel("ε²")
    ax.set_title("Tamaño del efecto (ε²) — comparación de los 4 análisis",
                 fontsize=12, fontweight="bold")
    ax.set_ylim(0, max(max(valores_eps2), 0.14) * 1.3)
    plt.xticks(fontsize=8)
    sns.despine(left=True)
    plt.tight_layout()
    ruta = os.path.join(RUTA_GRAFICAS, "g2_tamano_efecto_comparativo.png")
    plt.savefig(ruta, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [OK] {os.path.basename(ruta)}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass

    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lineas_reporte = []

    encabezado = [
        "=" * 65,
        "  REPORTE FASE 7 — PRUEBA DE HIPÓTESIS PRINCIPAL (método corregido)",
        "  Tesis: Comparación de algoritmos ML / Diabetes Tipo 2",
        "  Investigador: Fredy Edgardo Castellon Osorto",
        f"  Fecha y hora: {timestamp}",
        "  Alfa = 0.05 nominal (Friedman ajustado a 0.0125 por Bonferroni",
        "  para el veredicto formal Hi/H0; Bonferroni post hoc aparte)",
        "",
        "  MÉTODO: la prueba de Friedman (folds pareados) es el CONTRASTE",
        "  PRINCIPAL de Hi/H0, corrido de forma independiente sobre cada",
        "  una de las 4 combinaciones reales Normalización x Balanceo,",
        "  con corrección de Bonferroni (α=0.0125). Kruskal-Wallis se",
        "  corre en paralelo como análisis exploratorio SECUNDARIO (nivel",
        "  nominal α=0.05, sin aprovechar el apareamiento por fold). Cada",
        "  uno usa datos CRUDOS de registro_experimental (5 algoritmos x",
        "  10 folds = 50 observaciones, n=10 por grupo) -- SIN promediar",
        "  ni mezclar ninguna condición experimental entre sí.",
        "=" * 65,
    ]
    for l in encabezado:
        print(l)
    lineas_reporte.extend(encabezado)

    conn = conectar()
    cur = conn.cursor()
    preparar_tabla_resultados(cur)
    conn.commit()

    resultados = []
    for analisis in ANALISIS:
        r = ejecutar_analisis(cur, analisis, lineas_reporte)
        resultados.append(r)
        conn.commit()

    cur.close()
    conn.close()
    exportar_resultados_csv()

    # ------------------------------------------------------------------
    # Síntesis final comparando los 4 análisis
    # ------------------------------------------------------------------
    bloque = [separador("SÍNTESIS — COMPARACIÓN DE LOS 4 ANÁLISIS")]
    for l in bloque:
        print(l)
    lineas_reporte.extend(bloque)

    alfa_bonferroni_sintesis = ALFA / len(ANALISIS)
    n_sig_friedman_nominal = sum(1 for r in resultados if r["friedman_significativo"])
    n_sig_friedman_bonferroni = sum(
        1 for r in resultados if r["friedman_significativo_bonferroni"])
    linea = (f"  FRIEDMAN (contraste PRINCIPAL, folds pareados) -- "
              f"significativo a nivel nominal (α=0.05) en "
              f"{n_sig_friedman_nominal} de las 4 condiciones; a nivel "
              f"formal corregido (α={alfa_bonferroni_sintesis:.4f} "
              f"Bonferroni) en {n_sig_friedman_bonferroni} de las 4:")
    print(linea)
    lineas_reporte.append(linea)
    for r in resultados:
        sig_nom = "SIGNIFICATIVO" if r["friedman_significativo"] else "no significativo"
        sig_bonf = "SIGNIFICATIVO" if r["friedman_significativo_bonferroni"] else "no significativo"
        linea = (f"    {r['titulo']:38s} -> chi²={r['friedman_stat']:.4f}  "
                  f"p={r['p_friedman']:.4f}  (nominal: {sig_nom}; "
                  f"Bonferroni: {sig_bonf})")
        print(linea)
        lineas_reporte.append(linea)
    if n_sig_friedman_bonferroni == 0:
        linea = ("  Veredicto formal: NO se rechaza H0 (ningún valor p de "
                  "Friedman sobrevive el umbral corregido de Bonferroni).")
    else:
        linea = (f"  Veredicto formal: Se RECHAZA H0 en "
                  f"{n_sig_friedman_bonferroni} de las 4 condiciones "
                  f"(umbral corregido de Bonferroni).")
    print(linea)
    lineas_reporte.append(linea)

    lineas_reporte.append("")
    n_significativos = sum(1 for r in resultados if r["kw_significativo"])
    linea = (f"  KRUSKAL-WALLIS (análisis exploratorio SECUNDARIO, nivel "
              f"nominal α=0.05) -- significativo en {n_significativos} de "
              f"las 4 condiciones evaluadas:")
    print(linea)
    lineas_reporte.append(linea)
    for r in resultados:
        sig = "SIGNIFICATIVO" if r["kw_significativo"] else "no significativo"
        linea = (f"    {r['titulo']:38s} -> H={r['h_stat']:.4f}  p={r['p_kw']:.4f}  "
                  f"({sig})  ε²={r['eps2']:.4f} [{r['banda']}]")
        print(linea)
        lineas_reporte.append(linea)

    # Gráficas
    bloque = [separador("GRÁFICAS")]
    for l in bloque:
        print(l)
    lineas_reporte.extend(bloque)
    generar_boxplots_4paneles(resultados)
    generar_grafico_efecto_comparativo(resultados)
    lineas_reporte.append(f"  [OK] {RUTA_GRAFICAS}/g1_boxplot_recall_4analisis.png")
    lineas_reporte.append(f"  [OK] {RUTA_GRAFICAS}/g2_tamano_efecto_comparativo.png")

    # ------------------------------------------------------------------
    # Resultado final
    # ------------------------------------------------------------------
    bloque_fin = [
        separador("RESULTADO FINAL"),
        "  Fase 7 (método corregido) completada.",
        "",
        "  Salidas generadas:",
        "    MySQL      → resultados_estadisticos (Fase='7', 4 análisis x "
        "(5 Shapiro-Wilk + 1 Kruskal-Wallis + 1 ε² + 1 Friedman [con "
        "Significativo_Bonferroni] + Mann-Whitney/biserial post hoc + "
        "Nemenyi, según aplique en cada análisis))",
        "    CSV        → resultados/csv/resultados_estadisticos.csv",
        "    Gráficas   → graficas/fase7_estadistico/",
        "    Reporte    → resumenes/fase7_hipotesis/reporte_fase7.txt",
        "",
        "  Fase 7B (Mann-Whitney exploratorio) NO fue tocada -- sigue "
        "vigente tal como está.",
        "",
        "  Puede confirmar 'Fase 7 confirmada, sigue'.",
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
