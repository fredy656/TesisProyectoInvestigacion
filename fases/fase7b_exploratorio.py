# =============================================================================
# FASE 7B — Análisis Exploratorio de Condiciones de Control
# Tesis: Comparación de algoritmos de ML para predicción de diabetes tipo 2
# Investigador: Fredy Edgardo Castellon Osorto
# Universidad Nacional Autónoma de Honduras — Campus Choluteca
# =============================================================================
# Dos análisis EXPLORATORIOS/DESCRIPTIVOS (no son contraste de hipótesis
# formal como Fase 7 — no se declara "hipótesis confirmada", solo se
# describe el comportamiento observado). Cada uno usa la prueba no
# paramétrica correcta según si sus muestras son pareadas o independientes:
#
#   2.1 Normalización: MinMax Scaling vs Z-score Standardization.
#       Balanceo FIJO en SMOTE (misma convención que Fase 7 — decisión
#       metodológica del protocolo, no por rendimiento). n=50 pares
#       (5 algoritmos x 10 folds, Run_ID='FASE5'). MUESTRAS PAREADAS:
#       cada fold tiene un valor MinMax y un valor Z-score para el MISMO
#       algoritmo y la MISMA partición de validación cruzada (idéntica
#       lógica de apareamiento que Friedman en Fase 7) -- se usa Wilcoxon
#       signed-rank (scipy.stats.wilcoxon), no Mann-Whitney U.
#
#   2.2 Balanceo: Con SMOTE vs Sin SMOTE (NUEVO respecto a la primera
#       versión del protocolo). Aquí SÍ se agregan ambas normalizaciones
#       (no hay razón para fijar una), n=100 por grupo (5 algoritmos x
#       2 normalizaciones x 10 folds; Con SMOTE = Run_ID FASE5,
#       Sin SMOTE = Run_ID FASE6). MUESTRAS INDEPENDIENTES: Fase 5 y
#       Fase 6 son corridas completamente separadas del experimento (no
#       hay una correspondencia de "mismo fold" entre ambas fases) -- se
#       mantiene Mann-Whitney U.
# =============================================================================

import os
import sys
import datetime

from scipy import stats
import mysql.connector

RUTA_BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if RUTA_BASE not in sys.path:
    sys.path.insert(0, RUTA_BASE)

import config

ALFA = 0.05

RUTA_REPORTE = os.path.join(
    config.RUTA_RESUMENES, "fase7b_exploratorio", "reporte_fase7b.txt")
RUTA_CSV_RESULTADOS = os.path.join(config.RUTA_CSV, "resultados_estadisticos.csv")

os.makedirs(os.path.dirname(RUTA_REPORTE), exist_ok=True)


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


def obtener_recall(cur, **filtros):
    condiciones = ["Run_ID IN ('FASE5', 'FASE6')"]
    valores = []
    for campo, valor in filtros.items():
        condiciones.append(f"{campo} = %s")
        valores.append(valor)
    sql = (f"SELECT Recall FROM registro_experimental "
           f"WHERE {' AND '.join(condiciones)}")
    cur.execute(sql, tuple(valores))
    return [float(r[0]) for r in cur.fetchall()]


def obtener_recall_pareado(cur, balanceo, normalizacion_a, normalizacion_b):
    """Devuelve dos listas de Recall pareadas por (Algoritmo, Fold) -- para
    pruebas de muestras relacionadas (Wilcoxon signed-rank). Se construye
    un diccionario por clave (Algoritmo, Fold) en vez de asumir que el
    orden de dos SELECT separados coincide, para garantizar el apareamiento
    correcto caso por caso."""
    cur.execute("""
        SELECT Algoritmo, Fold, Recall FROM registro_experimental
        WHERE Run_ID = 'FASE5' AND Balanceo = %s AND Normalizacion = %s
    """, (balanceo, normalizacion_a))
    datos_a = {(fila[0], fila[1]): float(fila[2]) for fila in cur.fetchall()}

    cur.execute("""
        SELECT Algoritmo, Fold, Recall FROM registro_experimental
        WHERE Run_ID = 'FASE5' AND Balanceo = %s AND Normalizacion = %s
    """, (balanceo, normalizacion_b))
    datos_b = {(fila[0], fila[1]): float(fila[2]) for fila in cur.fetchall()}

    claves_comunes = sorted(set(datos_a) & set(datos_b))
    if len(claves_comunes) != len(datos_a) or len(claves_comunes) != len(datos_b):
        raise ValueError(
            f"Apareamiento incompleto entre '{normalizacion_a}' "
            f"({len(datos_a)} filas) y '{normalizacion_b}' ({len(datos_b)} "
            f"filas) -- se esperaban las mismas (Algoritmo, Fold) en ambos "
            f"grupos.")

    x = [datos_a[k] for k in claves_comunes]
    y = [datos_b[k] for k in claves_comunes]
    return x, y, claves_comunes


def guardar_resultado(cur, fase, prueba, grupo_a, grupo_b, estadistico, p_valor,
                       alfa, significativo, interpretacion):
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cur.execute("""
        INSERT INTO resultados_estadisticos
            (Fase, Prueba, Grupo_A, Grupo_B, Estadistico, P_valor, Alfa,
             Significativo, Interpretacion, Fecha_registro)
        VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
    """, (fase, prueba, grupo_a, grupo_b,
          None if estadistico is None else round(float(estadistico), 6),
          None if p_valor is None else round(float(p_valor), 8),
          alfa, significativo, interpretacion, timestamp))


def exportar_resultados_csv():
    conn = conectar()
    cur = conn.cursor(dictionary=True)
    cur.execute("SELECT * FROM resultados_estadisticos ORDER BY ID")
    filas = cur.fetchall()
    conn.close()

    import csv
    campos = ["ID", "Fase", "Prueba", "Grupo_A", "Grupo_B", "Estadistico",
              "P_valor", "Alfa", "Significativo", "Interpretacion", "Fecha_registro"]
    with open(RUTA_CSV_RESULTADOS, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=campos)
        writer.writeheader()
        for fila in filas:
            writer.writerow({k: fila.get(k, "") for k in campos})


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass

    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lineas_reporte = []

    encabezado = [
        "=" * 65,
        "  REPORTE FASE 7B — ANÁLISIS EXPLORATORIO DE CONDICIONES DE CONTROL",
        "  Tesis: Comparación de algoritmos ML / Diabetes Tipo 2",
        "  Investigador: Fredy Edgardo Castellon Osorto",
        f"  Fecha y hora: {timestamp}",
        "  NOTA: estos son análisis DESCRIPTIVOS/EXPLORATORIOS, no un",
        "  contraste de hipótesis formal como Fase 7 — se describe el",
        "  comportamiento observado, no se declara 'hipótesis confirmada'.",
        "=" * 65,
    ]
    for l in encabezado:
        print(l)
    lineas_reporte.extend(encabezado)

    conn = conectar()
    cur = conn.cursor()
    cur.execute("DELETE FROM resultados_estadisticos WHERE Fase = '7B'")
    conn.commit()

    # ------------------------------------------------------------------
    # 2.1 Normalización (Balanceo fijo en SMOTE) — PAREADO POR FOLD.
    #     Cada fold aporta un valor MinMax y un valor Z-score para el
    #     MISMO algoritmo y la MISMA partición de validación cruzada
    #     (misma lógica de apareamiento que Friedman, Fase 7) -- son
    #     muestras relacionadas, no independientes. Se usa Wilcoxon
    #     signed-rank en vez de Mann-Whitney U.
    # ------------------------------------------------------------------
    bloque = [separador(
        "2.1 WILCOXON SIGNED-RANK — NORMALIZACIÓN (Balanceo fijo en SMOTE, pareado por fold)")]
    for l in bloque:
        print(l)
    lineas_reporte.extend(bloque)

    linea = ("  Grupo A: MinMax Scaling + SMOTE (Run_ID=FASE5)  — "
              "n = 5 algoritmos x 10 folds = 50")
    print(linea)
    lineas_reporte.append(linea)
    linea = ("  Grupo B: Z-score Standardization + SMOTE (Run_ID=FASE5) — "
              "n = 5 algoritmos x 10 folds = 50, pareado 1 a 1 con el Grupo A "
              "por (Algoritmo, Fold)")
    print(linea)
    lineas_reporte.append(linea)

    recall_minmax_smote, recall_zscore_smote, pares_norm = obtener_recall_pareado(
        cur, config.BALANCEO_SMOTE, "MinMax Scaling", "Z-score Standardization")

    linea = f"\n  n pares (Algoritmo x Fold) = {len(pares_norm)}"
    print(linea)
    lineas_reporte.append(linea)

    resultado_w = stats.wilcoxon(
        recall_minmax_smote, recall_zscore_smote,
        alternative="two-sided", method="approx", zero_method="wilcox")
    w_norm = resultado_w.statistic
    p_norm = resultado_w.pvalue
    z_norm = resultado_w.zstatistic

    sig_norm = p_norm < ALFA
    media_mm = sum(recall_minmax_smote) / len(recall_minmax_smote)
    media_zs = sum(recall_zscore_smote) / len(recall_zscore_smote)
    mayor = "MinMax Scaling" if media_mm > media_zs else "Z-score Standardization"

    interpretacion_norm = (
        f"Se observa {'una diferencia' if sig_norm else 'un comportamiento similar'} "
        f"en Recall entre normalizaciones, pareado por fold (Recall medio MinMax="
        f"{media_mm:.4f}, Z-score={media_zs:.4f}); {mayor} presenta el valor medio más alto"
        f"{', diferencia estadísticamente detectable' if sig_norm else ', sin diferencia estadísticamente detectable'}."
    )

    guardar_resultado(cur, "7B", "Wilcoxon signed-rank",
                       "MinMax Scaling (SMOTE)", "Z-score Standardization (SMOTE)",
                       w_norm, p_norm, ALFA,
                       "Sí" if sig_norm else "No", interpretacion_norm)
    conn.commit()

    linea = (f"  W = {w_norm:.2f}   z = {z_norm:.4f}   p-valor = {p_norm:.4f}   alfa = {ALFA}\n"
              f"  Recall medio: MinMax={media_mm:.4f}  |  Z-score={media_zs:.4f}")
    print(linea)
    lineas_reporte.append(linea)
    print(f"  {interpretacion_norm}")
    lineas_reporte.append(f"  {interpretacion_norm}")

    # Tamaño del efecto: correlación r por aproximación normal (z / sqrt(n)),
    # formula estandar para Wilcoxon signed-rank (Rosenthal, 1991). n = pares
    # con diferencia distinta de cero (zero_method='wilcox' descarta empates).
    n_efectivo_norm = sum(1 for a, b in zip(recall_minmax_smote, recall_zscore_smote) if a != b)
    r_norm = z_norm / (n_efectivo_norm ** 0.5) if n_efectivo_norm > 0 else 0.0
    banda_norm = interpretar_biserial(r_norm)
    guardar_resultado(cur, "7B", "Correlación r (Wilcoxon, z/√n)",
                       "MinMax Scaling (SMOTE)", "Z-score Standardization (SMOTE)",
                       r_norm, None, None, None,
                       f"Tamaño del efecto: {banda_norm}")
    conn.commit()
    linea = f"  r (z/√n) = {r_norm:.4f}  ({banda_norm})"
    print(linea)
    lineas_reporte.append(linea)

    # ------------------------------------------------------------------
    # 2.2 Balanceo (ambas normalizaciones agregadas)
    # ------------------------------------------------------------------
    bloque = [separador(
        "2.2 MANN-WHITNEY U — BALANCEO (ambas normalizaciones agregadas)")]
    for l in bloque:
        print(l)
    lineas_reporte.extend(bloque)

    linea = ("  Grupo A: Con SMOTE (Run_ID=FASE5) — "
              "n = 5 algoritmos x 2 normalizaciones x 10 folds = 100")
    print(linea)
    lineas_reporte.append(linea)
    linea = ("  Grupo B: Sin SMOTE (Run_ID=FASE6) — "
              "n = 5 algoritmos x 2 normalizaciones x 10 folds = 100")
    print(linea)
    lineas_reporte.append(linea)

    recall_con_smote = obtener_recall(cur, Balanceo=config.BALANCEO_SMOTE)
    recall_sin_smote = obtener_recall(cur, Balanceo=config.BALANCEO_SIN)

    linea = f"\n  n(Con SMOTE) = {len(recall_con_smote)}   n(Sin SMOTE) = {len(recall_sin_smote)}"
    print(linea)
    lineas_reporte.append(linea)

    u_bal, p_bal = stats.mannwhitneyu(
        recall_con_smote, recall_sin_smote, alternative="two-sided")
    sig_bal = p_bal < ALFA
    media_con = sum(recall_con_smote) / len(recall_con_smote)
    media_sin = sum(recall_sin_smote) / len(recall_sin_smote)

    interpretacion_bal = (
        f"Se observa {'una diferencia' if sig_bal else 'un comportamiento similar'} "
        f"en Recall entre condiciones de balanceo (Recall medio Con SMOTE="
        f"{media_con:.4f}, Sin SMOTE={media_sin:.4f}); "
        f"{'SMOTE muestra un Recall medio mayor' if media_con > media_sin else 'Sin SMOTE muestra un Recall medio mayor'}"
        f"{', diferencia estadísticamente detectable' if sig_bal else ', sin diferencia estadísticamente detectable'}."
    )

    guardar_resultado(cur, "7B", "Mann-Whitney U",
                       "Con SMOTE (FASE5)", "Sin SMOTE (FASE6)",
                       u_bal, p_bal, ALFA,
                       "Sí" if sig_bal else "No", interpretacion_bal)
    conn.commit()

    linea = (f"  U = {u_bal:.2f}   p-valor = {p_bal:.6f}   alfa = {ALFA}\n"
              f"  Recall medio: Con SMOTE={media_con:.4f}  |  Sin SMOTE={media_sin:.4f}")
    print(linea)
    lineas_reporte.append(linea)
    print(f"  {interpretacion_bal}")
    lineas_reporte.append(f"  {interpretacion_bal}")

    # Tamaño del efecto: correlación biserial por rangos (sobre el mismo U)
    r_biserial_bal = 1 - (2 * u_bal) / (len(recall_con_smote) * len(recall_sin_smote))
    banda_bal = interpretar_biserial(r_biserial_bal)
    guardar_resultado(cur, "7B", "Correlación biserial por rangos",
                       "Con SMOTE (FASE5)", "Sin SMOTE (FASE6)",
                       r_biserial_bal, None, None, None,
                       f"Tamaño del efecto: {banda_bal}")
    conn.commit()
    linea = f"  r biserial por rangos = {r_biserial_bal:.4f}  ({banda_bal})"
    print(linea)
    lineas_reporte.append(linea)

    cur.close()
    conn.close()
    exportar_resultados_csv()

    # ------------------------------------------------------------------
    # Resultado final
    # ------------------------------------------------------------------
    bloque_fin = [
        separador("RESULTADO FINAL"),
        "  Fase 7B completada.",
        "",
        "  Salidas generadas:",
        "    MySQL      → resultados_estadisticos (Fase='7B', 4 filas: "
        "1 Wilcoxon signed-rank + 1 r (z/√n) [normalización, pareado] + "
        "1 Mann-Whitney U + 1 Correlación biserial por rangos [balanceo, independiente])",
        "    CSV        → resultados/csv/resultados_estadisticos.csv (actualizado)",
        "    Reporte    → resumenes/fase7b_exploratorio/reporte_fase7b.txt",
        "",
        "  Puede confirmar 'Fase 7B confirmada, sigue'.",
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
