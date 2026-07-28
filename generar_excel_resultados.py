# =============================================================================
# generar_excel_resultados.py — Exporta todo el experimento a un Excel único
# Tesis: Comparación de algoritmos de ML para predicción de diabetes tipo 2
# Investigador: Fredy Edgardo Castellon Osorto
# Universidad Nacional Autónoma de Honduras — Campus Choluteca
# =============================================================================
# Genera resultados/TESIS_Diabetes_Resultados_Completos.xlsx con:
#   - Una hoja por cada tabla de datos (casos individuales, resumen de
#     configuraciones, y cada prueba estadística por separado).
#   - Hojas de gráficas con las imágenes ya generadas por las Fases 2, 7,
#     7D y 9, incrustadas directamente (no solo referenciadas).
#
# Es un script de SOLO LECTURA sobre MySQL y sobre los .png ya generados
# -- no modifica ni recalcula nada, solo consolida en un solo archivo.
# =============================================================================

import os
import re
import sys

import mysql.connector
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter
from openpyxl.drawing.image import Image as XLImage

RUTA_BASE = os.path.dirname(os.path.abspath(__file__))
if RUTA_BASE not in sys.path:
    sys.path.insert(0, RUTA_BASE)

import config

RUTA_SALIDA = os.path.join(config.RUTA_RESULTADOS, "TESIS_Diabetes_Resultados_Completos.xlsx")

COLOR_ENCABEZADO = "1F3864"
FUENTE_ENCABEZADO = Font(bold=True, color="FFFFFF", size=10)
RELLENO_ENCABEZADO = PatternFill(start_color=COLOR_ENCABEZADO, end_color=COLOR_ENCABEZADO, fill_type="solid")


def conectar():
    return mysql.connector.connect(**config.DB_CONFIG)


def consultar(cur, sql, params=None):
    cur.execute(sql, params or ())
    columnas = [d[0] for d in cur.description]
    filas = [list(f) for f in cur.fetchall()]
    return columnas, filas


def escribir_tabla(ws, columnas, filas, fila_inicio=1, columnas_wrap=None):
    """Escribe una tabla con encabezado formateado, autofiltro, panel
    congelado y ancho de columna autoajustado. `columnas_wrap`: nombres de
    columna que son texto narrativo largo (no un dato numérico individual)
    -- reciben ancho fijo + wrap_text, en vez de ensancharse al tamaño del
    contenido, para que no se desparramen por la hoja."""
    columnas_wrap = columnas_wrap or []
    ANCHO_WRAP = 60

    for j, nombre_col in enumerate(columnas, start=1):
        c = ws.cell(row=fila_inicio, column=j, value=nombre_col)
        c.font = FUENTE_ENCABEZADO
        c.fill = RELLENO_ENCABEZADO
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    for i, fila in enumerate(filas, start=fila_inicio + 1):
        max_chars_fila = 0
        for j, valor in enumerate(fila, start=1):
            celda = ws.cell(row=i, column=j, value=valor)
            if columnas[j - 1] in columnas_wrap:
                celda.alignment = Alignment(wrap_text=True, vertical="top")
                max_chars_fila = max(max_chars_fila, len(str(valor)) if valor else 0)
        if max_chars_fila:
            lineas = max(1, -(-max_chars_fila // (ANCHO_WRAP - 5)))  # ceil
            ws.row_dimensions[i].height = max(15, lineas * 14)

    n_filas = len(filas)
    n_cols = len(columnas)
    if n_filas > 0:
        ws.auto_filter.ref = (
            f"{get_column_letter(1)}{fila_inicio}:"
            f"{get_column_letter(n_cols)}{fila_inicio + n_filas}")
    ws.freeze_panes = ws.cell(row=fila_inicio + 1, column=1)

    for j, nombre_col in enumerate(columnas, start=1):
        if nombre_col in columnas_wrap:
            ws.column_dimensions[get_column_letter(j)].width = ANCHO_WRAP
            continue
        max_len = len(str(nombre_col))
        for fila in filas:
            valor = fila[j - 1]
            max_len = max(max_len, len(str(valor)) if valor is not None else 0)
        ws.column_dimensions[get_column_letter(j)].width = min(max_len + 3, 40)


def parsear_descriptivo(interpretacion):
    """'n=200 | Media=0.6469 | Mediana=0.6667 | DE=0.1158 | Min=0.4074 |
    Max=0.9630 | Q1=0.5556 | Q3=0.7407' -> dict con cada clave/valor
    separada, para que cada estadístico quede en su propia columna."""
    partes = {}
    for trozo in interpretacion.split("|"):
        clave, _, valor = trozo.strip().partition("=")
        partes[clave.strip()] = valor.strip()
    return partes


def parsear_delta(interpretacion):
    """Extrae del texto narrativo de Fase 7D los valores individuales del
    Δ de generalización, para que cada uno quede en su propia columna en
    vez de todos mezclados en una sola celda de texto."""
    m_config = re.search(r"Configuraci[oó]n ganadora:\s*([^.]+)\.", interpretacion)
    m_interno = re.search(r"Recall interno[^=]*=(\d+\.\d+)", interpretacion)
    m_externo = re.search(r"Recall externo[^=]*=(\d+\.\d+)", interpretacion)
    m_delta = re.search(r"Delta[^=]*=([+-]?\d+\.\d+)", interpretacion)
    m_ic = re.search(r"\[(\d+\.\d+),\s*(\d+\.\d+)\]", interpretacion)
    m_nboot = re.search(r"n_boot=(\d+)", interpretacion)
    conclusion = ""
    if "El signo positivo" in interpretacion:
        conclusion = "El signo positivo" + interpretacion.split("El signo positivo", 1)[1]
    return {
        "config": m_config.group(1).strip() if m_config else "",
        "interno": float(m_interno.group(1)) if m_interno else None,
        "externo": float(m_externo.group(1)) if m_externo else None,
        "delta": float(m_delta.group(1)) if m_delta else None,
        "ic_inf": float(m_ic.group(1)) if m_ic else None,
        "ic_sup": float(m_ic.group(2)) if m_ic else None,
        "n_boot": int(m_nboot.group(1)) if m_nboot else None,
        "conclusion": conclusion,
    }


def hoja_datos(wb, nombre_hoja, cur, sql, params=None, titulo=None, columnas_wrap=None, nota=None):
    """`nota`: texto aclaratorio (qué significa Significativo=Sí/No para
    ESTA prueba en particular) que se inserta como banner arriba de la
    tabla -- para que la interpretación quede escrita en el propio
    archivo, no solo explicada aparte."""
    ws = wb.create_sheet(nombre_hoja[:31])
    fila_inicio = 1
    if titulo:
        ws.cell(row=1, column=1, value=titulo).font = Font(bold=True, size=13, color=COLOR_ENCABEZADO)
        fila_inicio = 3
    if nota:
        celda_nota = ws.cell(row=fila_inicio, column=1, value=f"ℹ️  {nota}")
        celda_nota.font = Font(italic=True, size=9, color="7F7F7F")
        celda_nota.alignment = Alignment(wrap_text=True, vertical="top")
        ws.merge_cells(start_row=fila_inicio, start_column=1, end_row=fila_inicio, end_column=8)
        n_lineas = max(1, -(-len(nota) // 130))
        ws.row_dimensions[fila_inicio].height = max(15, n_lineas * 14)
        fila_inicio += 2
    columnas, filas = consultar(cur, sql, params)
    escribir_tabla(ws, columnas, filas, fila_inicio=fila_inicio, columnas_wrap=columnas_wrap)
    print(f"  [OK] Hoja '{nombre_hoja}' -- {len(filas)} filas")
    return len(filas)


def hoja_descriptivos_globales(wb, cur):
    """Cada estadístico (Media, Mediana, DE, Min, Max, Q1, Q3) en su
    propia columna -- en vez de un solo texto largo con todo mezclado."""
    cur.execute("""
        SELECT Grupo_A, Interpretacion FROM analisis_complementario
        WHERE Prueba='Descriptivo global' ORDER BY ID
    """)
    filas_raw = cur.fetchall()
    columnas = ["Metrica", "N", "Media", "Mediana", "DE", "Min", "Max", "Q1", "Q3"]
    filas = []
    for metrica, interp in filas_raw:
        p = parsear_descriptivo(interp)
        filas.append([
            metrica, int(p.get("n", 0)),
            float(p["Media"]), float(p["Mediana"]), float(p["DE"]),
            float(p["Min"]), float(p["Max"]), float(p["Q1"]), float(p["Q3"]),
        ])
    ws = wb.create_sheet("Descriptivos Globales")
    escribir_tabla(ws, columnas, filas)
    print(f"  [OK] Hoja 'Descriptivos Globales' -- {len(filas)} filas")


def hoja_delta_generalizacion(wb, cur):
    """Configuración ganadora, Recall interno/externo, Delta e IC 95%
    bootstrap, cada uno en su propia columna."""
    cur.execute("""
        SELECT Interpretacion FROM analisis_complementario
        WHERE Prueba='Delta de generalizacion'
    """)
    interp = cur.fetchone()[0]
    d = parsear_delta(interp)
    columnas = ["Configuracion Ganadora", "Recall Interno (CV)",
                "Recall Externo (Frankfurt)", "Delta (Externo - Interno)",
                "IC 95% Inferior", "IC 95% Superior", "N Bootstrap", "Conclusion"]
    filas = [[d["config"], d["interno"], d["externo"], d["delta"],
              d["ic_inf"], d["ic_sup"], d["n_boot"], d["conclusion"]]]
    ws = wb.create_sheet("Delta Generalizacion")
    escribir_tabla(ws, columnas, filas, columnas_wrap=["Conclusion"])
    print("  [OK] Hoja 'Delta Generalizacion' -- 1 filas")


def hoja_graficas(wb, nombre_hoja, imagenes):
    """imagenes: lista de (titulo, ruta_archivo)."""
    ws = wb.create_sheet(nombre_hoja[:31])
    fila = 1
    for titulo, ruta in imagenes:
        ws.cell(row=fila, column=1, value=titulo).font = Font(bold=True, size=12, color=COLOR_ENCABEZADO)
        fila += 1
        if os.path.exists(ruta):
            img = XLImage(ruta)
            # Reducir a un ancho manejable manteniendo proporción
            escala = 620 / img.width
            img.width = int(img.width * escala)
            img.height = int(img.height * escala)
            ws.add_image(img, f"A{fila}")
            fila += int(img.height / 20) + 3
        else:
            ws.cell(row=fila, column=1, value=f"[Gráfica no encontrada: {ruta}]")
            fila += 3
    print(f"  [OK] Hoja '{nombre_hoja}' -- {len(imagenes)} gráficas")


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass

    print("=" * 65)
    print("  GENERANDO EXCEL COMPLETO DE RESULTADOS")
    print("=" * 65)

    conn = conectar()
    cur = conn.cursor()

    wb = Workbook()
    wb.remove(wb.active)  # quitar la hoja "Sheet" default

    # ------------------------------------------------------------------
    # Datos
    # ------------------------------------------------------------------
    hoja_datos(wb, "Casos Individuales", cur,
               "SELECT * FROM registro_experimental ORDER BY Caso_ID")

    hoja_datos(wb, "Resumen Configuraciones", cur,
               "SELECT * FROM resumen_configuracion ORDER BY Recall_Promedio DESC")

    hoja_descriptivos_globales(wb, cur)

    hoja_datos(wb, "Shapiro-Wilk", cur,
               "SELECT Normalizacion, Balanceo, Grupo_A AS Algoritmo, "
               "Estadistico AS W, P_valor, Significativo "
               "FROM resultados_estadisticos WHERE Prueba='Shapiro-Wilk' ORDER BY ID",
               nota="Prueba de NORMALIDAD (H0 = 'los datos SÍ son normales'). "
                    "Significativo='Sí' => se RECHAZA H0 => los datos NO son "
                    "normales. Significativo='No' => NO se rechaza H0 => SÍ son "
                    "normales. Esta prueba NO es tu hipótesis de tesis (Hi/H0 "
                    "sobre diferencia entre algoritmos) -- es una verificación "
                    "técnica previa para justificar el uso de pruebas no "
                    "paramétricas (ver hojas Kruskal-Wallis y Friedman).")

    hoja_datos(wb, "KS-Lilliefors", cur,
               "SELECT Prueba, Grupo_A, Estadistico AS D, P_valor, "
               "Significativo, Interpretacion FROM analisis_complementario "
               "WHERE Prueba='Kolmogorov-Smirnov (Lilliefors)'",
               columnas_wrap=["Interpretacion"],
               nota="Igual que Shapiro-Wilk, prueba de NORMALIDAD, pero sobre "
                    "los 200 casos de los 5 algoritmos MEZCLADOS en un solo "
                    "grupo (Shapiro-Wilk los prueba por separado). "
                    "Significativo='Sí' => la mezcla NO es normal -- esperable "
                    "al combinar 5 algoritmos con medias distintas. No "
                    "contradice los 20 Shapiro-Wilk ni es tu hipótesis de tesis.")

    hoja_datos(wb, "Levene", cur,
               "SELECT Grupo_A AS Combinacion, Estadistico AS W, P_valor, "
               "Significativo FROM analisis_complementario WHERE Prueba='Levene'",
               nota="Prueba de HOMOGENEIDAD DE VARIANZAS (H0 = 'los 5 "
                    "algoritmos tienen varianza de Recall comparable'). "
                    "Significativo='Sí' => se rechaza H0 => varianzas "
                    "distintas. 'No' => varianzas homogéneas (dato favorable). "
                    "Tampoco es tu hipótesis de tesis -- es otra verificación "
                    "técnica de robustez.")

    hoja_datos(wb, "Kruskal-Wallis", cur,
               "SELECT Normalizacion, Balanceo, Estadistico AS H, P_valor, "
               "Significativo FROM resultados_estadisticos "
               "WHERE Prueba='Kruskal-Wallis' ORDER BY ID",
               nota="Análisis EXPLORATORIO SECUNDARIO de tu hipótesis real "
                    "Hi/H0 (H0 = 'no hay diferencia en Recall entre los 5 "
                    "algoritmos'). Significativo='Sí' => se rechaza H0 => SÍ "
                    "apoya Hi (hay diferencia). El contraste PRINCIPAL de tu "
                    "tesis es Friedman (ver esa hoja), no este.")

    hoja_datos(wb, "Mann-Whitney PostHoc", cur,
               "SELECT Normalizacion, Balanceo, Grupo_A, Grupo_B, "
               "Estadistico AS U, P_valor, Significativo "
               "FROM resultados_estadisticos "
               "WHERE Fase='7' AND Prueba='Mann-Whitney U' ORDER BY ID",
               nota="Post hoc de Kruskal-Wallis (análisis secundario): compara "
                    "pares de algoritmos, solo dentro de la combinación donde "
                    "Kruskal-Wallis fue significativo, con corrección de "
                    "Bonferroni (α ajustado=0.005). Significativo='Sí' => ese "
                    "par específico de algoritmos sí difiere entre sí.")

    hoja_datos(wb, "Friedman + Kendall W", cur,
               "SELECT Normalizacion, Balanceo, Estadistico AS Chi2, P_valor, "
               "Significativo AS 'Significativo (nominal)', "
               "Significativo_Bonferroni AS 'Significativo (Bonferroni)' "
               "FROM resultados_estadisticos WHERE Prueba='Friedman' ORDER BY ID",
               nota="Contraste PRINCIPAL de tu hipótesis real Hi/H0 (H0 = 'no "
                    "hay diferencia en Recall entre los 5 algoritmos'). "
                    "'Significativo (nominal)' usa α=0.05 sin corregir -- las "
                    "4 combinaciones dan 'Sí'. 'Significativo (Bonferroni)' es "
                    "el criterio FORMAL (α=0.0125) que determina el veredicto "
                    "real de tu tesis: las 4 dan 'No' => NO se rechaza H0 "
                    "(Capítulo IV, 4.6.1) -- este es el resultado que cuenta.")

    hoja_datos(wb, "Nemenyi PostHoc", cur,
               "SELECT Normalizacion, Balanceo, Grupo_A, Grupo_B, P_valor, "
               "Significativo FROM resultados_estadisticos "
               "WHERE Prueba='Nemenyi' ORDER BY ID",
               nota="Post hoc de Friedman: compara pares de algoritmos, con "
                    "criterio nominal (α=0.05) -- no lleva el Bonferroni de "
                    "Friedman, tiene su propio control de error. "
                    "Significativo='Sí' => ese par específico de algoritmos "
                    "sí difiere entre sí (solo 2 de 40 pares lo cumplen).")

    hoja_datos(wb, "Wilcoxon-MannWhitney 7B", cur,
               "SELECT Prueba, Grupo_A, Grupo_B, Estadistico, P_valor, "
               "Significativo, Interpretacion FROM resultados_estadisticos "
               "WHERE Fase='7B' ORDER BY ID",
               columnas_wrap=["Interpretacion"],
               nota="Análisis EXPLORATORIO de las variables de control "
                    "(Normalización y Balanceo) -- NO es tu hipótesis Hi/H0 "
                    "principal (esa es sobre diferencia ENTRE ALGORITMOS, ver "
                    "hoja Friedman). Aquí Significativo='Sí' significa que esa "
                    "variable de control (normalización o balanceo) sí afecta "
                    "el Recall.")

    hoja_datos(wb, "Regresion Beta", cur,
               "SELECT Variable, Coeficiente, Error_Estandar, Z_valor, "
               "P_valor, Significativo FROM regresion_beta ORDER BY ID")

    hoja_delta_generalizacion(wb, cur)

    hoja_datos(wb, "Validacion Externa", cur,
               "SELECT Caso_ID, Algoritmo, Normalizacion, Balanceo, VP, FP, "
               "FN, VN, Accuracy, Precision_val, Recall, F1, AUC_ROC "
               "FROM registro_experimental WHERE Run_ID='FASE8'")

    cur.close()
    conn.close()

    # ------------------------------------------------------------------
    # Gráficas
    # ------------------------------------------------------------------
    G9 = os.path.join(config.RUTA_GRAFICAS, "fase9_finales")
    G7 = os.path.join(config.RUTA_GRAFICAS, "fase7_estadistico")
    G7D = os.path.join(config.RUTA_GRAFICAS, "fase7d_analisis_complementario")

    hoja_graficas(wb, "Graf. Descriptivo", [
        ("Heatmap de Recall por Algoritmo y Normalización",
         os.path.join(G9, "heatmap_recall_algoritmo_normalizacion.png")),
        ("Ranking de las 20 Configuraciones por Recall",
         os.path.join(G9, "ranking_configuraciones_recall.png")),
    ])

    hoja_graficas(wb, "Graf. Supuestos", [
        ("Distribución global de Recall (n=200) vs. Normal teórica",
         os.path.join(G7D, "histograma_normalidad_recall.png")),
    ])

    hoja_graficas(wb, "Graf. Inferencial", [
        ("Distribución de Recall por Algoritmo (4 análisis Kruskal-Wallis)",
         os.path.join(G7, "g1_boxplot_recall_4analisis.png")),
        ("Tamaño del Efecto (ε²) — 4 combinaciones",
         os.path.join(G7, "g2_tamano_efecto_comparativo.png")),
        ("Kendall's W por Combinación",
         os.path.join(G7D, "kendall_w_por_combinacion.png")),
        ("Recall: Con SMOTE vs. Sin Balanceo",
         os.path.join(G9, "boxplot_recall_balanceo.png")),
        ("Forest Plot — Coeficientes de la Regresión Beta",
         os.path.join(G9, "forest_regresion_beta.png")),
    ])

    hoja_graficas(wb, "Graf. Validacion Externa", [
        ("Matriz de Confusión — PIDD (validación interna)",
         os.path.join(G9, "matriz_confusion_pidd.png")),
        ("Matriz de Confusión — Frankfurt (validación externa)",
         os.path.join(G9, "matriz_confusion_frankfurt.png")),
        ("Curvas ROC y Precisión-Recall — Mejor Configuración",
         os.path.join(G9, "roc_pr_mejor_modelo.png")),
        ("Δ de Generalización (Interno vs. Externo)",
         os.path.join(G7D, "delta_generalizacion.png")),
        ("Comparación de Algoritmos (Mejor Configuración de cada uno)",
         os.path.join(G9, "radar_algoritmos_mejor_config.png")),
        ("SVM bajo las 4 Condiciones Experimentales",
         os.path.join(G9, "radar_svm_condiciones.png")),
        ("Distribución de Recall por Algoritmo (200 casos)",
         os.path.join(G9, "boxplot_recall_por_algoritmo.png")),
    ])

    os.makedirs(os.path.dirname(RUTA_SALIDA), exist_ok=True)
    wb.save(RUTA_SALIDA)
    print("=" * 65)
    print(f"  [OK] Archivo generado: {RUTA_SALIDA}")
    print("=" * 65)


if __name__ == "__main__":
    main()
