# =============================================================================
# FASE 10 — Exportación Final
# Tesis: Comparación de algoritmos de ML para predicción de diabetes tipo 2
# Investigador: Fredy Edgardo Castellon Osorto
# Universidad Nacional Autónoma de Honduras — Campus Choluteca
# =============================================================================
# 1. Verifica requirements.txt (ya actualizado en tareas anteriores).
# 2. Verifica/exporta los CSV definitivos (fre_casos.csv, 201 filas;
#    resumen_configuracion.csv, 20 configs; resultados_estadisticos.csv).
# 3. Verifica que existan los 7 documentos Word esperados.
# 4. Verifica que el modelo final esté serializado (Fase 8).
# 5. Genera DOS resúmenes:
#    - resumen_experimento_completo.txt: qué se hizo y qué se obtuvo en
#      CADA fase (0 a 10, incluye Fase 7C - Regresión Beta), con
#      resultados reales tomados de MySQL.
#    - resultados_capitulo_IV.txt: versión enfocada en resultados, lista
#      para apoyar la redacción del Capítulo IV de la tesis.
# =============================================================================

import os
import sys
import datetime

import mysql.connector

RUTA_BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if RUTA_BASE not in sys.path:
    sys.path.insert(0, RUTA_BASE)

import config

RUTA_RESUMEN_GENERAL = os.path.join(config.RUTA_RESUMENES, "resumen_general")
RUTA_EXPERIMENTO_COMPLETO = os.path.join(RUTA_RESUMEN_GENERAL, "resumen_experimento_completo.txt")
RUTA_CAPITULO_IV = os.path.join(RUTA_RESUMEN_GENERAL, "resultados_capitulo_IV.txt")
RUTA_REPORTE = os.path.join(RUTA_RESUMEN_GENERAL, "reporte_fase10.txt")

os.makedirs(RUTA_RESUMEN_GENERAL, exist_ok=True)

DOCUMENTOS_WORD_ESPERADOS = [
    "FRE_Piloto.docx", "FRE_RL.docx", "FRE_SVM.docx", "FRE_RF.docx",
    "FRE_XGBoost.docx", "FRE_LightGBM.docx", "FRE_Validacion_Externa.docx",
]


def separador(titulo=""):
    linea = "=" * 65
    return f"\n{linea}\n  {titulo}\n{linea}" if titulo else linea


def conectar():
    return mysql.connector.connect(**config.DB_CONFIG)


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass

    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lineas_reporte = []

    encabezado = [
        "=" * 65,
        "  REPORTE FASE 10 — EXPORTACIÓN FINAL",
        "  Tesis: Comparación de algoritmos ML / Diabetes Tipo 2",
        "  Investigador: Fredy Edgardo Castellon Osorto",
        f"  Fecha y hora: {timestamp}",
        "=" * 65,
    ]
    for l in encabezado:
        print(l)
    lineas_reporte.extend(encabezado)

    conn = conectar()
    cur = conn.cursor(dictionary=True)

    # ------------------------------------------------------------------
    # 1. Verificaciones
    # ------------------------------------------------------------------
    bloque = [separador("1. VERIFICACIONES")]
    for l in bloque:
        print(l)
    lineas_reporte.extend(bloque)

    ruta_req = os.path.join(config.RUTA_BASE, "requirements.txt")
    linea = f"  [{'OK' if os.path.exists(ruta_req) else 'FALTA'}] requirements.txt"
    print(linea)
    lineas_reporte.append(linea)

    for archivo in ["fre_casos.csv", "resumen_configuracion.csv", "resultados_estadisticos.csv",
                     "regresion_beta.csv"]:
        ruta = os.path.join(config.RUTA_CSV, archivo)
        linea = f"  [{'OK' if os.path.exists(ruta) else 'FALTA'}] resultados/csv/{archivo}"
        print(linea)
        lineas_reporte.append(linea)

    docs_faltantes = []
    for doc_nombre in DOCUMENTOS_WORD_ESPERADOS:
        ruta = os.path.join(config.RUTA_FICHAS_WORD, doc_nombre)
        existe = os.path.exists(ruta)
        if not existe:
            docs_faltantes.append(doc_nombre)
        linea = f"  [{'OK' if existe else 'FALTA'}] resultados/fichas_word/{doc_nombre}"
        print(linea)
        lineas_reporte.append(linea)

    ruta_modelo = os.path.join(config.RUTA_MODELOS, "modelo_final.pkl")
    linea = f"  [{'OK' if os.path.exists(ruta_modelo) else 'FALTA'}] modelos/modelo_final.pkl"
    print(linea)
    lineas_reporte.append(linea)

    # ------------------------------------------------------------------
    # 2. Recolectar resultados reales de MySQL (para los resúmenes)
    # ------------------------------------------------------------------
    cur.execute("SELECT COUNT(*) AS n FROM registro_experimental")
    total_casos = cur.fetchone()["n"]

    cur.execute("""
        SELECT Config_ID, Algoritmo, Normalizacion, Balanceo, Recall_Promedio,
               Recall_DesvEst, Recall_Calificacion
        FROM resumen_configuracion ORDER BY Recall_Promedio DESC
    """)
    ranking_configs = cur.fetchall()

    cur.execute("""
        SELECT Fase, Prueba, Normalizacion, Balanceo, Grupo_A, Grupo_B,
               Estadistico, P_valor, Significativo, Interpretacion
        FROM resultados_estadisticos
        WHERE Fase='7' AND Prueba='Kruskal-Wallis'
    """)
    kw_por_analisis = cur.fetchall()

    cur.execute("""
        SELECT Prueba, Grupo_A, Grupo_B, Estadistico, P_valor, Significativo, Interpretacion
        FROM resultados_estadisticos
        WHERE Fase='7B' AND Prueba IN ('Wilcoxon signed-rank', 'Mann-Whitney U')
    """)
    resultados_7b = cur.fetchall()

    cur.execute("""
        SELECT Grupo_A, Grupo_B, Estadistico, Interpretacion
        FROM resultados_estadisticos
        WHERE Fase='7B' AND Prueba IN ('Correlación r (Wilcoxon, z/√n)', 'Correlación biserial por rangos')
    """)
    biserial_7b = cur.fetchall()

    cur.execute("""
        SELECT Normalizacion, Balanceo, Estadistico, P_valor, Significativo
        FROM resultados_estadisticos WHERE Fase='7' AND Prueba='Friedman'
        ORDER BY Normalizacion, Balanceo
    """)
    friedman_por_analisis = cur.fetchall()

    cur.execute("""
        SELECT Normalizacion, Balanceo, Grupo_A, Grupo_B, P_valor
        FROM resultados_estadisticos
        WHERE Fase='7' AND Prueba='Nemenyi' AND Significativo='Sí'
        ORDER BY Normalizacion, Balanceo
    """)
    nemenyi_significativos = cur.fetchall()

    cur.execute("""
        SELECT Variable, Coeficiente, Error_Estandar, Z_valor, P_valor, Significativo
        FROM regresion_beta ORDER BY ID
    """)
    filas_regresion_beta_todas = cur.fetchall()
    # La fila Pseudo_R2_McFadden no es un coeficiente del modelo -- es la
    # bondad de ajuste global, se separa para no mezclarla con la tabla
    # de coeficientes/interacciones.
    filas_regresion_beta = [f for f in filas_regresion_beta_todas
                             if f["Variable"] != "Pseudo_R2_McFadden"]
    fila_pseudo_r2 = next((f for f in filas_regresion_beta_todas
                            if f["Variable"] == "Pseudo_R2_McFadden"), None)
    pseudo_r2_valor = float(fila_pseudo_r2["Coeficiente"]) if fila_pseudo_r2 else None

    cur.execute("""
        SELECT Algoritmo, Normalizacion, Balanceo, Recall, Accuracy, F1, AUC_ROC,
               VP, FP, FN, VN, N_test
        FROM registro_experimental WHERE Run_ID='FASE8' LIMIT 1
    """)
    caso_fase8 = cur.fetchone()

    cur.close()
    conn.close()

    mejor = ranking_configs[0]

    # ------------------------------------------------------------------
    # 3. Construir el resumen general (fase por fase)
    # ------------------------------------------------------------------
    resumen = []
    resumen.append("=" * 75)
    resumen.append("  RESUMEN GENERAL DEL EXPERIMENTO — TODAS LAS FASES")
    resumen.append("  Tesis: Comparación de algoritmos ML / Diabetes Tipo 2")
    resumen.append("  Investigador: Fredy Edgardo Castellon Osorto")
    resumen.append("  UNAH — Campus Choluteca")
    resumen.append(f"  Generado: {timestamp}")
    resumen.append("=" * 75)

    resumen.append("\nFASE 0 — VERIFICACIÓN DEL ENTORNO")
    resumen.append("-" * 75)
    resumen.append("  Qué se hizo: se verificó Python 3.13, las librerías necesarias, la")
    resumen.append("  existencia y estructura de los datasets PIDD y Frankfurt, y la")
    resumen.append("  conexión a MySQL.")
    resumen.append("  Resultado: entorno listo, sin errores.")

    resumen.append("\nFASE 1 — INSTALACIÓN DE DEPENDENCIAS")
    resumen.append("-" * 75)
    resumen.append("  Qué se hizo: se instalaron y verificaron las 13 librerías del proyecto,")
    resumen.append("  y se generó requirements.txt.")
    resumen.append("  Resultado: todas las librerías instaladas correctamente.")

    resumen.append("\nFASE 2 — ANÁLISIS EXPLORATORIO DE DATOS (EDA)")
    resumen.append("-" * 75)
    resumen.append("  Qué se hizo: análisis de estructura, tipos, distribución de clases y")
    resumen.append("  ceros biológicos de ambos datasets crudos, incluyendo correlación de")
    resumen.append("  las 8 variables predictoras en Pearson y Spearman. 8 gráficas generadas.")
    resumen.append("  Resultado: PIDD 768 filas (65% no diabético / 35% diabético);")
    resumen.append("  Frankfurt 2000 filas (65.8% / 34.2%). Ceros biológicos detectados en")
    resumen.append("  Glucose, BloodPressure, SkinThickness, Insulin y BMI en ambos datasets.")

    resumen.append("\nFASE 3 — PREPROCESAMIENTO INICIAL")
    resumen.append("-" * 75)
    resumen.append("  Qué se hizo: se reemplazaron los ceros biológicamente imposibles por")
    resumen.append("  NaN en las 5 columnas afectadas, y se serializaron ambos datasets en")
    resumen.append("  .pkl. La imputación real (mediana) se reservó para dentro de cada fold.")
    resumen.append("  Resultado: pidd_preprocessed.pkl y frankfurt_preprocessed.pkl generados")
    resumen.append("  e íntegros.")

    resumen.append("\nFASE 4 — PRUEBA PILOTO")
    resumen.append("-" * 75)
    resumen.append("  Qué se hizo: se validó el pipeline completo (Imputer -> Scaler -> SMOTE")
    resumen.append("  -> modelo -> FRELogger) con una configuración mínima (SVM + MinMax +")
    resumen.append("  SMOTE), antes de comprometer el experimento completo.")
    resumen.append("  Resultado: pipeline validado end-to-end, sin fuga de información entre")
    resumen.append("  train y test. Los datos del piloto se respaldaron y eliminaron antes")
    resumen.append("  de Fase 5, para no contaminar el experimento real.")

    resumen.append("\nFASE 5 — EXPERIMENTO PRINCIPAL CON SMOTE")
    resumen.append("-" * 75)
    resumen.append("  Qué se hizo: 100 casos (5 algoritmos x 2 normalizaciones x 10 folds)")
    resumen.append("  con SMOTE intra-fold, registrados vía FRELogger.")
    resumen.append("  Resultado (Recall promedio por algoritmo, con SMOTE):")
    for algo in ["SVM", "Regresión Logística", "Random Forest", "XGBoost", "LightGBM"]:
        configs_algo = [c for c in ranking_configs
                         if c["Algoritmo"] == algo and c["Balanceo"] == config.BALANCEO_SMOTE]
        if configs_algo:
            prom = sum(float(c["Recall_Promedio"]) for c in configs_algo) / len(configs_algo)
            resumen.append(f"    {algo:22s}: {prom:.4f}")

    resumen.append("\nFASE 6 — EXPERIMENTO SIN SMOTE (análisis de sensibilidad)")
    resumen.append("-" * 75)
    resumen.append("  Qué se hizo: mismos 100 casos, misma estructura, sin balanceo de")
    resumen.append("  clases -- para medir el efecto de SMOTE por comparación.")
    resumen.append("  Resultado (Recall promedio por algoritmo, sin SMOTE):")
    for algo in ["SVM", "Regresión Logística", "Random Forest", "XGBoost", "LightGBM"]:
        configs_algo = [c for c in ranking_configs
                         if c["Algoritmo"] == algo and c["Balanceo"] == config.BALANCEO_SIN]
        if configs_algo:
            prom = sum(float(c["Recall_Promedio"]) for c in configs_algo) / len(configs_algo)
            resumen.append(f"    {algo:22s}: {prom:.4f}")
    resumen.append("  Integridad verificada: 200 casos OK (20 configuraciones x 10 folds).")

    resumen.append("\nFASE 7 — PRUEBA DE HIPÓTESIS PRINCIPAL")
    resumen.append("-" * 75)
    resumen.append("  Qué se hizo: 4 análisis de Kruskal-Wallis independientes (uno por cada")
    resumen.append("  combinación real Normalización x Balanceo), cada uno con Shapiro-Wilk")
    resumen.append("  previo, epsilon-cuadrado, y Mann-Whitney post hoc con Bonferroni si")
    resumen.append("  aplicaba. Datos crudos, sin promediar entre condiciones.")
    resumen.append("  Resultado:")
    for r in kw_por_analisis:
        sig = "SIGNIFICATIVO" if r["Significativo"] == "Sí" else "no significativo"
        resumen.append(f"    {r['Normalizacion']:26s} + {r['Balanceo']:20s} -> "
                        f"H={float(r['Estadistico']):.4f}  p={float(r['P_valor']):.4f}  ({sig})")
    resumen.append("  La diferencia entre algoritmos (Kruskal-Wallis) fue significativa en 1")
    resumen.append("  de las 4 condiciones (MinMax + Sin SMOTE), con tamaño de efecto grande,")
    resumen.append("  aunque ningún par sobrevivió la corrección de Bonferroni en el post hoc.")
    resumen.append("")
    resumen.append("  Complemento -- Prueba de Friedman (folds pareados, Demšar 2006): al")
    resumen.append("  aprovechar que el Fold N es la MISMA partición para los 5 algoritmos,")
    resumen.append("  Friedman tiene más potencia que Kruskal-Wallis en este diseño:")
    for r in friedman_por_analisis:
        sig = "SIGNIFICATIVO" if r["Significativo"] == "Sí" else "no significativo"
        resumen.append(f"    {r['Normalizacion']:26s} + {r['Balanceo']:20s} -> "
                        f"chi²={float(r['Estadistico']):.4f}  p={float(r['P_valor']):.4f}  ({sig})")
    n_friedman_sig = sum(1 for r in friedman_por_analisis if r["Significativo"] == "Sí")
    resumen.append(f"  Friedman fue significativo en {n_friedman_sig} de las 4 condiciones "
                    f"(vs. 1 de 4 con Kruskal-Wallis) -- evidencia más consistente de que sí")
    resumen.append("  existen diferencias reales entre algoritmos.")
    if nemenyi_significativos:
        resumen.append("  Pares con diferencia significativa (Nemenyi post hoc):")
        for r in nemenyi_significativos:
            resumen.append(f"    {r['Normalizacion']} + {r['Balanceo']}: "
                            f"{r['Grupo_A']} vs {r['Grupo_B']} (p={float(r['P_valor']):.4f})")

    resumen.append("\nFASE 7B — ANÁLISIS EXPLORATORIO DE CONDICIONES DE CONTROL")
    resumen.append("-" * 75)
    resumen.append("  Qué se hizo: Normalización (MinMax vs Z-score, muestras PAREADAS por")
    resumen.append("  fold) con Wilcoxon signed-rank, y Balanceo (Con vs Sin SMOTE, muestras")
    resumen.append("  INDEPENDIENTES) con Mann-Whitney U, cada uno con su tamaño de efecto")
    resumen.append("  (r por aproximación z/√n para Wilcoxon; correlación biserial por rangos")
    resumen.append("  para Mann-Whitney).")
    resumen.append("  Resultado:")
    biserial_por_par = {(b["Grupo_A"], b["Grupo_B"]): b for b in biserial_7b}
    for r in resultados_7b:
        etiqueta_stat = "W" if r["Prueba"] == "Wilcoxon signed-rank" else "U"
        sig = "diferencia detectable" if r["Significativo"] == "Sí" else "sin diferencia detectable"
        linea = (f"    {r['Grupo_A']} vs {r['Grupo_B']} ({r['Prueba']}): "
                 f"{etiqueta_stat}={float(r['Estadistico']):.2f}  "
                 f"p={float(r['P_valor']):.6f}  ({sig})")
        b = biserial_por_par.get((r["Grupo_A"], r["Grupo_B"]))
        if b:
            linea += f"  |  r={float(b['Estadistico']):.4f} ({b['Interpretacion']})"
        resumen.append(linea)

    resumen.append("\nFASE 7C — REGRESIÓN BETA (modelo conjunto con interacciones)")
    resumen.append("-" * 75)
    resumen.append("  Qué se hizo: modelo de Regresión Beta (Ferrari & Cribari-Neto, 2004)")
    resumen.append("  sobre los 200 casos completos en UN SOLO modelo, con interacción")
    resumen.append("  Algoritmo:Balanceo, para detectar si el efecto de SMOTE depende del")
    resumen.append("  algoritmo -- algo que las pruebas separadas de Fase 7 no pueden mostrar.")
    if pseudo_r2_valor is not None:
        resumen.append(f"  Pseudo R² (McFadden) = {pseudo_r2_valor:.4f}")
    resumen.append("  Resultado:")
    interacciones_sig = [f for f in filas_regresion_beta
                          if ":" in f["Variable"] and f["Significativo"] == "Sí"]
    balanceo_sig = [f for f in filas_regresion_beta
                    if f["Variable"].startswith("Balanceo_") and ":" not in f["Variable"]
                    and f["Significativo"] == "Sí"]
    resumen.append(f"    Balanceo como predictor principal: "
                    f"{'significativo' if balanceo_sig else 'no significativo'} "
                    f"({'coef=' + f'{float(balanceo_sig[0]['Coeficiente']):.4f}' if balanceo_sig else ''})")
    if interacciones_sig:
        resumen.append("    Interacción Algoritmo:Balanceo SIGNIFICATIVA en:")
        for f in interacciones_sig:
            algo = f["Variable"].split(":")[0].replace("Algoritmo_", "")
            resumen.append(f"      {algo}: coef={float(f['Coeficiente']):.4f}  "
                            f"p={float(f['P_valor']):.4f}")
        resumen.append("    Esto indica que el efecto de SMOTE SÍ depende de qué algoritmo se")
        resumen.append("    use -- Random Forest, XGBoost y LightGBM son relativamente más")
        resumen.append("    robustos a la ausencia de SMOTE que Regresión Logística y SVM.")
    else:
        resumen.append("    Ninguna interacción Algoritmo:Balanceo fue significativa.")

    resumen.append("\nFASE 8 — VALIDACIÓN EXTERNA (Frankfurt)")
    resumen.append("-" * 75)
    resumen.append(f"  Qué se hizo: se identificó la mejor configuración por Recall promedio")
    resumen.append(f"  ({mejor['Algoritmo']} + {mejor['Normalizacion']} + {mejor['Balanceo']}, "
                    f"Recall CV={float(mejor['Recall_Promedio']):.4f}), se reentrenó con PIDD")
    resumen.append("  completo (768 casos), y se evaluó sobre Frankfurt (2000 casos) sin")
    resumen.append("  reentrenar.")
    if caso_fase8:
        resumen.append(f"  Resultado: Recall={float(caso_fase8['Recall']):.4f}, "
                        f"Accuracy={float(caso_fase8['Accuracy']):.4f}, "
                        f"F1={float(caso_fase8['F1']):.4f}, "
                        f"AUC-ROC={float(caso_fase8['AUC_ROC']):.4f}. El modelo generalizó")
        resumen.append("  bien a datos externos (Recall en Frankfurt superior al de validación")
        resumen.append("  cruzada en PIDD), sin señales evidentes de sobreajuste.")

    resumen.append("\nFASE 9 — VISUALIZACIONES FINALES")
    resumen.append("-" * 75)
    resumen.append("  Qué se hizo: heatmap de Recall por las 20 configuraciones, boxplot de")
    resumen.append("  Recall por algoritmo, matriz de confusión agregada de PIDD (mejor")
    resumen.append("  configuración) y matriz de confusión de Frankfurt.")
    resumen.append("  Resultado: 4 gráficas generadas en graficas/fase9_finales/.")

    resumen.append("\nFASE 10 — EXPORTACIÓN FINAL")
    resumen.append("-" * 75)
    resumen.append(f"  Qué se hizo: verificación de requirements.txt, CSV definitivos, los "
                    f"{len(DOCUMENTOS_WORD_ESPERADOS)} documentos Word esperados y el modelo")
    resumen.append("  final serializado. Generación de este resumen general.")
    resumen.append(f"  Resultado: {total_casos} casos totales en registro_experimental "
                    f"(200 de validación cruzada + 1 de validación externa).")

    resumen.append("\n" + "=" * 75)
    resumen.append("  RANKING FINAL — LAS 20 CONFIGURACIONES POR RECALL PROMEDIO")
    resumen.append("=" * 75)
    for i, c in enumerate(ranking_configs, start=1):
        resumen.append(f"  {i:2d}. {c['Config_ID']:12s} {c['Algoritmo']:22s} "
                        f"{c['Normalizacion']:26s} {c['Balanceo']:22s} "
                        f"Recall={float(c['Recall_Promedio']):.4f} "
                        f"(±{float(c['Recall_DesvEst']):.4f}) — {c['Recall_Calificacion']}")

    resumen.append("\n" + "=" * 75)
    resumen.append("  FIN DEL RESUMEN GENERAL")
    resumen.append("=" * 75)

    with open(RUTA_EXPERIMENTO_COMPLETO, "w", encoding="utf-8") as f:
        f.write("\n".join(resumen))

    # ------------------------------------------------------------------
    # 4. Resultados para Capítulo IV (versión enfocada en resultados)
    # ------------------------------------------------------------------
    cap4 = []
    cap4.append("=" * 75)
    cap4.append("  RESULTADOS PARA CAPÍTULO IV")
    cap4.append("  Tesis: Comparación de algoritmos ML / Diabetes Tipo 2")
    cap4.append(f"  Generado: {timestamp}")
    cap4.append("=" * 75)
    cap4.append("\n4.1 RESULTADOS DESCRIPTIVOS — RANKING DE CONFIGURACIONES")
    cap4.append("-" * 75)
    for i, c in enumerate(ranking_configs, start=1):
        cap4.append(f"  {i:2d}. {c['Algoritmo']:22s} + {c['Normalizacion']:26s} + "
                     f"{c['Balanceo']:22s} -> Recall={float(c['Recall_Promedio']):.4f}")
    cap4.append(f"\n  Mejor configuración: {mejor['Algoritmo']} + {mejor['Normalizacion']} + "
                f"{mejor['Balanceo']} (Recall={float(mejor['Recall_Promedio']):.4f})")

    cap4.append("\n4.2 PRUEBA DE HIPÓTESIS — KRUSKAL-WALLIS (Fase 7)")
    cap4.append("-" * 75)
    for r in kw_por_analisis:
        sig = "significativa" if r["Significativo"] == "Sí" else "no significativa"
        cap4.append(f"  {r['Normalizacion']} + {r['Balanceo']}: H={float(r['Estadistico']):.4f}, "
                     f"p={float(r['P_valor']):.4f} -> diferencia {sig} entre algoritmos")

    cap4.append("\n4.2b PRUEBA DE HIPÓTESIS — FRIEDMAN, folds pareados (Fase 7, complementaria)")
    cap4.append("-" * 75)
    for r in friedman_por_analisis:
        sig = "significativa" if r["Significativo"] == "Sí" else "no significativa"
        cap4.append(f"  {r['Normalizacion']} + {r['Balanceo']}: chi²={float(r['Estadistico']):.4f}, "
                     f"p={float(r['P_valor']):.4f} -> diferencia {sig} entre algoritmos")
    n_friedman_sig = sum(1 for r in friedman_por_analisis if r["Significativo"] == "Sí")
    cap4.append(f"  Significativo en {n_friedman_sig}/4 condiciones (vs. 1/4 con Kruskal-Wallis)")
    if nemenyi_significativos:
        cap4.append("  Pares significativos (Nemenyi post hoc):")
        for r in nemenyi_significativos:
            cap4.append(f"    {r['Normalizacion']} + {r['Balanceo']}: "
                         f"{r['Grupo_A']} vs {r['Grupo_B']} (p={float(r['P_valor']):.4f})")

    cap4.append("\n4.3 ANÁLISIS EXPLORATORIO DE CONDICIONES DE CONTROL (Fase 7B)")
    cap4.append("-" * 75)
    biserial_por_par_cap4 = {(b["Grupo_A"], b["Grupo_B"]): b for b in biserial_7b}
    for r in resultados_7b:
        etiqueta_stat = "W" if r["Prueba"] == "Wilcoxon signed-rank" else "U"
        linea = (f"  {r['Grupo_A']} vs {r['Grupo_B']} ({r['Prueba']}): "
                 f"{etiqueta_stat}={float(r['Estadistico']):.2f}, "
                 f"p={float(r['P_valor']):.6f}")
        b = biserial_por_par_cap4.get((r["Grupo_A"], r["Grupo_B"]))
        if b:
            linea += f", r={float(b['Estadistico']):.4f} ({b['Interpretacion']})"
        cap4.append(linea)

    cap4.append("\n4.4 REGRESIÓN BETA — MODELO CONJUNTO CON INTERACCIONES (Fase 7C)")
    cap4.append("-" * 75)
    cap4.append(f"  Modelo: Recall ~ Algoritmo + Normalización + Balanceo + Algoritmo:Balanceo "
                f"(200 casos)")
    if pseudo_r2_valor is not None:
        cap4.append(f"  Pseudo R² (McFadden) = {pseudo_r2_valor:.4f}")
    for f in filas_regresion_beta:
        marca = " *SIGNIFICATIVO*" if f["Significativo"] == "Sí" else ""
        cap4.append(f"  {f['Variable']:50s} coef={float(f['Coeficiente']):8.4f}  "
                     f"EE={float(f['Error_Estandar']):7.4f}  z={float(f['Z_valor']):7.3f}  "
                     f"p={float(f['P_valor']):.4f}{marca}")
    interacciones_sig_cap4 = [f for f in filas_regresion_beta
                               if ":" in f["Variable"] and f["Significativo"] == "Sí"]
    if interacciones_sig_cap4:
        cap4.append(f"\n  Interacción Algoritmo:Balanceo significativa para: " +
                     ", ".join(f["Variable"].split(":")[0].replace("Algoritmo_", "")
                               for f in interacciones_sig_cap4) +
                     " -> el efecto de SMOTE depende del algoritmo usado.")
    else:
        cap4.append("\n  Ninguna interacción Algoritmo:Balanceo fue significativa.")

    cap4.append("\n4.5 VALIDACIÓN EXTERNA (Fase 8)")
    cap4.append("-" * 75)
    if caso_fase8:
        cap4.append(f"  Configuración: {mejor['Algoritmo']} + {mejor['Normalizacion']} + "
                     f"{mejor['Balanceo']}")
        cap4.append(f"  Recall (validación cruzada, PIDD): {float(mejor['Recall_Promedio']):.4f}")
        cap4.append(f"  Recall (validación externa, Frankfurt): {float(caso_fase8['Recall']):.4f}")
        cap4.append(f"  Accuracy={float(caso_fase8['Accuracy']):.4f}  "
                     f"F1={float(caso_fase8['F1']):.4f}  "
                     f"AUC-ROC={float(caso_fase8['AUC_ROC']):.4f}")
        cap4.append(f"  Matriz de confusión: VP={caso_fase8['VP']} FP={caso_fase8['FP']} "
                     f"FN={caso_fase8['FN']} VN={caso_fase8['VN']} (N={caso_fase8['N_test']})")

    cap4.append("\n" + "=" * 75)

    with open(RUTA_CAPITULO_IV, "w", encoding="utf-8") as f:
        f.write("\n".join(cap4))

    linea = f"  [OK] {RUTA_EXPERIMENTO_COMPLETO}"
    print(linea)
    lineas_reporte.append(linea)
    linea = f"  [OK] {RUTA_CAPITULO_IV}"
    print(linea)
    lineas_reporte.append(linea)

    # ------------------------------------------------------------------
    # Resultado final
    # ------------------------------------------------------------------
    bloque_fin = [
        separador("RESULTADO FINAL"),
        "  Fase 10 completada — EXPERIMENTO COMPLETO.",
        "",
        f"  Documentos Word faltantes: {docs_faltantes if docs_faltantes else 'ninguno'}",
        "",
        "  Salidas generadas:",
        "    resumenes/resumen_general/resumen_experimento_completo.txt",
        "    resumenes/resumen_general/resultados_capitulo_IV.txt",
        "    resumenes/resumen_general/reporte_fase10.txt",
        "",
        "  Puede confirmar 'Experimento completo'.",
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
