# =============================================================================
# FASE 6 — Experimento SIN SMOTE (análisis de sensibilidad)
# Tesis: Comparación de algoritmos de ML para predicción de diabetes tipo 2
# Investigador: Fredy Edgardo Castellon Osorto
# Universidad Nacional Autónoma de Honduras — Campus Choluteca
# =============================================================================
# Repite las 100 corridas de Fase 5 (5 algoritmos x 2 normalizaciones x 10
# folds) SIN balanceo de clases, bajo idénticas condiciones. Reutiliza el
# mismo motor_experimento.py y config.py — sin duplicar lógica.
#
# Las fichas Word se ACUMULAN en los mismos 5 documentos que abrió Fase 5
# (FRE_RL.docx, FRE_SVM.docx, FRE_RF.docx, FRE_XGBoost.docx,
# FRE_LightGBM.docx) — no se crean archivos nuevos.
# =============================================================================

import os
import sys
import time
import datetime
import numpy as np

RUTA_BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if RUTA_BASE not in sys.path:
    sys.path.insert(0, RUTA_BASE)
sys.path.insert(0, os.path.join(RUTA_BASE, "instrumento"))

import config
from motor_experimento import ejecutar_experimento, cargar_pidd
from fre_logger import FRELogger

RUN_ID = "FASE6"
RUTA_FICHAS_WORD = os.path.join(RUTA_BASE, "resultados", "fichas_word")
RUTA_REPORTE = os.path.join(
    RUTA_BASE, "resumenes", "fase6_sin_smote", "reporte_sin_smote.txt")

os.makedirs(os.path.dirname(RUTA_REPORTE), exist_ok=True)
os.makedirs(RUTA_FICHAS_WORD, exist_ok=True)


def separador(titulo=""):
    linea = "=" * 65
    return f"\n{linea}\n  {titulo}\n{linea}" if titulo else linea


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass

    t_inicio_total = time.perf_counter()
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lineas_reporte = []

    encabezado = [
        "=" * 65,
        "  REPORTE FASE 6 — EXPERIMENTO SIN SMOTE (análisis de sensibilidad)",
        "  Tesis: Comparación de algoritmos ML / Diabetes Tipo 2",
        "  Investigador: Fredy Edgardo Castellon Osorto",
        f"  Fecha y hora: {timestamp}",
        "  Configuración: 5 algoritmos x 2 normalizaciones x 10 folds "
        "x SIN balanceo = 100 casos",
        "=" * 65,
    ]
    for l in encabezado:
        print(l)
    lineas_reporte.extend(encabezado)

    # ------------------------------------------------------------------
    # 1. Cargar dataset preprocesado (una sola vez, se reutiliza)
    # ------------------------------------------------------------------
    print(separador("1. CARGANDO DATASET PIDD"))
    lineas_reporte.append(separador("1. CARGANDO DATASET PIDD"))

    X, y = cargar_pidd()
    print(f"  [OK] PIDD cargado: {X.shape[0]} muestras × {X.shape[1]} características")
    print(f"  [OK] Clases → 0: {(y==0).sum()}  1: {(y==1).sum()}")
    lineas_reporte.append(f"  [OK] {X.shape[0]} muestras × {X.shape[1]} características")
    lineas_reporte.append(f"  [OK] Clases → 0: {(y==0).sum()}  1: {(y==1).sum()}")

    # ------------------------------------------------------------------
    # 2. Ejecutar por algoritmo — cada uno ACUMULA en su ficha Word de Fase 5
    # ------------------------------------------------------------------
    print(separador("2. EJECUTANDO EXPERIMENTO — 1 CORRIDA POR ALGORITMO"))
    lineas_reporte.append(separador("2. EJECUTANDO EXPERIMENTO — 1 CORRIDA POR ALGORITMO"))

    resultados_totales = []
    resumen_por_algoritmo = {}

    for algoritmo in config.ALGORITMOS:
        nombre_word = config.NOMBRE_ARCHIVO_WORD[algoritmo]
        word_path = os.path.join(RUTA_FICHAS_WORD, nombre_word)

        linea = f"\n  --- {algoritmo} → {nombre_word} (acumulando) ---"
        print(linea)
        lineas_reporte.append(linea)

        logger = FRELogger(word_path=word_path)

        def callback(texto, algoritmo=algoritmo):
            linea = f"  [{algoritmo}] {texto}"
            print(linea)
            lineas_reporte.append(linea)

        t0 = time.perf_counter()
        resultados = ejecutar_experimento(
            algoritmos=[algoritmo],
            normalizaciones=list(config.NORMALIZACIONES.keys()),
            balanceos=[config.BALANCEO_SIN],
            run_id=RUN_ID,
            k_folds=config.K_FOLDS,
            X=X, y=y,
            logger=logger,
            observaciones="Fase 6 — experimento completo SIN balanceo (análisis de sensibilidad)",
            callback=callback,
        )
        logger.cerrar()
        tiempo_algo = time.perf_counter() - t0

        resultados_totales.extend(resultados)
        recalls = [r["Recall"] for r in resultados]
        resumen_por_algoritmo[algoritmo] = {
            "n_casos": len(resultados),
            "recall_promedio": float(np.mean(recalls)),
            "recall_min": float(np.min(recalls)),
            "recall_max": float(np.max(recalls)),
            "tiempo_seg": round(tiempo_algo, 2),
        }

        linea = (f"  [OK] {algoritmo}: {len(resultados)} casos — "
                 f"Recall promedio={np.mean(recalls):.4f} — "
                 f"{tiempo_algo:.1f}s")
        print(linea)
        lineas_reporte.append(linea)

    # ------------------------------------------------------------------
    # 3. Verificación de integridad — ahora sí completa (200 casos / 20 Config_ID)
    # ------------------------------------------------------------------
    print(separador("3. VERIFICACIÓN DE INTEGRIDAD COMPLETA (Fase 5 + Fase 6)"))
    lineas_reporte.append(separador("3. VERIFICACIÓN DE INTEGRIDAD COMPLETA (Fase 5 + Fase 6)"))

    import io
    import contextlib
    logger_verif = FRELogger()
    logger_verif.cerrar()
    captura = io.StringIO()
    with contextlib.redirect_stdout(captura):
        logger_verif.verificar_integridad()
    salida_verif = captura.getvalue()
    print(salida_verif, end="")
    lineas_reporte.append(salida_verif.rstrip())

    # ------------------------------------------------------------------
    # 4. Comparación rápida CON vs SIN SMOTE (Recall promedio por algoritmo)
    # ------------------------------------------------------------------
    bloque_cmp = [separador("4. COMPARACIÓN RÁPIDA — RECALL PROMEDIO CON vs SIN SMOTE")]
    try:
        import mysql.connector
        conn = mysql.connector.connect(**config.DB_CONFIG)
        cur = conn.cursor()
        cur.execute("""
            SELECT Algoritmo, Balanceo, AVG(Recall) AS recall_prom
            FROM registro_experimental
            WHERE Run_ID IN ('FASE5', 'FASE6')
            GROUP BY Algoritmo, Balanceo
            ORDER BY Algoritmo, Balanceo
        """)
        filas_cmp = cur.fetchall()
        conn.close()
        for algoritmo_c, balanceo_c, recall_c in filas_cmp:
            bloque_cmp.append(f"    {algoritmo_c:22s} | {balanceo_c:22s} | Recall={float(recall_c):.4f}")
    except Exception as e:
        bloque_cmp.append(f"  [ADVERTENCIA] No se pudo calcular la comparación: {e}")
    for l in bloque_cmp:
        print(l)
    lineas_reporte.extend(bloque_cmp)

    # ------------------------------------------------------------------
    # 5. Resumen final
    # ------------------------------------------------------------------
    tiempo_total = time.perf_counter() - t_inicio_total
    bloque_fin = [
        separador("5. RESUMEN DE FASE 6"),
        f"  Total de casos registrados : {len(resultados_totales)}",
        f"  Tiempo total                : {tiempo_total/60:.1f} minutos",
        "",
        "  Recall promedio por algoritmo (SIN SMOTE):",
    ]
    for algoritmo, r in resumen_por_algoritmo.items():
        bloque_fin.append(
            f"    {algoritmo:22s}: {r['recall_promedio']:.4f}  "
            f"(min={r['recall_min']:.4f}, max={r['recall_max']:.4f}, "
            f"{r['n_casos']} casos, {r['tiempo_seg']}s)")

    bloque_fin.extend([
        "",
        "  Salidas generadas:",
        "    MySQL      → tabla registro_experimental (+100 filas, Run_ID=FASE6; "
        "total acumulado: 200)",
        "    CSV        → resultados/csv/fre_casos.csv",
        "    Word       → resultados/fichas_word/FRE_RL.docx (acumulado)",
        "                 resultados/fichas_word/FRE_SVM.docx (acumulado)",
        "                 resultados/fichas_word/FRE_RF.docx (acumulado)",
        "                 resultados/fichas_word/FRE_XGBoost.docx (acumulado)",
        "                 resultados/fichas_word/FRE_LightGBM.docx (acumulado)",
        "    MySQL      → tabla resumen_configuracion (20 filas totales: "
        "10 SMOTE + 10 sin balanceo)",
        "    CSV        → resultados/csv/resumen_configuracion.csv (20 filas)",
        "    Reporte    → resumenes/fase6_sin_smote/reporte_sin_smote.txt",
        "",
        "  Puede confirmar 'Fase 6 confirmada, sigue'.",
        "=" * 65,
    ])
    for l in bloque_fin:
        print(l)
    lineas_reporte.extend(bloque_fin)

    # ------------------------------------------------------------------
    # Guardar reporte
    # ------------------------------------------------------------------
    try:
        with open(RUTA_REPORTE, "w", encoding="utf-8") as f:
            f.write("\n".join(str(l) for l in lineas_reporte))
        print(f"\n  Reporte guardado en: {RUTA_REPORTE}")
    except Exception as e:
        print(f"\n  [ADVERTENCIA] No se pudo guardar el reporte: {e}")


if __name__ == "__main__":
    main()
