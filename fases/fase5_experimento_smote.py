# =============================================================================
# FASE 5 — Experimento Principal CON SMOTE
# Tesis: Comparación de algoritmos de ML para predicción de diabetes tipo 2
# Investigador: Fredy Edgardo Castellon Osorto
# Universidad Nacional Autónoma de Honduras — Campus Choluteca
# =============================================================================
# Ejecuta 100 corridas (5 algoritmos x 2 normalizaciones x 10 folds) con
# SMOTE intra-fold, reutilizando el pipeline validado en fase4_piloto.py
# (generalizado en motor_experimento.py) y parametrizado con config.py.
#
# Cada algoritmo escribe su propia ficha Word acumulativa
# (FRE_RL.docx, FRE_SVM.docx, FRE_RF.docx, FRE_XGBoost.docx,
# FRE_LightGBM.docx) — Fase 6 seguirá agregando fichas a los mismos
# documentos, sin crear archivos nuevos.
# =============================================================================

import os
import sys
import io
import time
import datetime
import contextlib
import numpy as np

RUTA_BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if RUTA_BASE not in sys.path:
    sys.path.insert(0, RUTA_BASE)
sys.path.insert(0, os.path.join(RUTA_BASE, "instrumento"))

import config
from motor_experimento import ejecutar_experimento, cargar_pidd
from fre_logger import FRELogger

RUN_ID = "FASE5"
RUTA_FICHAS_WORD = os.path.join(RUTA_BASE, "resultados", "fichas_word")
RUTA_REPORTE = os.path.join(
    RUTA_BASE, "resumenes", "fase5_experimento", "reporte_experimento_smote.txt")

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
        "  REPORTE FASE 5 — EXPERIMENTO PRINCIPAL CON SMOTE",
        "  Tesis: Comparación de algoritmos ML / Diabetes Tipo 2",
        "  Investigador: Fredy Edgardo Castellon Osorto",
        f"  Fecha y hora: {timestamp}",
        "  Configuración: 5 algoritmos x 2 normalizaciones x 10 folds "
        "x SMOTE (intra-fold) = 100 casos",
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
    # 2. Ejecutar por algoritmo — cada uno con su propia ficha Word
    # ------------------------------------------------------------------
    print(separador("2. EJECUTANDO EXPERIMENTO — 1 CORRIDA POR ALGORITMO"))
    lineas_reporte.append(separador("2. EJECUTANDO EXPERIMENTO — 1 CORRIDA POR ALGORITMO"))

    resultados_totales = []
    resumen_por_algoritmo = {}

    for algoritmo in config.ALGORITMOS:
        nombre_word = config.NOMBRE_ARCHIVO_WORD[algoritmo]
        word_path = os.path.join(RUTA_FICHAS_WORD, nombre_word)

        linea = f"\n  --- {algoritmo} → {nombre_word} ---"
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
            balanceos=[config.BALANCEO_SMOTE],
            run_id=RUN_ID,
            k_folds=config.K_FOLDS,
            X=X, y=y,
            logger=logger,
            observaciones="Fase 5 — experimento completo con SMOTE intra-fold",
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
    # 3. Verificación de integridad (solo Fase 5, antes de Fase 6)
    # ------------------------------------------------------------------
    print(separador("3. VERIFICACIÓN DE INTEGRIDAD"))
    lineas_reporte.append(separador("3. VERIFICACIÓN DE INTEGRIDAD"))

    linea = ("  Nota: en este punto solo existen los 10 Config_ID de Fase 5 "
              "(SMOTE) — la verificación completa de 200 casos / 20 "
              "Config_ID se hace tras Fase 6, según el protocolo.")
    print(linea)
    lineas_reporte.append(linea)

    logger_verif = FRELogger()
    logger_verif.cerrar()
    captura = io.StringIO()
    with contextlib.redirect_stdout(captura):
        logger_verif.verificar_integridad()
    salida_verif = captura.getvalue()
    print(salida_verif, end="")
    lineas_reporte.append(salida_verif.rstrip())

    # ------------------------------------------------------------------
    # 4. Resumen final
    # ------------------------------------------------------------------
    tiempo_total = time.perf_counter() - t_inicio_total
    bloque_fin = [
        separador("4. RESUMEN DE FASE 5"),
        f"  Total de casos registrados : {len(resultados_totales)}",
        f"  Tiempo total                : {tiempo_total/60:.1f} minutos",
        "",
        "  Recall promedio por algoritmo:",
    ]
    for algoritmo, r in resumen_por_algoritmo.items():
        bloque_fin.append(
            f"    {algoritmo:22s}: {r['recall_promedio']:.4f}  "
            f"(min={r['recall_min']:.4f}, max={r['recall_max']:.4f}, "
            f"{r['n_casos']} casos, {r['tiempo_seg']}s)")

    bloque_fin.extend([
        "",
        "  Salidas generadas:",
        "    MySQL      → tabla registro_experimental (+100 filas, Run_ID=FASE5)",
        "    CSV        → resultados/csv/fre_casos.csv",
        "    Word       → resultados/fichas_word/FRE_RL.docx",
        "                 resultados/fichas_word/FRE_SVM.docx",
        "                 resultados/fichas_word/FRE_RF.docx",
        "                 resultados/fichas_word/FRE_XGBoost.docx",
        "                 resultados/fichas_word/FRE_LightGBM.docx",
        "    Reporte    → resumenes/fase5_experimento/reporte_experimento_smote.txt",
        "",
        "  Puede confirmar 'Fase 5 confirmada, sigue'.",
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
