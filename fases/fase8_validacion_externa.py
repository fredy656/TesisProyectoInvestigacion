# =============================================================================
# FASE 8 — Validación Externa (Frankfurt Hospital Diabetes Dataset)
# Tesis: Comparación de algoritmos de ML para predicción de diabetes tipo 2
# Investigador: Fredy Edgardo Castellon Osorto
# Universidad Nacional Autónoma de Honduras — Campus Choluteca
# =============================================================================
# 1. Identifica la mejor configuración (mayor Recall promedio) en
#    resumen_configuracion.
# 2. Reentrena esa configuración con el dataset PIDD COMPLETO (768 casos,
#    sin folds — el modelo final para producción usa todos los datos
#    disponibles de entrenamiento).
# 3. Evalúa ese modelo sobre Frankfurt (2000 casos) SIN reentrenar —
#    validación externa real: datos que el modelo nunca vio.
# 4. Registra el caso 201 en MySQL/CSV/Word (Run_ID='FASE8', K_Folds=1 —
#    vive fuera de la matriz de validación cruzada de 200 casos a
#    propósito; verificar_integridad() ya está actualizado para no
#    incluir este Run_ID en su chequeo de "10 filas por Config_ID").
# 5. Serializa el modelo final (imputer + scaler + [SMOTE] + algoritmo)
#    en modelos/modelo_final.pkl con imblearn.pipeline.Pipeline, para que
#    el paso de SMOTE se omita automáticamente al predecir (nunca se
#    aplica sobre datos de prueba).
# =============================================================================

import os
import sys
import time
import pickle
import datetime

import joblib
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix
)
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
import mysql.connector

RUTA_BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if RUTA_BASE not in sys.path:
    sys.path.insert(0, RUTA_BASE)
sys.path.insert(0, os.path.join(RUTA_BASE, "instrumento"))

import config
from fre_logger import FRELogger

RUN_ID = "FASE8"
CONFIG_ID = "VALEXT"
RUTA_MODELO = os.path.join(config.RUTA_MODELOS, "modelo_final.pkl")
RUTA_WORD = os.path.join(config.RUTA_FICHAS_WORD, "FRE_Validacion_Externa.docx")
RUTA_REPORTE = os.path.join(
    config.RUTA_RESUMENES, "fase8_validacion", "reporte_validacion_externa.txt")

os.makedirs(config.RUTA_MODELOS, exist_ok=True)
os.makedirs(os.path.dirname(RUTA_REPORTE), exist_ok=True)


def separador(titulo=""):
    linea = "=" * 65
    return f"\n{linea}\n  {titulo}\n{linea}" if titulo else linea


def obtener_mejor_configuracion():
    conn = mysql.connector.connect(**config.DB_CONFIG)
    cur = conn.cursor(dictionary=True)
    cur.execute("""
        SELECT Config_ID, Algoritmo, Normalizacion, Balanceo, Recall_Promedio
        FROM resumen_configuracion
        ORDER BY Recall_Promedio DESC
        LIMIT 1
    """)
    mejor = cur.fetchone()
    conn.close()
    return mejor


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass

    t_inicio = time.perf_counter()
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lineas_reporte = []

    encabezado = [
        "=" * 65,
        "  REPORTE FASE 8 — VALIDACIÓN EXTERNA (Frankfurt)",
        "  Tesis: Comparación de algoritmos ML / Diabetes Tipo 2",
        "  Investigador: Fredy Edgardo Castellon Osorto",
        f"  Fecha y hora: {timestamp}",
        "=" * 65,
    ]
    for l in encabezado:
        print(l)
    lineas_reporte.extend(encabezado)

    # ------------------------------------------------------------------
    # 1. Identificar la mejor configuración
    # ------------------------------------------------------------------
    bloque = [separador("1. IDENTIFICANDO LA MEJOR CONFIGURACIÓN")]
    for l in bloque:
        print(l)
    lineas_reporte.extend(bloque)

    mejor = obtener_mejor_configuracion()
    algoritmo = mejor["Algoritmo"]
    normalizacion = mejor["Normalizacion"]
    balanceo = mejor["Balanceo"]
    recall_cv = float(mejor["Recall_Promedio"])

    linea = (f"  Mejor configuración (por Recall promedio en validación cruzada):\n"
              f"    Algoritmo      : {algoritmo}\n"
              f"    Normalización  : {normalizacion}\n"
              f"    Balanceo       : {balanceo}\n"
              f"    Config_ID      : {mejor['Config_ID']}\n"
              f"    Recall promedio (CV, 10 folds): {recall_cv:.4f}")
    print(linea)
    lineas_reporte.append(linea)

    # ------------------------------------------------------------------
    # 2. Cargar datasets
    # ------------------------------------------------------------------
    bloque = [separador("2. CARGANDO DATASETS (PIDD completo + Frankfurt)")]
    for l in bloque:
        print(l)
    lineas_reporte.extend(bloque)

    with open(config.PKL_PIDD, "rb") as f:
        df_pidd = pickle.load(f)
    with open(config.PKL_FRANKFURT, "rb") as f:
        df_frank = pickle.load(f)

    X_train = df_pidd.drop(columns=["Outcome"]).values
    y_train = df_pidd["Outcome"].values
    X_test = df_frank.drop(columns=["Outcome"]).values
    y_test = df_frank["Outcome"].values

    n_train_pos = int((y_train == 1).sum())
    n_train_neg = int((y_train == 0).sum())

    linea = (f"  PIDD (entrenamiento completo): {X_train.shape[0]} muestras "
              f"({n_train_pos} positivos, {n_train_neg} negativos)\n"
              f"  Frankfurt (prueba externa)   : {X_test.shape[0]} muestras "
              f"({int((y_test==1).sum())} positivos, {int((y_test==0).sum())} negativos)")
    print(linea)
    lineas_reporte.append(linea)

    # ------------------------------------------------------------------
    # 3. Construir y entrenar el pipeline (Imputer -> Scaler -> [SMOTE] -> modelo)
    # ------------------------------------------------------------------
    bloque = [separador("3. ENTRENANDO EL MODELO FINAL CON PIDD COMPLETO")]
    for l in bloque:
        print(l)
    lineas_reporte.extend(bloque)

    pasos = [
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", config.NORMALIZACIONES[normalizacion]()),
    ]
    if balanceo == config.BALANCEO_SMOTE:
        pasos.append(("smote", SMOTE(random_state=config.RANDOM_STATE)))
    pasos.append(("modelo", config.ALGORITMOS[algoritmo]()))

    pipeline = ImbPipeline(pasos)

    t0 = time.perf_counter()
    pipeline.fit(X_train, y_train)
    tiempo_entrenamiento = time.perf_counter() - t0

    linea = (f"  Pipeline: {' -> '.join(nombre for nombre, _ in pasos)}\n"
              f"  Entrenado sobre los {X_train.shape[0]} casos de PIDD "
              f"(SMOTE aplicado solo al entrenamiento, si corresponde)\n"
              f"  Tiempo de entrenamiento: {tiempo_entrenamiento:.2f}s")
    print(linea)
    lineas_reporte.append(linea)

    # ------------------------------------------------------------------
    # 4. Evaluar sobre Frankfurt (sin reentrenar)
    # ------------------------------------------------------------------
    bloque = [separador("4. EVALUANDO SOBRE FRANKFURT (sin reentrenar)")]
    for l in bloque:
        print(l)
    lineas_reporte.extend(bloque)

    t0 = time.perf_counter()
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    tiempo_prediccion = time.perf_counter() - t0

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    auc = roc_auc_score(y_test, y_proba)
    cm = confusion_matrix(y_test, y_pred)
    vn, fp, fn, vp = cm.ravel()

    linea = (f"  Accuracy   = {acc:.4f}  ({config.calificar_metrica(acc)})\n"
              f"  Precision  = {prec:.4f}  ({config.calificar_metrica(prec)})\n"
              f"  Recall     = {rec:.4f}  ({config.calificar_metrica(rec)})  <- VD principal\n"
              f"  F1-Score   = {f1:.4f}  ({config.calificar_metrica(f1)})\n"
              f"  AUC-ROC    = {auc:.4f}  ({config.calificar_metrica(auc, es_auc=True)})\n"
              f"  Matriz de confusión: VP={vp} FP={fp} FN={fn} VN={vn}\n"
              f"  Tiempo de predicción: {tiempo_prediccion:.4f}s")
    print(linea)
    lineas_reporte.append(linea)

    linea = (f"\n  Comparación: Recall en validación cruzada (PIDD, 10 folds) = "
              f"{recall_cv:.4f}  vs  Recall en validación externa (Frankfurt) = "
              f"{rec:.4f}  (diferencia = {rec - recall_cv:+.4f})")
    print(linea)
    lineas_reporte.append(linea)

    # ------------------------------------------------------------------
    # 5. Registrar el caso 201 (FRELogger)
    # ------------------------------------------------------------------
    bloque = [separador("5. REGISTRANDO EL CASO EN FRELogger")]
    for l in bloque:
        print(l)
    lineas_reporte.extend(bloque)

    logger = FRELogger(word_path=RUTA_WORD)
    datos = {
        "Run_ID": RUN_ID,
        "Config_ID": CONFIG_ID,
        "Algoritmo": algoritmo,
        "Normalizacion": normalizacion,
        "Balanceo": balanceo,
        "Fold": 1,
        "K_Folds": 1,
        "N_train": int(X_train.shape[0]),
        "N_test": int(X_test.shape[0]),
        "N_train_pos": n_train_pos,
        "N_train_neg": n_train_neg,
        "VP": int(vp), "FP": int(fp), "FN": int(fn), "VN": int(vn),
        "Accuracy": acc, "Precision_val": prec, "Recall": rec,
        "F1": f1, "AUC_ROC": auc,
        "Tiempo_seg": tiempo_entrenamiento + tiempo_prediccion,
        "Observaciones": (
            f"Validación externa — modelo entrenado con PIDD completo "
            f"(configuración ganadora por Recall promedio en CV: "
            f"{mejor['Config_ID']}, Recall CV={recall_cv:.4f}), evaluado "
            f"sobre Frankfurt Hospital Diabetes Dataset sin reentrenar."),
    }
    caso_id = logger.registrar(datos)
    logger.cerrar()

    linea = f"  [OK] Caso registrado con Caso_ID={caso_id} en MySQL, CSV y {os.path.basename(RUTA_WORD)}"
    print(linea)
    lineas_reporte.append(linea)

    # ------------------------------------------------------------------
    # 6. Serializar el modelo final
    # ------------------------------------------------------------------
    bloque = [separador("6. SERIALIZANDO EL MODELO FINAL")]
    for l in bloque:
        print(l)
    lineas_reporte.extend(bloque)

    joblib.dump({
        "pipeline": pipeline,
        "algoritmo": algoritmo,
        "normalizacion": normalizacion,
        "balanceo": balanceo,
        "columnas": list(df_pidd.drop(columns=["Outcome"]).columns),
        "recall_cv": recall_cv,
        "recall_externo_frankfurt": rec,
        "fecha_entrenamiento": timestamp,
    }, RUTA_MODELO)

    linea = f"  [OK] Modelo guardado en: {RUTA_MODELO}"
    print(linea)
    lineas_reporte.append(linea)

    # ------------------------------------------------------------------
    # Resultado final
    # ------------------------------------------------------------------
    tiempo_total = time.perf_counter() - t_inicio
    bloque_fin = [
        separador("RESULTADO FINAL"),
        f"  Configuración final: {algoritmo} + {normalizacion} + {balanceo}",
        f"  Recall en validación cruzada (PIDD) : {recall_cv:.4f}",
        f"  Recall en validación externa (Frankfurt): {rec:.4f}",
        f"  Tiempo total: {tiempo_total:.2f}s",
        "",
        "  Salidas generadas:",
        "    MySQL      → registro_experimental (+1 fila, Caso_ID="
        f"{caso_id}, Run_ID=FASE8)",
        "    CSV        → resultados/csv/fre_casos.csv",
        "    Word       → resultados/fichas_word/FRE_Validacion_Externa.docx",
        "    Modelo     → modelos/modelo_final.pkl",
        "    Reporte    → resumenes/fase8_validacion/reporte_validacion_externa.txt",
        "",
        "  Puede confirmar 'Fase 8 confirmada, sigue'.",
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
