# =============================================================================
# FASE 4 — Prueba Piloto (Sanity Check)
# Tesis: Comparación de algoritmos de ML para predicción de diabetes tipo 2
# Investigador: Fredy Edgardo Castellon Osorto
# Universidad Nacional Autónoma de Honduras — Campus Choluteca
# =============================================================================
# Valida el pipeline completo con una configuración mínima:
#   Algoritmo    : SVM (SVC)
#   Normalización: MinMax Scaling
#   Balanceo     : SMOTE intra-fold
#   K-Folds      : 2 (solo para prueba rápida)
#   Run_ID       : PILOTO
#
# Requisito previo: haber ejecutado create_tabla.sql en phpMyAdmin.
# =============================================================================

import os
import sys
import time
import pickle
import datetime
import numpy  as np

from sklearn.svm               import SVC
from sklearn.preprocessing     import MinMaxScaler
from sklearn.model_selection   import StratifiedKFold
from sklearn.impute             import SimpleImputer
from sklearn.metrics           import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix
)
from imblearn.over_sampling    import SMOTE

# FRELogger desde instrumento/
RUTA_BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(RUTA_BASE, "instrumento"))
from fre_logger import FRELogger

PKL_PIDD    = os.path.join(RUTA_BASE, "data_procesada", "pidd_preprocessed.pkl")
WORD_PILOTO = os.path.join(RUTA_BASE, "resultados", "fichas_word", "FRE_Piloto.docx")
RUTA_REPORTE = os.path.join(RUTA_BASE, "resumenes", "fase4_piloto", "reporte_piloto.txt")

os.makedirs(os.path.dirname(RUTA_REPORTE), exist_ok=True)

K_PILOTO    = 2
RUN_ID      = "PILOTO"
CONFIG_ID   = "PILOTO"
RANDOM_STATE = 42


def separador(titulo=""):
    linea = "=" * 65
    return f"\n{linea}\n  {titulo}\n{linea}" if titulo else linea


def main():
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lineas_reporte = []

    encabezado = [
        "=" * 65,
        "  REPORTE PILOTO — FASE 4",
        "  Tesis: Comparación de algoritmos ML / Diabetes Tipo 2",
        "  Investigador: Fredy Edgardo Castellon Osorto",
        f"  Fecha y hora: {timestamp}",
        "  Configuración: SVM + MinMax + SMOTE — k=2 folds",
        "=" * 65,
    ]
    for l in encabezado:
        print(l)
    lineas_reporte.extend(encabezado)

    # ------------------------------------------------------------------
    # 1. Cargar dataset preprocesado
    # ------------------------------------------------------------------
    print(separador("1. CARGANDO DATASET PIDD"))
    lineas_reporte.append(separador("1. CARGANDO DATASET PIDD"))

    with open(PKL_PIDD, "rb") as f:
        df = pickle.load(f)

    X = df.drop(columns=["Outcome"]).values
    y = df["Outcome"].values
    print(f"  [OK] PIDD cargado: {X.shape[0]} muestras × {X.shape[1]} características")
    print(f"  [OK] Clases → 0: {(y==0).sum()}  1: {(y==1).sum()}")
    lineas_reporte.append(f"  [OK] {X.shape[0]} muestras × {X.shape[1]} características")
    lineas_reporte.append(f"  [OK] Clases → 0: {(y==0).sum()}  1: {(y==1).sum()}")

    # ------------------------------------------------------------------
    # 2. Inicializar FRELogger
    # ------------------------------------------------------------------
    print(separador("2. INICIALIZANDO FRELogger"))
    lineas_reporte.append(separador("2. INICIALIZANDO FRELogger"))

    logger = FRELogger(word_path=WORD_PILOTO)
    print("  [OK] Conexión MySQL establecida")
    print("  [OK] CSV listo en resultados/csv/fre_casos.csv")
    print(f"  [OK] Word listo en {WORD_PILOTO}")
    lineas_reporte.append("  [OK] FRELogger inicializado (MySQL + CSV + Word)")

    # ------------------------------------------------------------------
    # 3. Pipeline SVM + MinMax + SMOTE — k=2 folds
    # ------------------------------------------------------------------
    print(separador("3. EJECUTANDO PIPELINE PILOTO"))
    lineas_reporte.append(separador("3. EJECUTANDO PIPELINE PILOTO"))

    skf   = StratifiedKFold(n_splits=K_PILOTO, shuffle=True, random_state=RANDOM_STATE)
    casos = []

    for fold_idx, (train_idx, test_idx) in enumerate(skf.split(X, y), start=1):
        t_inicio = time.perf_counter()

        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        # — Paso 1: Imputación (solo sobre train; transform sobre test)
        imputer = SimpleImputer(strategy="median")
        X_train = imputer.fit_transform(X_train)
        X_test  = imputer.transform(X_test)

        # — Paso 2: Normalización MinMax
        scaler  = MinMaxScaler()
        X_train = scaler.fit_transform(X_train)
        X_test  = scaler.transform(X_test)

        # — Paso 3: SMOTE intra-fold (solo en train)
        smote   = SMOTE(random_state=RANDOM_STATE)
        X_train, y_train = smote.fit_resample(X_train, y_train)

        # — Paso 4: Entrenamiento SVM
        modelo = SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE)
        modelo.fit(X_train, y_train)

        # — Paso 5: Predicción y métricas
        y_pred  = modelo.predict(X_test)
        y_proba = modelo.predict_proba(X_test)[:, 1]

        acc  = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec  = recall_score(y_test, y_pred, zero_division=0)
        f1   = f1_score(y_test, y_pred, zero_division=0)
        auc  = roc_auc_score(y_test, y_proba)
        cm   = confusion_matrix(y_test, y_pred)
        vn, fp, fn, vp = cm.ravel()

        t_fin    = time.perf_counter()
        tiempo   = round(t_fin - t_inicio, 4)

        n_train_pos = int((y[train_idx] == 1).sum())
        n_train_neg = int((y[train_idx] == 0).sum())

        datos = {
            "Run_ID":        RUN_ID,
            "Config_ID":     CONFIG_ID,
            "Algoritmo":     "SVM",
            "Normalizacion": "MinMax Scaling",
            "Balanceo":      "SMOTE (intra-fold)",
            "Fold":          fold_idx,
            "K_Folds":       K_PILOTO,
            "N_train":       len(train_idx),
            "N_test":        len(test_idx),
            "N_train_pos":   n_train_pos,
            "N_train_neg":   n_train_neg,
            "VP":            int(vp),
            "FP":            int(fp),
            "FN":            int(fn),
            "VN":            int(vn),
            "Accuracy":      acc,
            "Precision_val": prec,
            "Recall":        rec,
            "F1":            f1,
            "AUC_ROC":       auc,
            "Tiempo_seg":    tiempo,
            "Observaciones": "Caso piloto — validación del pipeline FRELogger",
        }

        caso_id = logger.registrar(datos)
        casos.append(datos)

        linea = (f"  Fold {fold_idx}/{K_PILOTO} → "
                 f"Recall={rec:.4f}  F1={f1:.4f}  AUC={auc:.4f}  "
                 f"Tiempo={tiempo:.2f}s  Caso_ID={caso_id}")
        print(linea)
        lineas_reporte.append(linea)

    logger.cerrar()
    print("  [OK] FRELogger cerrado — MySQL, CSV y Word guardados")
    lineas_reporte.append("  [OK] FRELogger cerrado correctamente")

    # ------------------------------------------------------------------
    # 4. Resumen del piloto
    # ------------------------------------------------------------------
    bloque_fin = [
        separador("4. RESUMEN DEL PILOTO"),
        f"  Casos registrados : {len(casos)}",
        f"  Recall promedio   : {np.mean([c['Recall'] for c in casos]):.4f}",
        f"  F1 promedio       : {np.mean([c['F1'] for c in casos]):.4f}",
        f"  AUC promedio      : {np.mean([c['AUC_ROC'] for c in casos]):.4f}",
        "",
        "  Salidas generadas:",
        "    MySQL      → tabla registro_experimental (2 filas PILOTO)",
        "    CSV        → resultados/csv/fre_casos.csv",
        "    Word       → resultados/fichas_word/FRE_Piloto.docx",
        "    Reporte    → resumenes/fase4_piloto/reporte_piloto.txt",
        "",
        "  Pipeline anti-leakage verificado:",
        "    Imputer  → fit en train, transform en test  [OK]",
        "    Scaler   → fit en train, transform en test  [OK]",
        "    SMOTE    → solo en train                    [OK]",
        "",
        "  Puede confirmar 'Fase 4 confirmada, sigue'.",
        "=" * 65,
    ]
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
