# =============================================================================
# motor_experimento.py — Motor de ejecución del pipeline experimental
# Tesis: Comparación de algoritmos de ML para predicción de diabetes tipo 2
# Investigador: Fredy Edgardo Castellon Osorto
# Universidad Nacional Autónoma de Honduras — Campus Choluteca
# =============================================================================
# Generaliza el pipeline anti-leakage validado en fases/fase4_piloto.py
# (Imputer -> Scaler -> [SMOTE] -> modelo -> métricas -> FRELogger),
# parametrizado con config.py. Lo reutilizan:
#   - interfaz_tkinter.py (corridas manuales/exploratorias)
#   - fases/fase5_experimento_smote.py (100 casos CON SMOTE)
#   - fases/fase6_experimento_sin_smote.py (100 casos SIN SMOTE)
# =============================================================================

import os
import sys
import time
import pickle

from sklearn.model_selection import StratifiedKFold
from sklearn.impute          import SimpleImputer
from sklearn.metrics         import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix
)
from imblearn.over_sampling  import SMOTE

RUTA_BASE = os.path.dirname(os.path.abspath(__file__))
if RUTA_BASE not in sys.path:
    sys.path.insert(0, RUTA_BASE)
sys.path.insert(0, os.path.join(RUTA_BASE, "instrumento"))

import config
from fre_logger import FRELogger


def cargar_pidd():
    """Carga X, y desde data_procesada/pidd_preprocessed.pkl."""
    with open(config.PKL_PIDD, "rb") as f:
        df = pickle.load(f)
    X = df.drop(columns=["Outcome"]).values
    y = df["Outcome"].values
    return X, y


def ejecutar_experimento(algoritmos, normalizaciones, balanceos, run_id,
                          k_folds=None, X=None, y=None, word_path=None,
                          logger=None, observaciones="", callback=None,
                          db_config=None, ruta_csv=None, ruta_csv_resumen=None,
                          ruta_word_dir=None):
    """
    Ejecuta el pipeline completo para cada combinación
    (algoritmo x normalización x balanceo), en k_folds cada una.

    algoritmos, normalizaciones, balanceos: list[str] — SIEMPRE valores
        reales ya expandidos (ver config.expandir_seleccion), nunca
        la etiqueta "Ambas".
    run_id: str — identifica la corrida completa (p.ej. "FASE5", "MANUAL").
    logger: FRELogger opcional ya abierto — si no se da, se crea uno nuevo
        (word_path) y se cierra al finalizar. Si se pasa uno abierto,
        el llamador es responsable de cerrarlo.
    db_config / ruta_csv / ruta_csv_resumen / ruta_word_dir: opcionales,
        se reenvían al FRELogger que se crea internamente (solo aplica si
        no se pasó un `logger` ya armado). Se usan en "Modo Demostración"
        desde la interfaz para que las corridas de prueba nunca toquen
        los datos reales (ver config.DB_CONFIG_DEMO).
    callback: función opcional callback(str) — recibe una línea de
        progreso por cada combinación y cada fold (para GUI o consola).

    Retorna list[dict] con todos los casos registrados.
    """
    k_folds = k_folds or config.K_FOLDS

    if X is None or y is None:
        X, y = cargar_pidd()

    logger_propio = logger is None
    if logger is None:
        logger = FRELogger(word_path=word_path, db_config=db_config,
                            ruta_csv=ruta_csv, ruta_csv_resumen=ruta_csv_resumen,
                            ruta_word_dir=ruta_word_dir)

    resultados = []
    total_combos = len(algoritmos) * len(normalizaciones) * len(balanceos)
    combo_actual = 0

    for algo_nombre in algoritmos:
        for norm_nombre in normalizaciones:
            for bal_nombre in balanceos:
                combo_actual += 1
                config_id = config.generar_config_id(
                    algo_nombre, norm_nombre, bal_nombre)

                if callback:
                    callback(f"[{combo_actual}/{total_combos}] "
                             f"{algo_nombre} + {norm_nombre} + {bal_nombre} "
                             f"(Config_ID={config_id})")

                skf = StratifiedKFold(
                    n_splits=k_folds, shuffle=True,
                    random_state=config.RANDOM_STATE)

                for fold_idx, (train_idx, test_idx) in enumerate(
                        skf.split(X, y), start=1):
                    t0 = time.perf_counter()

                    X_train, X_test = X[train_idx], X[test_idx]
                    y_train, y_test = y[train_idx], y[test_idx]

                    n_train_pos = int((y_train == 1).sum())
                    n_train_neg = int((y_train == 0).sum())

                    # Paso 1: Imputación (fit en train, transform en test)
                    imputer = SimpleImputer(strategy="median")
                    X_train = imputer.fit_transform(X_train)
                    X_test  = imputer.transform(X_test)

                    # Paso 2: Normalización (fit en train, transform en test)
                    scaler  = config.NORMALIZACIONES[norm_nombre]()
                    X_train = scaler.fit_transform(X_train)
                    X_test  = scaler.transform(X_test)

                    # Paso 3: Balanceo — SMOTE solo sobre train, si aplica
                    if bal_nombre == config.BALANCEO_SMOTE:
                        smote = SMOTE(random_state=config.RANDOM_STATE)
                        X_train, y_train = smote.fit_resample(
                            X_train, y_train)

                    # Paso 4: Entrenamiento
                    modelo = config.ALGORITMOS[algo_nombre]()
                    modelo.fit(X_train, y_train)

                    # Paso 5: Predicción y métricas
                    y_pred  = modelo.predict(X_test)
                    y_proba = modelo.predict_proba(X_test)[:, 1]

                    acc  = accuracy_score(y_test, y_pred)
                    prec = precision_score(y_test, y_pred, zero_division=0)
                    rec  = recall_score(y_test, y_pred, zero_division=0)
                    f1   = f1_score(y_test, y_pred, zero_division=0)
                    auc  = roc_auc_score(y_test, y_proba)
                    cm   = confusion_matrix(y_test, y_pred)
                    vn, fp, fn, vp = cm.ravel()

                    tiempo = round(time.perf_counter() - t0, 4)

                    datos = {
                        "Run_ID":        run_id,
                        "Config_ID":     config_id,
                        "Algoritmo":     algo_nombre,
                        "Normalizacion": norm_nombre,
                        "Balanceo":      bal_nombre,
                        "Fold":          fold_idx,
                        "K_Folds":       k_folds,
                        "N_train":       len(train_idx),
                        "N_test":        len(test_idx),
                        "N_train_pos":   n_train_pos,
                        "N_train_neg":   n_train_neg,
                        "VP": int(vp), "FP": int(fp),
                        "FN": int(fn), "VN": int(vn),
                        "Accuracy":      acc,
                        "Precision_val": prec,
                        "Recall":        rec,
                        "F1":            f1,
                        "AUC_ROC":       auc,
                        "Tiempo_seg":    tiempo,
                        "Observaciones": observaciones,
                    }

                    caso_id = logger.registrar(datos)
                    datos["Caso_ID"] = caso_id
                    resultados.append(datos)

                    if callback:
                        callback(f"    Fold {fold_idx}/{k_folds} -> "
                                 f"Recall={rec:.4f} F1={f1:.4f} "
                                 f"AUC={auc:.4f} Caso_ID={caso_id}")

    if logger_propio:
        logger.cerrar()

    return resultados
