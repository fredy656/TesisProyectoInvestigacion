# =============================================================================
# config.py — Variables globales parametrizables del experimento
# Tesis: Comparación de algoritmos de ML para predicción de diabetes tipo 2
# Investigador: Fredy Edgardo Castellon Osorto
# Universidad Nacional Autónoma de Honduras — Campus Choluteca
# =============================================================================
# Módulo único de configuración. Se importa desde cualquier fase (fases/*.py),
# desde la interfaz Tkinter y desde el dashboard de Streamlit sin rutas
# relativas complicadas:
#
#   import sys, os
#   sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
#   import config
#
# o si el script ya vive en la raíz del proyecto: `import config` directo.
# =============================================================================

import os

from sklearn.linear_model    import LogisticRegression
from sklearn.svm             import SVC
from sklearn.ensemble        import RandomForestClassifier
from sklearn.preprocessing   import MinMaxScaler, StandardScaler
from xgboost                 import XGBClassifier
from lightgbm                import LGBMClassifier

# ---------------------------------------------------------------------------
# Rutas base del proyecto
# ---------------------------------------------------------------------------
RUTA_BASE        = os.path.dirname(os.path.abspath(__file__))
RUTA_DATA        = os.path.join(RUTA_BASE, "data")
RUTA_PROCESADA   = os.path.join(RUTA_BASE, "data_procesada")
RUTA_INSTRUMENTO = os.path.join(RUTA_BASE, "instrumento")
RUTA_GRAFICAS    = os.path.join(RUTA_BASE, "graficas")
RUTA_RESUMENES   = os.path.join(RUTA_BASE, "resumenes")
RUTA_RESULTADOS  = os.path.join(RUTA_BASE, "resultados")
RUTA_CSV         = os.path.join(RUTA_RESULTADOS, "csv")
RUTA_FICHAS_WORD = os.path.join(RUTA_RESULTADOS, "fichas_word")
RUTA_MODELOS     = os.path.join(RUTA_BASE, "modelos")
RUTA_DASHBOARD   = os.path.join(RUTA_BASE, "dashboard")

CSV_PIDD         = os.path.join(RUTA_DATA, "PimaIndiansDiabetesDatabase.csv")
CSV_FRANKFURT    = os.path.join(RUTA_DATA, "FrankfurtHospitalDiabetesDataset.csv")
PKL_PIDD         = os.path.join(RUTA_PROCESADA, "pidd_preprocessed.pkl")
PKL_FRANKFURT    = os.path.join(RUTA_PROCESADA, "frankfurt_preprocessed.pkl")

# ---------------------------------------------------------------------------
# Parámetros metodológicos fijos (aprobados por el asesor — no modificar)
# ---------------------------------------------------------------------------
K_FOLDS      = 10
RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# Algoritmos disponibles
# Cada valor es una función fábrica: se llama una vez POR FOLD para obtener
# una instancia nueva y evitar arrastrar estado entrenado entre folds.
# ---------------------------------------------------------------------------
ALGORITMOS = {
    "Regresión Logística": lambda: LogisticRegression(
        random_state=RANDOM_STATE, max_iter=1000
    ),
    "SVM": lambda: SVC(
        kernel="rbf", probability=True, random_state=RANDOM_STATE
    ),
    "Random Forest": lambda: RandomForestClassifier(
        random_state=RANDOM_STATE, n_jobs=-1
    ),
    "XGBoost": lambda: XGBClassifier(
        random_state=RANDOM_STATE, eval_metric="logloss", n_jobs=-1
    ),
    "LightGBM": lambda: LGBMClassifier(
        random_state=RANDOM_STATE, n_jobs=-1, verbose=-1
    ),
}

# ---------------------------------------------------------------------------
# Técnicas de normalización disponibles
# Cada valor es una función fábrica: se llama una vez por fold (fit en train).
# ---------------------------------------------------------------------------
NORMALIZACIONES = {
    "MinMax Scaling":            lambda: MinMaxScaler(),
    "Z-score Standardization":   lambda: StandardScaler(),
}

# ---------------------------------------------------------------------------
# Opciones de balanceo de clases
# ---------------------------------------------------------------------------
BALANCEO_SMOTE     = "SMOTE (intra-fold)"
BALANCEO_SIN       = "Sin balanceo"
OPCIONES_BALANCEO  = [BALANCEO_SMOTE, BALANCEO_SIN]

# Etiqueta especial usada en la interfaz Tkinter para seleccionar ambas
# opciones de una lista a la vez (normalización o balanceo), en vez de
# tratarse como un tercer valor real dentro del experimento.
ETIQUETA_AMBAS = "Ambas"


def expandir_seleccion(seleccion, opciones_disponibles):
    """
    Expande la etiqueta ETIQUETA_AMBAS a todas las opciones reales.

    seleccion: str o list[str] — lo elegido en la interfaz (puede incluir
               "Ambas").
    opciones_disponibles: list[str] — universo real de opciones (p.ej.
               list(NORMALIZACIONES.keys()) u OPCIONES_BALANCEO).

    Retorna siempre list[str] sin duplicados, preservando el orden de
    opciones_disponibles.
    """
    if isinstance(seleccion, str):
        seleccion = [seleccion]

    if ETIQUETA_AMBAS in seleccion:
        return list(opciones_disponibles)

    return [op for op in opciones_disponibles if op in seleccion]


# ---------------------------------------------------------------------------
# Config_ID — identificador corto y único por combinación real
# (5 algoritmos x 2 normalizaciones x 2 balanceos = 20 Config_ID distintos,
# cada uno con exactamente K_FOLDS filas en registro_experimental)
# ---------------------------------------------------------------------------
ABREV_ALGORITMO = {
    "Regresión Logística": "RL",
    "SVM": "SVM",
    "Random Forest": "RF",
    "XGBoost": "XGB",
    "LightGBM": "LGBM",
}

ABREV_NORMALIZACION = {
    "MinMax Scaling": "MM",
    "Z-score Standardization": "ZS",
}

ABREV_BALANCEO = {
    BALANCEO_SMOTE: "SM",
    BALANCEO_SIN: "NS",
}


def generar_config_id(algoritmo, normalizacion, balanceo):
    """Config_ID corto p.ej. 'RL-MM-SM' — único por combinación real."""
    return (f"{ABREV_ALGORITMO[algoritmo]}-"
            f"{ABREV_NORMALIZACION[normalizacion]}-"
            f"{ABREV_BALANCEO[balanceo]}")


# ---------------------------------------------------------------------------
# Ficha Word por algoritmo — Fase 5 y Fase 6 acumulan fichas en el MISMO
# documento por algoritmo (no uno nuevo por fase), según el roadmap del
# protocolo (resumenes/resumen_general/COMANDOS_POR_FASE.txt).
# ---------------------------------------------------------------------------
NOMBRE_ARCHIVO_WORD = {
    "Regresión Logística": "FRE_RL.docx",
    "SVM": "FRE_SVM.docx",
    "Random Forest": "FRE_RF.docx",
    "XGBoost": "FRE_XGBoost.docx",
    "LightGBM": "FRE_LightGBM.docx",
}


# ---------------------------------------------------------------------------
# Configuración de conexión MySQL (debe coincidir con instrumento/fre_logger.py)
# ---------------------------------------------------------------------------
DB_CONFIG = {
    "host":     "localhost",
    "user":     "root",
    "password": "",
    "database": "tesis_fre",
}

# ---------------------------------------------------------------------------
# Modo Demostración — base de datos, CSV y Word COMPLETAMENTE separados de
# los datos reales del experimento. Se usa desde la interfaz gráfica cuando
# alguien quiere probar el panel sin ningún riesgo de tocar registro_
# experimental, resumen_configuracion, fre_casos.csv ni las fichas Word
# reales — sin importar qué Run_ID escriba.
# ---------------------------------------------------------------------------
DB_CONFIG_DEMO = {
    "host":     "localhost",
    "user":     "root",
    "password": "",
    "database": "tesis_fre_demo",
}

RUTA_CSV_DEMO_DIR      = os.path.join(RUTA_CSV, "demo")
RUTA_CSV_DEMO          = os.path.join(RUTA_CSV_DEMO_DIR, "fre_casos_demo.csv")
RUTA_CSV_RESUMEN_DEMO  = os.path.join(RUTA_CSV_DEMO_DIR, "resumen_configuracion_demo.csv")
RUTA_FICHAS_WORD_DEMO  = os.path.join(RUTA_FICHAS_WORD, "demo")

# ---------------------------------------------------------------------------
# Calificación cualitativa de métricas
# Fundamento: Hosmer, Lemeshow y Sturdivant (2013), "Applied Logistic
# Regression", p.177 — adaptado por extensión metodológica a Recall,
# Precision, F1 y Accuracy además de AUC-ROC, según protocolo.
# Rangos cerrados por abajo, abiertos por arriba: [0.5,0.7), [0.7,0.8),
# [0.8,0.9), [0.9, inf).
# ---------------------------------------------------------------------------

def calificar_metrica(valor, es_auc=False):
    """
    Devuelve la calificación cualitativa de una métrica entre 0 y 1.

    valor: float — valor de la métrica (Recall, Precision, F1, Accuracy o
           AUC-ROC).
    es_auc: bool — si True, usa la terminología de "discriminación"
           (estándar para AUC-ROC); si False, usa "desempeño" (Recall,
           Precision, F1, Accuracy).
    """
    if valor < 0.5:
        return "Sin discriminación" if es_auc else "Deficiente"
    elif valor < 0.7:
        return "Discriminación pobre" if es_auc else "Desempeño pobre"
    elif valor < 0.8:
        return "Discriminación aceptable" if es_auc else "Desempeño aceptable"
    elif valor < 0.9:
        return "Discriminación excelente" if es_auc else "Desempeño excelente"
    else:
        return "Discriminación sobresaliente" if es_auc else "Desempeño sobresaliente"


# ---------------------------------------------------------------------------
# Auto-verificación al ejecutar directamente: py -3.13 config.py
# ---------------------------------------------------------------------------

def main():
    import sys
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass
    print("=" * 65)
    print("  CONFIG.PY — VERIFICACIÓN DE CONFIGURACIÓN GLOBAL")
    print("=" * 65)
    print(f"  RUTA_BASE        : {RUTA_BASE}")
    print(f"  K_FOLDS          : {K_FOLDS}")
    print(f"  RANDOM_STATE     : {RANDOM_STATE}")
    print(f"  Algoritmos ({len(ALGORITMOS)})    : {list(ALGORITMOS.keys())}")
    print(f"  Normalizaciones ({len(NORMALIZACIONES)}): {list(NORMALIZACIONES.keys())}")
    print(f"  Balanceo         : {OPCIONES_BALANCEO}")
    print()

    total_casos = len(ALGORITMOS) * len(NORMALIZACIONES) * K_FOLDS
    print(f"  Casos por experimento (5 algoritmos x 2 normalizaciones x "
          f"{K_FOLDS} folds) = {total_casos}")

    print()
    print("  Prueba de fábricas — instanciando cada algoritmo y scaler:")
    for nombre, fabrica in ALGORITMOS.items():
        modelo = fabrica()
        print(f"    [OK] {nombre:25s} → {type(modelo).__name__}")
    for nombre, fabrica in NORMALIZACIONES.items():
        scaler = fabrica()
        print(f"    [OK] {nombre:25s} → {type(scaler).__name__}")

    print()
    print("  Prueba de expandir_seleccion('Ambas', OPCIONES_BALANCEO):")
    print(f"    → {expandir_seleccion(ETIQUETA_AMBAS, OPCIONES_BALANCEO)}")

    print()
    print("  Prueba de calificar_metrica():")
    for v in [0.45, 0.65, 0.75, 0.85, 0.95]:
        print(f"    {v} → {calificar_metrica(v)}")
    print(f"    0.45 (AUC-ROC) → {calificar_metrica(0.45, es_auc=True)}")

    print()
    print("  [OK] config.py cargado y verificado correctamente.")
    print("=" * 65)


if __name__ == "__main__":
    main()
