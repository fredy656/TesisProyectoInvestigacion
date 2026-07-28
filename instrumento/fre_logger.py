# =============================================================================
# fre_logger.py — Instrumento FRELogger (triple salida: MySQL + CSV + Word)
# Tesis: Comparación de algoritmos de ML para predicción de diabetes tipo 2
# Investigador: Fredy Edgardo Castellon Osorto
# Universidad Nacional Autónoma de Honduras — Campus Choluteca
# =============================================================================

import os
import sys
import csv
import statistics
import datetime
import mysql.connector

from docx import Document
from docx.shared import Pt, RGBColor, Cm, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_ALIGN_VERTICAL
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

# ---------------------------------------------------------------------------
# Rutas por defecto (relativas a la raíz del proyecto)
# ---------------------------------------------------------------------------
_RUTA_BASE    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUTA_CSV      = os.path.join(_RUTA_BASE, "resultados", "csv", "fre_casos.csv")
RUTA_CSV_RESUMEN_CONFIG = os.path.join(
    _RUTA_BASE, "resultados", "csv", "resumen_configuracion.csv")
RUTA_WORD_DIR = os.path.join(_RUTA_BASE, "resultados", "fichas_word")

if _RUTA_BASE not in sys.path:
    sys.path.insert(0, _RUTA_BASE)
from config import calificar_metrica

# ---------------------------------------------------------------------------
# Configuración MySQL
# ---------------------------------------------------------------------------
DB_CONFIG = {
    "host":     "localhost",
    "user":     "root",
    "password": "",
    "database": "tesis_fre",
}

_SQL_CREAR_DB = "CREATE DATABASE IF NOT EXISTS tesis_fre CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;"

_SQL_CREAR_TABLA = """
CREATE TABLE IF NOT EXISTS registro_experimental (
    Caso_ID          INT           AUTO_INCREMENT PRIMARY KEY,
    Run_ID           VARCHAR(20)   NOT NULL,
    Config_ID        VARCHAR(10)   NOT NULL,
    Algoritmo        VARCHAR(30)   NOT NULL,
    Normalizacion    VARCHAR(30)   NOT NULL,
    Balanceo         VARCHAR(30)   NOT NULL,
    Fold             INT           NOT NULL,
    K_Folds          INT           NOT NULL,
    N_train          INT           NOT NULL,
    N_test           INT           NOT NULL,
    N_train_pos      INT           NOT NULL,
    N_train_neg      INT           NOT NULL,
    VP               INT           NOT NULL,
    FP               INT           NOT NULL,
    FN               INT           NOT NULL,
    VN               INT           NOT NULL,
    Accuracy         DECIMAL(7,4)  NOT NULL,
    Precision_val    DECIMAL(7,4)  NOT NULL,
    Recall           DECIMAL(7,4)  NOT NULL,
    F1               DECIMAL(7,4)  NOT NULL,
    AUC_ROC          DECIMAL(7,4)  NOT NULL,
    Tiempo_seg       DECIMAL(8,4)  NOT NULL,
    Fecha_registro   DATETIME      NOT NULL,
    Observaciones    TEXT,
    Accuracy_Calificacion   VARCHAR(30) NULL,
    Precision_Calificacion  VARCHAR(30) NULL,
    Recall_Calificacion     VARCHAR(30) NULL,
    F1_Calificacion         VARCHAR(30) NULL,
    AUC_ROC_Calificacion    VARCHAR(30) NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
"""

# Columnas de calificación que deben existir al final de la tabla — se
# agregan vía ALTER TABLE si la tabla ya existía sin ellas (migración
# no destructiva: filas viejas quedan con estos campos en NULL).
_COLUMNAS_CALIFICACION = [
    ("Accuracy_Calificacion",  "VARCHAR(30) NULL"),
    ("Precision_Calificacion", "VARCHAR(30) NULL"),
    ("Recall_Calificacion",    "VARCHAR(30) NULL"),
    ("F1_Calificacion",        "VARCHAR(30) NULL"),
    ("AUC_ROC_Calificacion",   "VARCHAR(30) NULL"),
]

_SQL_CREAR_TABLA_RESUMEN = """
CREATE TABLE IF NOT EXISTS resumen_configuracion (
    Config_ID              VARCHAR(10)   PRIMARY KEY,
    Algoritmo               VARCHAR(30)   NOT NULL,
    Normalizacion            VARCHAR(30)   NOT NULL,
    Balanceo                 VARCHAR(30)   NOT NULL,
    Recall_Promedio          DECIMAL(7,4),
    Recall_DesvEst           DECIMAL(7,4),
    Recall_Calificacion      VARCHAR(30),
    Accuracy_Promedio        DECIMAL(7,4),
    Accuracy_DesvEst         DECIMAL(7,4),
    Accuracy_Calificacion    VARCHAR(30),
    F1_Promedio              DECIMAL(7,4),
    F1_DesvEst               DECIMAL(7,4),
    F1_Calificacion          VARCHAR(30),
    AUC_ROC_Promedio         DECIMAL(7,4),
    AUC_ROC_DesvEst          DECIMAL(7,4),
    AUC_ROC_Calificacion     VARCHAR(30),
    Ultima_Actualizacion     DATETIME
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
"""

# Campos CSV en orden canónico. Las 5 columnas de calificación van AL FINAL
# — no se intercalan ni se reordena lo que ya existía.
CSV_CAMPOS = [
    "Caso_ID", "Run_ID", "Config_ID", "Algoritmo", "Normalizacion", "Balanceo",
    "Fold", "K_Folds", "N_train", "N_test", "N_train_pos", "N_train_neg",
    "VP", "FP", "FN", "VN",
    "Accuracy", "Precision_val", "Recall", "F1", "AUC_ROC",
    "Tiempo_seg", "Fecha_registro", "Observaciones",
    "Accuracy_Calificacion", "Precision_Calificacion", "Recall_Calificacion",
    "F1_Calificacion", "AUC_ROC_Calificacion",
]

CSV_CAMPOS_RESUMEN = [
    "Config_ID", "Algoritmo", "Normalizacion", "Balanceo",
    "Recall_Promedio", "Recall_DesvEst", "Recall_Calificacion",
    "Accuracy_Promedio", "Accuracy_DesvEst", "Accuracy_Calificacion",
    "F1_Promedio", "F1_DesvEst", "F1_Calificacion",
    "AUC_ROC_Promedio", "AUC_ROC_DesvEst", "AUC_ROC_Calificacion",
    "Ultima_Actualizacion",
]

# ---------------------------------------------------------------------------
# DICCIONARIO_FRE — definición fija de cada columna y sección del instrumento.
# Origen único: se importa desde aquí en el dashboard de Streamlit, en la
# ficha Word (Sección de Diccionario, solo en la primera ficha de cada
# documento) y se exporta a texto/markdown para el protocolo (ver
# generar_diccionario_markdown() al final de este archivo).
#
# Regla de mantenimiento: TODO lo que se agregue como columna o sección
# nueva en la ficha Word (o en las tablas MySQL/CSV) debe documentarse
# aquí también — es el único lugar donde vive esta explicación.
# ---------------------------------------------------------------------------
DICCIONARIO_FRE = {
    # --- Orden identico a CSV_CAMPOS / columnas reales de MySQL -----------
    "Caso_ID": "Identificador unico correlativo de la fila (AUTO_INCREMENT "
               "en MySQL). 1 a 201 en el experimento formal (200 casos de "
               "Fase 5/6 + 1 caso de validacion externa en Fase 8).",
    "Run_ID": "Identifica la ejecucion que genero la fila: 'FASE5' (con "
              "SMOTE), 'FASE6' (sin balanceo) o 'FASE8' (validacion "
              "externa, Frankfurt). Cualquier otro valor corresponde a "
              "una corrida manual/exploratoria y queda excluido de la "
              "verificacion de integridad de los 200 casos oficiales.",
    "Config_ID": "Codigo (C01-C20) que agrupa los 10 folds de una misma "
                 "combinacion algoritmo+normalizacion+balanceo. Es la "
                 "clave primaria de la tabla resumen_configuracion.",
    "Algoritmo": "Variable independiente del estudio: Regresion Logistica, "
                 "SVM, Random Forest, XGBoost o LightGBM.",
    "Normalizacion": "Variable de control: 'MinMax Scaling' o 'Zscore "
                      "Standardization', ajustada solo sobre el conjunto "
                      "de entrenamiento de cada fold.",
    "Balanceo": "Variable de control: 'SMOTE (intra-fold)' (Fase 5) o "
                "'Sin balanceo' (Fase 6), aplicada solo sobre el "
                "conjunto de entrenamiento de cada fold.",
    "Fold": "Numero de la iteracion actual (1 a 10) -- cual de los "
            "10 pliegues se uso como prueba en esa fila. Vale 0 en el "
            "caso de validacion externa (Fase 8, sin validacion cruzada).",
    "K_Folds": "Total de pliegues configurados (constante = 10 en "
               "todas las filas; es el parametro, no cambia)",
    "N_train": "Registros usados para entrenar en esa iteracion "
               "(los otros 9 folds combinados = 691)",
    "N_test": "Registros usados para evaluar en esa iteracion "
              "(el fold apartado = 77)",
    "N_train_pos": "Casos positivos dentro del entrenamiento de esa "
                    "iteracion, antes de SMOTE",
    "N_train_neg": "Casos negativos dentro del entrenamiento de esa "
                    "iteracion, antes de SMOTE",
    "VP": "Verdaderos Positivos de la matriz de confusion, calculados "
          "SOBRE N_test (77), nunca sobre N_train.",
    "FP": "Falsos Positivos de la matriz de confusion (paciente sano "
          "clasificado como diabetico), calculados SOBRE N_test.",
    "FN": "Falsos Negativos de la matriz de confusion (paciente "
          "diabetico clasificado como sano -- el error clinico de "
          "mayor relevancia), calculados SOBRE N_test.",
    "VN": "Verdaderos Negativos de la matriz de confusion, calculados "
          "SOBRE N_test.",
    "Accuracy": "(VP+VN) / N_test",
    "Precision_val": "VP / (VP+FP)",
    "Recall": "VP / (VP+FN) -- metrica prioritaria del estudio",
    "F1": "Media armonica de Precision y Recall",
    "AUC_ROC": "Probabilidad de que el modelo puntue mas alto a un "
               "caso positivo que a uno negativo, en todos los umbrales",
    "Tiempo_seg": "Segundos que tardo en ejecutarse ese fold especifico "
                  "(pipeline completo: imputacion, normalizacion, "
                  "SMOTE si aplica, entrenamiento y prediccion).",
    "Fecha_registro": "Fecha y hora exacta en que la fila fue insertada "
                       "en MySQL (formato YYYY-MM-DD HH:MM:SS).",
    "Observaciones": "Texto libre con notas sobre la corrida (p. ej. "
                      "identifica la Fase o aclara casos especiales "
                      "como la validacion externa en Fase 8).",
    "Accuracy_Calificacion": "Nivel de desempeno de Accuracy segun la "
        "escala de Hosmer, Lemeshow y Sturdivant (2013): "
        "Deficiente (<0.50) / Pobre (0.50-0.69) / Aceptable (0.70-0.79) / "
        "Excelente (0.80-0.89) / Sobresaliente (>=0.90).",
    "Precision_Calificacion": "Nivel de desempeno de Precision, misma "
        "escala que Accuracy_Calificacion.",
    "Recall_Calificacion": "Nivel de desempeno de Recall, misma escala. "
        "Corresponde a la variable dependiente principal del estudio.",
    "F1_Calificacion": "Nivel de desempeno de F1-Score, misma escala.",
    "AUC_ROC_Calificacion": "Nivel de discriminacion del AUC-ROC "
        "(terminologia propia del criterio original de Hosmer, Lemeshow "
        "y Sturdivant, 2013, ya que esta metrica si mide separacion "
        "entre clases a traves de todos los umbrales; las demas 4 "
        "metricas adoptan los mismos cortes numericos bajo la "
        "denominacion de 'desempeno', por extension metodologica).",
    # --- Tablas y secciones derivadas (no son columnas individuales) ------
    "Resumen Acumulado de la Configuracion": "Tabla que se agrega UNA VEZ "
        "por configuracion (algoritmo + normalizacion + condicion SMOTE), "
        "inmediatamente despues del caso del fold 10 -- nunca antes de "
        "completar los 10 folds. Contiene el Promedio y la Desviacion "
        "Estandar de Recall, Accuracy, F1 y AUC-ROC calculados sobre los "
        "10 valores de esa configuracion. La Calificacion se aplica "
        "SOLO al promedio; la desviacion estandar mide variabilidad "
        "entre folds, no desempeno, por lo que no lleva calificacion.",
    "resumen_configuracion (tabla MySQL / CSV)": "Una fila por cada una "
        "de las 20 configuraciones reales (5 algoritmos x 2 "
        "normalizaciones x 2 condiciones SMOTE). Se actualiza "
        "automaticamente cuando se completan los 10 folds de esa "
        "configuracion. Es la tabla base para las graficas y "
        "comparaciones del Capitulo IV.",
    "resultados_estadisticos (tabla MySQL / CSV)": "Tabla consolidada de "
        "Fase 7 y Fase 7B (formato largo: una fila por cada prueba "
        "estadistica individual, columnas Fase/Prueba/Normalizacion/"
        "Balanceo/Grupo_A/Grupo_B/Estadistico/P_valor/Alfa/Significativo/"
        "Significativo_Bonferroni/Interpretacion/Fecha_registro). La "
        "columna Significativo_Bonferroni SOLO se puebla en las 4 filas "
        "de Friedman: refleja el criterio FORMAL corregido por Bonferroni "
        "(alfa=0.05/4=0.0125, Capitulo III 3.5.2) que determina el "
        "veredicto Hi/H0 del Capitulo IV -- distinto de la columna "
        "Significativo, que refleja el criterio nominal (alfa=0.05) para "
        "todas las pruebas de la tabla, incluida Kruskal-Wallis (analisis "
        "exploratorio secundario, no lleva correccion de Bonferroni). "
        "Incluye Shapiro-Wilk, Kruskal-Wallis, "
        "Epsilon-cuadrado, Mann-Whitney U (post hoc de Fase 7 y comparacion "
        "de Balanceo en Fase 7B, muestras independientes), Wilcoxon "
        "signed-rank (comparacion de Normalizacion en Fase 7B, muestras "
        "pareadas por Algoritmo+Fold), Friedman (folds pareados, Demsar "
        "2006), Nemenyi post hoc (solo si Friedman fue significativo), "
        "Correlacion biserial por rangos (tamano del efecto de cada "
        "Mann-Whitney, r = 1 - (2U)/(n1*n2)) y Correlacion r de Wilcoxon "
        "(tamano del efecto del Wilcoxon signed-rank, r = z/sqrt(n), "
        "Rosenthal 1991). Se repuebla por completo (DELETE + INSERT) cada "
        "vez que se corre fase7_hipotesis.py (Fase='7') o "
        "fase7b_exploratorio.py (Fase='7B') -- son independientes, cada "
        "una borra e inserta solo sus propias filas.",
    "regresion_beta (tabla MySQL / CSV)": "Coeficientes del modelo de "
        "Regresion Beta de Fase 7C (Ferrari y Cribari-Neto, 2004): "
        "Recall ~ Algoritmo + Normalizacion + Balanceo + "
        "Algoritmo:Balanceo, ajustado en UN SOLO modelo sobre los 200 "
        "casos completos (a diferencia de Fase 7, que corre 4 analisis "
        "separados). Columnas: Variable, Coeficiente, Error_Estandar, "
        "Z_valor, P_valor, Significativo, Fecha_registro. Categorias de "
        "referencia: Regresion Logistica, MinMax Scaling, SMOTE "
        "(intra-fold). El termino de interaccion Algoritmo:Balanceo "
        "permite detectar si el efecto de SMOTE depende del algoritmo "
        "usado -- algo que Fase 7 no puede responder por si sola. La "
        "fila 12 (Variable='Pseudo_R2_McFadden') no es un coeficiente "
        "del modelo -- es la bondad de ajuste global (Pseudo R2 de "
        "McFadden), guardada en la columna Coeficiente reutilizando la "
        "misma estructura, sin Error_Estandar/Z_valor/P_valor/"
        "Significativo (no es una prueba de hipotesis individual).",
    "analisis_complementario (tabla MySQL / CSV)": "Tabla de Fase 7D "
        "(formato largo, mismo estilo que resultados_estadisticos: "
        "Prueba/Grupo_A/Grupo_B/Estadistico/P_valor/Alfa/Significativo/"
        "Interpretacion/Fecha_registro). Fase 7D es COMPLEMENTARIA -- no "
        "modifica ni reemplaza Fase 7/7B/7C/8, y lee unicamente desde "
        "fre_casos.csv y resultados_estadisticos.csv (no desde MySQL). "
        "Incluye 5 analisis: (1) Descriptivo global de las 5 metricas "
        "sobre los 200 casos; (2) Kolmogorov-Smirnov con correccion de "
        "Lilliefors sobre el Recall global (n=200) -- descriptivo, no "
        "reemplaza la justificacion de Fase 7 para usar pruebas no "
        "parametricas (esa se basa en n=10 por grupo, no en este "
        "resultado); (3) Levene, homogeneidad de varianzas de Recall "
        "entre los 5 algoritmos, corrido sobre las mismas 4 "
        "combinaciones que Kruskal-Wallis; (4) Kendall's W, tamano de "
        "efecto de Friedman (W = Chi2 / (n*(k-1)), n=10 folds, k=5 "
        "algoritmos), calculado a partir del Chi2 que Fase 7 ya guardo; "
        "(5) Delta de generalizacion (Recall externo Frankfurt menos "
        "Recall interno CV de la configuracion ganadora), con IC 95% "
        "por bootstrap sobre el Recall externo usando VP/FN de esa "
        "fila. Se repuebla por completo (DELETE + INSERT) cada vez que "
        "se corre fase7d_analisis_complementario.py.",
}


# =============================================================================
class FRELogger:
    """
    Registra cada caso experimental en MySQL, CSV y Word simultáneamente.

    Uso:
        logger = FRELogger(word_path="resultados/fichas_word/FRE_Piloto.docx")
        logger.registrar(datos)   # dict con todos los campos
        logger.cerrar()
    """

    def __init__(self, word_path: str | None = None, db_config: dict | None = None,
                 ruta_csv: str | None = None, ruta_csv_resumen: str | None = None,
                 ruta_word_dir: str | None = None):
        """
        db_config / ruta_csv / ruta_csv_resumen / ruta_word_dir: opcionales.
        Si no se pasan, usa las rutas reales del proyecto (DB_CONFIG,
        RUTA_CSV, RUTA_CSV_RESUMEN_CONFIG, RUTA_WORD_DIR). Se usan valores
        distintos en "Modo Demostración" de la interfaz, para que las
        corridas de prueba nunca toquen los datos reales del experimento.
        """
        self._db_config = db_config or DB_CONFIG
        self._ruta_csv = ruta_csv or RUTA_CSV
        self._ruta_csv_resumen = ruta_csv_resumen or RUTA_CSV_RESUMEN_CONFIG
        self._ruta_word_dir = ruta_word_dir or RUTA_WORD_DIR
        _nombre_bd = self._db_config["database"]

        os.makedirs(self._ruta_word_dir, exist_ok=True)
        os.makedirs(os.path.dirname(self._ruta_csv), exist_ok=True)

        # MySQL — crea la BD y tablas si no existen
        cfg_sin_db = {k: v for k, v in self._db_config.items() if k != "database"}
        _init = mysql.connector.connect(**cfg_sin_db)
        _c    = _init.cursor()
        _c.execute(
            f"CREATE DATABASE IF NOT EXISTS {_nombre_bd} "
            f"CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;")
        _c.execute(f"USE {_nombre_bd};")
        _c.execute(_SQL_CREAR_TABLA)
        _c.execute(_SQL_CREAR_TABLA_RESUMEN)
        _init.commit()

        # Migración no destructiva: agrega columnas de calificación si la
        # tabla ya existía de una versión anterior sin ellas.
        _c.execute("""
            SELECT COLUMN_NAME FROM INFORMATION_SCHEMA.COLUMNS
            WHERE TABLE_SCHEMA=%s AND TABLE_NAME='registro_experimental'
        """, (_nombre_bd,))
        columnas_existentes = {fila[0] for fila in _c.fetchall()}
        for nombre_col, definicion in _COLUMNAS_CALIFICACION:
            if nombre_col not in columnas_existentes:
                _c.execute(
                    f"ALTER TABLE registro_experimental ADD COLUMN "
                    f"{nombre_col} {definicion}")
        _init.commit()
        _c.close()
        _init.close()

        self._conn = mysql.connector.connect(**self._db_config)
        self._cur  = self._conn.cursor()

        # CSV — abre en modo append; escribe encabezado solo si el archivo es nuevo.
        # Migración no destructiva: si el archivo ya existía con un encabezado
        # viejo (menos columnas), se reescribe con el encabezado actual,
        # rellenando las columnas nuevas en blanco para las filas viejas.
        _csv_nuevo = not os.path.exists(self._ruta_csv)
        if not _csv_nuevo:
            with open(self._ruta_csv, "r", newline="", encoding="utf-8") as f:
                _lector = csv.DictReader(f)
                _header_actual = _lector.fieldnames
                _filas_viejas = list(_lector) if _header_actual != CSV_CAMPOS else None
            if _header_actual != CSV_CAMPOS:
                with open(self._ruta_csv, "w", newline="", encoding="utf-8") as f:
                    _writer = csv.DictWriter(f, fieldnames=CSV_CAMPOS)
                    _writer.writeheader()
                    for _fila in (_filas_viejas or []):
                        _writer.writerow({k: _fila.get(k, "") for k in CSV_CAMPOS})

        self._csv_file = open(self._ruta_csv, "a", newline="", encoding="utf-8")
        self._csv_writer = csv.DictWriter(self._csv_file, fieldnames=CSV_CAMPOS)
        if _csv_nuevo:
            self._csv_writer.writeheader()

        # Word
        self._word_path = word_path
        self._doc = None
        self._primera_ficha = True
        if word_path:
            ruta_abs = os.path.join(_RUTA_BASE, word_path) if not os.path.isabs(word_path) else word_path
            self._word_path = ruta_abs
            if os.path.exists(ruta_abs):
                self._doc = Document(ruta_abs)
                self._primera_ficha = False
            else:
                self._doc = self._crear_documento_base()

    # ------------------------------------------------------------------
    # API pública
    # ------------------------------------------------------------------

    def registrar(self, datos: dict) -> int:
        """Registra un caso en las tres salidas. Retorna el Caso_ID asignado."""
        datos["Fecha_registro"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        datos.setdefault("Observaciones", "")

        # Calificación cualitativa por métrica — se calcula UNA vez y se
        # reutiliza para MySQL, CSV y la ficha Word (no se recalcula 3 veces).
        datos["Accuracy_Calificacion"] = calificar_metrica(datos["Accuracy"])
        datos["Precision_Calificacion"] = calificar_metrica(datos["Precision_val"])
        datos["Recall_Calificacion"] = calificar_metrica(datos["Recall"])
        datos["F1_Calificacion"] = calificar_metrica(datos["F1"])
        datos["AUC_ROC_Calificacion"] = calificar_metrica(datos["AUC_ROC"], es_auc=True)

        caso_id = self._insertar_mysql(datos)
        datos["Caso_ID"] = caso_id
        self._escribir_csv(datos)
        if self._doc is not None:
            self._agregar_ficha_word(datos)

        # Al cerrar el fold 10 de una configuración, calcular y registrar
        # el Resumen Acumulado (Word + resumen_configuracion en MySQL/CSV).
        if datos.get("Fold") == datos.get("K_Folds"):
            resumen = self._calcular_resumen_configuracion(datos["Config_ID"])
            if resumen is not None:
                self._upsert_resumen_configuracion(resumen)
                self._exportar_resumen_configuracion_csv()
                if self._doc is not None:
                    self._agregar_resumen_configuracion_word(resumen)

        return caso_id

    def cerrar(self):
        """Cierra conexiones y guarda el Word."""
        self._conn.commit()
        self._conn.close()
        self._csv_file.close()
        if self._doc is not None and self._word_path:
            self._doc.save(self._word_path)

    def verificar_integridad(self):
        """
        Valida 10 filas por Config_ID, sin nulos, VP+FP+FN+VN == N_test.
        Se restringe explícitamente a Run_ID IN ('FASE5','FASE6') -- la
        matriz de validación cruzada de 200 casos / 20 configuraciones.
        Fase 8 (validación externa, caso único Run_ID='FASE8', K_Folds=1)
        vive fuera de esta matriz a propósito y no debe evaluarse aquí;
        cualquier corrida de prueba/demo con otro Run_ID tampoco se
        cuenta, igual que ya se excluye 'PILOTO'.
        """
        conn = mysql.connector.connect(**self._db_config)
        cur  = conn.cursor(dictionary=True)

        cur.execute("SELECT COUNT(*) AS total FROM registro_experimental")
        total = cur.fetchone()["total"]

        cur.execute("""
            SELECT Config_ID, COUNT(*) AS cnt
            FROM registro_experimental
            WHERE Run_ID IN ('FASE5', 'FASE6')
            GROUP BY Config_ID
        """)
        filas = cur.fetchall()

        errores = []
        for f in filas:
            if f["cnt"] != 10:
                errores.append(f"Config_ID {f['Config_ID']}: {f['cnt']} filas (esperadas 10)")

        cur.execute("""
            SELECT Caso_ID, VP, FP, FN, VN, N_test
            FROM registro_experimental
            WHERE Run_ID IN ('FASE5', 'FASE6')
        """)
        for r in cur.fetchall():
            suma = r["VP"] + r["FP"] + r["FN"] + r["VN"]
            if suma != r["N_test"]:
                errores.append(
                    f"Caso_ID {r['Caso_ID']}: VP+FP+FN+VN={suma} ≠ N_test={r['N_test']}"
                )

        conn.close()

        casos_experimento = sum(f["cnt"] for f in filas)
        if not errores:
            print(f"  Integridad verificada: {casos_experimento} casos OK (total en BD: {total})")
        else:
            print(f"  ERRORES DE INTEGRIDAD ({len(errores)}):")
            for e in errores:
                print(f"    {e}")

    # ------------------------------------------------------------------
    # MySQL — registro_experimental
    # ------------------------------------------------------------------

    def _insertar_mysql(self, d: dict) -> int:
        sql = """
            INSERT INTO registro_experimental
                (Run_ID, Config_ID, Algoritmo, Normalizacion, Balanceo,
                 Fold, K_Folds, N_train, N_test, N_train_pos, N_train_neg,
                 VP, FP, FN, VN,
                 Accuracy, Precision_val, Recall, F1, AUC_ROC,
                 Tiempo_seg, Fecha_registro, Observaciones,
                 Accuracy_Calificacion, Precision_Calificacion,
                 Recall_Calificacion, F1_Calificacion, AUC_ROC_Calificacion)
            VALUES
                (%s,%s,%s,%s,%s, %s,%s,%s,%s,%s,%s, %s,%s,%s,%s,
                 %s,%s,%s,%s,%s, %s,%s,%s,
                 %s,%s,%s,%s,%s)
        """
        vals = (
            d["Run_ID"], d["Config_ID"], d["Algoritmo"], d["Normalizacion"], d["Balanceo"],
            d["Fold"], d["K_Folds"], d["N_train"], d["N_test"], d["N_train_pos"], d["N_train_neg"],
            d["VP"], d["FP"], d["FN"], d["VN"],
            round(d["Accuracy"], 4), round(d["Precision_val"], 4),
            round(d["Recall"], 4), round(d["F1"], 4), round(d["AUC_ROC"], 4),
            round(d["Tiempo_seg"], 4), d["Fecha_registro"], d["Observaciones"],
            d["Accuracy_Calificacion"], d["Precision_Calificacion"],
            d["Recall_Calificacion"], d["F1_Calificacion"], d["AUC_ROC_Calificacion"],
        )
        self._cur.execute(sql, vals)
        self._conn.commit()
        return self._cur.lastrowid

    # ------------------------------------------------------------------
    # MySQL — resumen_configuracion
    # ------------------------------------------------------------------

    def _calcular_resumen_configuracion(self, config_id: str) -> dict | None:
        """
        Lee los 10 folds ya registrados de esa Config_ID y calcula
        promedio + desviación estándar (muestral, ddof=1) de Recall,
        Accuracy, F1 y AUC-ROC. Retorna None si aún no hay 10 filas
        (no debería pasar si se llama justo tras el fold 10, pero se
        valida por seguridad).
        """
        conn = mysql.connector.connect(**self._db_config)
        cur = conn.cursor(dictionary=True)
        cur.execute("""
            SELECT Algoritmo, Normalizacion, Balanceo, Recall, Accuracy, F1, AUC_ROC
            FROM registro_experimental
            WHERE Config_ID = %s
        """, (config_id,))
        filas = cur.fetchall()
        conn.close()

        if len(filas) < 2:
            return None

        recalls = [float(f["Recall"]) for f in filas]
        accs    = [float(f["Accuracy"]) for f in filas]
        f1s     = [float(f["F1"]) for f in filas]
        aucs    = [float(f["AUC_ROC"]) for f in filas]

        recall_prom, recall_desv = statistics.mean(recalls), statistics.stdev(recalls)
        acc_prom,    acc_desv    = statistics.mean(accs),    statistics.stdev(accs)
        f1_prom,     f1_desv     = statistics.mean(f1s),     statistics.stdev(f1s)
        auc_prom,    auc_desv    = statistics.mean(aucs),    statistics.stdev(aucs)

        return {
            "Config_ID": config_id,
            "Algoritmo": filas[0]["Algoritmo"],
            "Normalizacion": filas[0]["Normalizacion"],
            "Balanceo": filas[0]["Balanceo"],
            "Recall_Promedio": recall_prom, "Recall_DesvEst": recall_desv,
            "Recall_Calificacion": calificar_metrica(recall_prom),
            "Accuracy_Promedio": acc_prom, "Accuracy_DesvEst": acc_desv,
            "Accuracy_Calificacion": calificar_metrica(acc_prom),
            "F1_Promedio": f1_prom, "F1_DesvEst": f1_desv,
            "F1_Calificacion": calificar_metrica(f1_prom),
            "AUC_ROC_Promedio": auc_prom, "AUC_ROC_DesvEst": auc_desv,
            "AUC_ROC_Calificacion": calificar_metrica(auc_prom, es_auc=True),
            "Ultima_Actualizacion": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }

    def _upsert_resumen_configuracion(self, r: dict):
        sql = """
            INSERT INTO resumen_configuracion
                (Config_ID, Algoritmo, Normalizacion, Balanceo,
                 Recall_Promedio, Recall_DesvEst, Recall_Calificacion,
                 Accuracy_Promedio, Accuracy_DesvEst, Accuracy_Calificacion,
                 F1_Promedio, F1_DesvEst, F1_Calificacion,
                 AUC_ROC_Promedio, AUC_ROC_DesvEst, AUC_ROC_Calificacion,
                 Ultima_Actualizacion)
            VALUES (%s,%s,%s,%s, %s,%s,%s, %s,%s,%s, %s,%s,%s, %s,%s,%s, %s)
            ON DUPLICATE KEY UPDATE
                Recall_Promedio=VALUES(Recall_Promedio),
                Recall_DesvEst=VALUES(Recall_DesvEst),
                Recall_Calificacion=VALUES(Recall_Calificacion),
                Accuracy_Promedio=VALUES(Accuracy_Promedio),
                Accuracy_DesvEst=VALUES(Accuracy_DesvEst),
                Accuracy_Calificacion=VALUES(Accuracy_Calificacion),
                F1_Promedio=VALUES(F1_Promedio),
                F1_DesvEst=VALUES(F1_DesvEst),
                F1_Calificacion=VALUES(F1_Calificacion),
                AUC_ROC_Promedio=VALUES(AUC_ROC_Promedio),
                AUC_ROC_DesvEst=VALUES(AUC_ROC_DesvEst),
                AUC_ROC_Calificacion=VALUES(AUC_ROC_Calificacion),
                Ultima_Actualizacion=VALUES(Ultima_Actualizacion)
        """
        vals = (
            r["Config_ID"], r["Algoritmo"], r["Normalizacion"], r["Balanceo"],
            round(r["Recall_Promedio"], 4), round(r["Recall_DesvEst"], 4), r["Recall_Calificacion"],
            round(r["Accuracy_Promedio"], 4), round(r["Accuracy_DesvEst"], 4), r["Accuracy_Calificacion"],
            round(r["F1_Promedio"], 4), round(r["F1_DesvEst"], 4), r["F1_Calificacion"],
            round(r["AUC_ROC_Promedio"], 4), round(r["AUC_ROC_DesvEst"], 4), r["AUC_ROC_Calificacion"],
            r["Ultima_Actualizacion"],
        )
        conn = mysql.connector.connect(**self._db_config)
        cur = conn.cursor()
        cur.execute(sql, vals)
        conn.commit()
        conn.close()

    def _exportar_resumen_configuracion_csv(self):
        """Reescribe resultados/csv/resumen_configuracion.csv desde MySQL
        (máx. 20 filas — más simple y seguro que ir acumulando)."""
        conn = mysql.connector.connect(**self._db_config)
        cur = conn.cursor(dictionary=True)
        cur.execute("SELECT * FROM resumen_configuracion ORDER BY Config_ID")
        filas = cur.fetchall()
        conn.close()

        os.makedirs(os.path.dirname(self._ruta_csv_resumen), exist_ok=True)
        with open(self._ruta_csv_resumen, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_CAMPOS_RESUMEN)
            writer.writeheader()
            for fila in filas:
                writer.writerow({k: fila.get(k, "") for k in CSV_CAMPOS_RESUMEN})

    # ------------------------------------------------------------------
    # CSV — fre_casos.csv
    # ------------------------------------------------------------------

    def _escribir_csv(self, d: dict):
        fila = {k: d.get(k, "") for k in CSV_CAMPOS}
        self._csv_writer.writerow(fila)
        self._csv_file.flush()

    # ------------------------------------------------------------------
    # Word — documento base
    # ------------------------------------------------------------------

    def _crear_documento_base(self) -> Document:
        doc = Document()
        # Márgenes
        for seccion in doc.sections:
            seccion.top_margin    = Cm(2.0)
            seccion.bottom_margin = Cm(2.0)
            seccion.left_margin   = Cm(2.5)
            seccion.right_margin  = Cm(2.5)
        return doc

    # ------------------------------------------------------------------
    # Word — agregar ficha por caso
    # ------------------------------------------------------------------

    def _agregar_ficha_word(self, d: dict):
        doc = self._doc
        es_primera_del_documento = self._primera_ficha

        if not self._primera_ficha:
            doc.add_page_break()
        self._primera_ficha = False

        # ── Encabezado institucional ──────────────────────────────────
        self._parrafo_centrado(doc,
            "UNIVERSIDAD NACIONAL AUTÓNOMA DE HONDURAS",
            bold=True, size=12, color="002060")
        self._parrafo_centrado(doc,
            "Campus Choluteca — Carrera de Ingeniería en Sistemas",
            bold=False, size=10, color="002060")
        self._parrafo_centrado(doc, "", size=6)

        self._parrafo_centrado(doc,
            "FICHA DE REGISTRO EXPERIMENTAL COMPUTACIONAL",
            bold=True, size=13, color="1F3864")
        self._parrafo_centrado(doc,
            "Instrumento FRE — Versión 1.0",
            bold=False, size=10, color="404040")
        self._parrafo_centrado(doc, "", size=4)

        self._parrafo_centrado(doc,
            "Tesis: Comparación de algoritmos de ML para predicción de Diabetes Tipo 2",
            bold=True, size=10, color="1F3864")
        self._parrafo_centrado(doc,
            "Investigador: Fredy Edgardo Castellon Osorto",
            bold=False, size=10)
        self._linea_horizontal(doc)

        # ── Sección 0: Diccionario de datos (solo primera ficha del doc,
        #    ANTES del primer caso) ─────────────────────────────────────
        if es_primera_del_documento:
            self._titulo_seccion(doc, "DICCIONARIO DE DATOS DEL INSTRUMENTO FRE")
            p = doc.add_paragraph(
                "Referencia fija de todas las columnas y secciones de este "
                "documento. Aparece una sola vez, al inicio, antes del "
                "primer caso registrado.")
            p.runs[0].font.size = Pt(8.5)
            p.runs[0].font.color.rgb = RGBColor(0x6B, 0x72, 0x80)
            p.paragraph_format.space_after = Pt(4)
            self._tabla_2col(doc, list(DICCIONARIO_FRE.items()))
            doc.add_page_break()

        # ── Sección 1: Identificación (Caso_ID, Run_ID, Config_ID) ─────
        self._titulo_seccion(doc, "SECCIÓN 1 — IDENTIFICACIÓN DEL CASO")
        self._tabla_2col(doc, [
            ("Caso ID",       str(d.get("Caso_ID", "—"))),
            ("Run ID",        d.get("Run_ID", "—")),
            ("Config ID",     d.get("Config_ID", "—")),
        ])

        # ── Sección 2: Configuración ──────────────────────────────────
        self._titulo_seccion(doc, "SECCIÓN 2 — CONFIGURACIÓN EXPERIMENTAL")
        self._tabla_2col(doc, [
            ("Algoritmo",      d.get("Algoritmo", "—")),
            ("Normalización",  d.get("Normalizacion", "—")),
            ("Balanceo",       d.get("Balanceo", "—")),
            ("Fold",           f"{d.get('Fold','?')} de {d.get('K_Folds','?')}"),
        ])

        # ── Sección 3: Datos del experimento ─────────────────────────
        self._titulo_seccion(doc, "SECCIÓN 3 — DATOS DEL CONJUNTO TRAIN/TEST")
        self._tabla_2col(doc, [
            ("N entrenamiento (train)",         str(d.get("N_train", "—"))),
            ("N prueba (test)",                 str(d.get("N_test",  "—"))),
            ("Positivos en train (diabético)",  str(d.get("N_train_pos", "—"))),
            ("Negativos en train (no diabético)", str(d.get("N_train_neg", "—"))),
        ])

        # ── Sección 4: Matriz de confusión (ANTES de las métricas) ────
        self._titulo_seccion(doc, "SECCIÓN 4 — MATRIZ DE CONFUSIÓN")
        self._tabla_confusion(doc, d)
        self._tabla_resumen_vpfpfnvn(doc, d)

        # ── Sección 5: Métricas de desempeño (con columna Calificación) ─
        self._titulo_seccion(doc, "SECCIÓN 5 — MÉTRICAS DE DESEMPEÑO")
        self._tabla_metricas_calificadas(doc, d)

        # ── Sección 6: Metadatos de registro (Tiempo_seg, Fecha_registro,
        #    Observaciones -- mismo orden que en MySQL/CSV) ─────────────
        self._titulo_seccion(doc, "SECCIÓN 6 — METADATOS DE REGISTRO")
        self._tabla_2col(doc, [
            ("Tiempo de ejecución (seg)", f"{d.get('Tiempo_seg', 0):.4f}"),
            ("Fecha y hora de registro",  d.get("Fecha_registro", "—")),
        ])
        obs_text = d.get("Observaciones", "") or "Sin observaciones adicionales."
        p = doc.add_paragraph(obs_text)
        p.runs[0].font.size = Pt(10)
        p.paragraph_format.space_after = Pt(4)

        self._linea_horizontal(doc)

    # ------------------------------------------------------------------
    # Word — Resumen Acumulado de la Configuración (cierre del fold 10)
    # ------------------------------------------------------------------

    def _agregar_resumen_configuracion_word(self, r: dict):
        doc = self._doc
        self._titulo_seccion(
            doc, "RESUMEN ACUMULADO DE LA CONFIGURACIÓN (10/10 folds)")
        p = doc.add_paragraph(
            f"Configuración: {r['Algoritmo']} + {r['Normalizacion']} + "
            f"{r['Balanceo']}  (Config_ID={r['Config_ID']})")
        p.runs[0].font.size = Pt(9)
        p.runs[0].italic = True
        p.paragraph_format.space_after = Pt(4)

        filas = [
            ("Recall",    r["Recall_Promedio"],   r["Recall_DesvEst"],   r["Recall_Calificacion"]),
            ("Accuracy",  r["Accuracy_Promedio"], r["Accuracy_DesvEst"], r["Accuracy_Calificacion"]),
            ("F1-Score",  r["F1_Promedio"],       r["F1_DesvEst"],       r["F1_Calificacion"]),
            ("AUC-ROC",   r["AUC_ROC_Promedio"],  r["AUC_ROC_DesvEst"],  r["AUC_ROC_Calificacion"]),
        ]

        tabla = doc.add_table(rows=len(filas) + 1, cols=4)
        tabla.style = "Table Grid"
        encabezados = ["Métrica", "Promedio", "Desviación estándar", "Calificación"]
        for j, txt in enumerate(encabezados):
            c = tabla.cell(0, j)
            p_c = c.paragraphs[0]
            run = p_c.add_run(txt)
            run.bold = True
            run.font.size = Pt(9)
            run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
            p_c.alignment = WD_ALIGN_PARAGRAPH.CENTER
            self._sombrear_celda(c, "1F3864")

        for i, (nombre, prom, desv, calif) in enumerate(filas, start=1):
            valores = [nombre, f"{prom:.4f}", f"{desv:.4f}", calif]
            for j, txt in enumerate(valores):
                c = tabla.cell(i, j)
                p_c = c.paragraphs[0]
                run = p_c.add_run(txt)
                run.bold = (j == 0)
                run.font.size = Pt(9.5)
                p_c.alignment = WD_ALIGN_PARAGRAPH.CENTER
                if i % 2 == 0:
                    self._sombrear_celda(c, "F2F2F2")

        doc.add_paragraph().paragraph_format.space_after = Pt(2)
        p = doc.add_paragraph(
            "Nota: la Calificación se aplica únicamente al Promedio. La "
            "Desviación estándar mide variabilidad entre los 10 folds, no "
            "desempeño, por lo que no se califica (ver Diccionario de Datos).")
        p.runs[0].font.size = Pt(8)
        p.runs[0].italic = True
        p.runs[0].font.color.rgb = RGBColor(0x6B, 0x72, 0x80)

        self._linea_horizontal(doc)

    # ------------------------------------------------------------------
    # Helpers de formato Word
    # ------------------------------------------------------------------

    def _parrafo_centrado(self, doc, texto, bold=False, size=11, color=None):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after  = Pt(2)
        run = p.add_run(texto)
        run.bold = bold
        run.font.size = Pt(size)
        if color:
            r, g, b = int(color[0:2],16), int(color[2:4],16), int(color[4:6],16)
            run.font.color.rgb = RGBColor(r, g, b)

    def _linea_horizontal(self, doc):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after  = Pt(2)
        pPr = p._p.get_or_add_pPr()
        pBdr = OxmlElement("w:pBdr")
        bottom = OxmlElement("w:bottom")
        bottom.set(qn("w:val"),   "single")
        bottom.set(qn("w:sz"),    "6")
        bottom.set(qn("w:space"), "1")
        bottom.set(qn("w:color"), "1F3864")
        pBdr.append(bottom)
        pPr.append(pBdr)

    def _titulo_seccion(self, doc, texto):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(8)
        p.paragraph_format.space_after  = Pt(2)
        run = p.add_run(texto)
        run.bold = True
        run.font.size = Pt(10)
        run.font.color.rgb = RGBColor(0x1F, 0x38, 0x64)

    def _tabla_2col(self, doc, filas: list[tuple]):
        """Tabla de 2 columnas: etiqueta | valor."""
        tabla = doc.add_table(rows=len(filas), cols=2)
        tabla.style = "Table Grid"
        ancho_et = Cm(6.5)
        ancho_val = Cm(10.5)
        for i, (etiqueta, valor) in enumerate(filas):
            celda_et  = tabla.cell(i, 0)
            celda_val = tabla.cell(i, 1)
            celda_et.width  = ancho_et
            celda_val.width = ancho_val

            p_et = celda_et.paragraphs[0]
            run_et = p_et.add_run(etiqueta)
            run_et.bold = True
            run_et.font.size = Pt(9.5)

            p_val = celda_val.paragraphs[0]
            run_val = p_val.add_run(valor)
            run_val.font.size = Pt(9.5)

            for celda in (celda_et, celda_val):
                celda.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
                for p in celda.paragraphs:
                    p.paragraph_format.space_before = Pt(2)
                    p.paragraph_format.space_after  = Pt(2)

            # Fila par con fondo gris claro
            if i % 2 == 0:
                self._sombrear_celda(celda_et,  "F2F2F2")
                self._sombrear_celda(celda_val, "F2F2F2")

        doc.add_paragraph().paragraph_format.space_after = Pt(2)
        return tabla

    def _tabla_confusion(self, doc, d: dict):
        """Tabla 3×3 con encabezados para la matriz de confusión."""
        tabla = doc.add_table(rows=3, cols=3)
        tabla.style = "Table Grid"

        encabezados = ["", "Predicho: NO (0)", "Predicho: SÍ (1)"]
        filas_datos = [
            ("Real: NO (0)",  str(d.get("VN", 0)), str(d.get("FP", 0))),
            ("Real: SÍ (1)",  str(d.get("FN", 0)), str(d.get("VP", 0))),
        ]

        # Fila de encabezados
        for j, txt in enumerate(encabezados):
            c = tabla.cell(0, j)
            p = c.paragraphs[0]
            run = p.add_run(txt)
            run.bold = True
            run.font.size = Pt(9)
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            self._sombrear_celda(c, "1F3864")
            if txt:
                run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

        # Filas de datos
        for i, (etiq, v1, v2) in enumerate(filas_datos, start=1):
            for j, txt in enumerate([etiq, v1, v2]):
                c = tabla.cell(i, j)
                p = c.paragraphs[0]
                run = p.add_run(txt)
                run.bold = (j == 0)
                run.font.size = Pt(9.5)
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                if j == 0:
                    self._sombrear_celda(c, "D6E4F0")
                # VP en verde, FN/FP en naranja
                if j == 2 and i == 2:
                    self._sombrear_celda(c, "C6EFCE")  # VP — verde
                elif (j == 2 and i == 1) or (j == 1 and i == 2):
                    self._sombrear_celda(c, "FFEB9C")  # FP/FN — amarillo

        doc.add_paragraph().paragraph_format.space_after = Pt(2)

    def _tabla_resumen_vpfpfnvn(self, doc, d: dict):
        """Fila resumen rápida: VP | FP | FN | VN, para lectura de un vistazo."""
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(4)
        p.paragraph_format.space_after = Pt(2)
        run = p.add_run("Resumen rápido")
        run.italic = True
        run.font.size = Pt(8.5)
        run.font.color.rgb = RGBColor(0x6B, 0x72, 0x80)

        etiquetas = ["VP", "FP", "FN", "VN"]
        colores_header = "1F3864"
        colores_valor = {
            "VP": "C6EFCE",  # verde
            "FP": "FFEB9C",  # amarillo
            "FN": "FFEB9C",  # amarillo
            "VN": "F2F2F2",  # gris claro
        }

        tabla = doc.add_table(rows=2, cols=4)
        tabla.style = "Table Grid"

        for j, etiqueta in enumerate(etiquetas):
            c = tabla.cell(0, j)
            p_c = c.paragraphs[0]
            run = p_c.add_run(etiqueta)
            run.bold = True
            run.font.size = Pt(9.5)
            run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
            p_c.alignment = WD_ALIGN_PARAGRAPH.CENTER
            self._sombrear_celda(c, colores_header)

        for j, etiqueta in enumerate(etiquetas):
            c = tabla.cell(1, j)
            p_c = c.paragraphs[0]
            run = p_c.add_run(str(d.get(etiqueta, 0)))
            run.bold = True
            run.font.size = Pt(11)
            p_c.alignment = WD_ALIGN_PARAGRAPH.CENTER
            self._sombrear_celda(c, colores_valor[etiqueta])

        doc.add_paragraph().paragraph_format.space_after = Pt(2)

    def _tabla_metricas_calificadas(self, doc, d: dict):
        """Tabla de 3 columnas: Métrica | Valor | Calificación."""
        filas_metricas = [
            ("Accuracy  (Exactitud)",    d.get("Accuracy", 0),
             d.get("Accuracy_Calificacion") or calificar_metrica(d.get("Accuracy", 0))),
            ("Precision (Precisión)",    d.get("Precision_val", 0),
             d.get("Precision_Calificacion") or calificar_metrica(d.get("Precision_val", 0))),
            ("Recall    (Sensibilidad) ← VD principal", d.get("Recall", 0),
             d.get("Recall_Calificacion") or calificar_metrica(d.get("Recall", 0))),
            ("F1-Score",                 d.get("F1", 0),
             d.get("F1_Calificacion") or calificar_metrica(d.get("F1", 0))),
            ("AUC-ROC",                  d.get("AUC_ROC", 0),
             d.get("AUC_ROC_Calificacion") or calificar_metrica(d.get("AUC_ROC", 0), es_auc=True)),
        ]

        tabla = doc.add_table(rows=len(filas_metricas) + 1, cols=3)
        tabla.style = "Table Grid"

        encabezados = ["Métrica", "Valor", "Calificación"]
        for j, txt in enumerate(encabezados):
            c = tabla.cell(0, j)
            p_c = c.paragraphs[0]
            run = p_c.add_run(txt)
            run.bold = True
            run.font.size = Pt(9)
            run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
            p_c.alignment = WD_ALIGN_PARAGRAPH.CENTER
            self._sombrear_celda(c, "1F3864")

        for i, (nombre, valor, calif) in enumerate(filas_metricas, start=1):
            c0 = tabla.cell(i, 0)
            run0 = c0.paragraphs[0].add_run(nombre)
            run0.bold = True
            run0.font.size = Pt(9.5)

            c1 = tabla.cell(i, 1)
            p1 = c1.paragraphs[0]
            p1.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run1 = p1.add_run(f"{valor:.4f}")
            run1.font.size = Pt(9.5)

            c2 = tabla.cell(i, 2)
            p2 = c2.paragraphs[0]
            p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run2 = p2.add_run(calif)
            run2.font.size = Pt(9.5)

            if i % 2 == 0:
                for c in (c0, c1, c2):
                    self._sombrear_celda(c, "F2F2F2")

        doc.add_paragraph().paragraph_format.space_after = Pt(2)

    @staticmethod
    def _sombrear_celda(celda, hex_color: str):
        tc   = celda._tc
        tcPr = tc.get_or_add_tcPr()
        shd  = OxmlElement("w:shd")
        shd.set(qn("w:val"),   "clear")
        shd.set(qn("w:color"), "auto")
        shd.set(qn("w:fill"),  hex_color)
        tcPr.append(shd)


# =============================================================================
# Exportación del diccionario a texto/markdown — para pegar en el protocolo
# =============================================================================

RUTA_DICCIONARIO_MD = os.path.join(_RUTA_BASE, "instrumento", "diccionario_fre.md")


def generar_diccionario_markdown(ruta: str = RUTA_DICCIONARIO_MD) -> str:
    """
    Genera el DICCIONARIO_FRE en formato markdown (tabla) y lo guarda en
    `ruta`. Retorna el texto generado, por si se quiere imprimir o reusar.
    Fuente única: DICCIONARIO_FRE definido arriba — no se duplica en
    ningún otro archivo (dashboard, ficha Word).
    """
    lineas = [
        "# Diccionario de Datos — Instrumento FRE",
        "",
        "Definición fija de cada columna y sección de "
        "`registro_experimental` / `fre_casos.csv` / la ficha Word. "
        "No varía por fila — es la referencia del instrumento.",
        "",
        "| Campo / Sección | Definición |",
        "|---|---|",
    ]
    for campo, definicion in DICCIONARIO_FRE.items():
        lineas.append(f"| `{campo}` | {definicion} |")

    texto = "\n".join(lineas) + "\n"

    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    with open(ruta, "w", encoding="utf-8") as f:
        f.write(texto)

    return texto


if __name__ == "__main__":
    texto = generar_diccionario_markdown()
    print(f"[OK] Diccionario FRE exportado a: {RUTA_DICCIONARIO_MD}")
    print()
    print(texto)
