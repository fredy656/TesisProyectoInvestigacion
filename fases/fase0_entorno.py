# =============================================================================
# FASE 0 — Verificación del Entorno
# Tesis: Comparación de algoritmos de ML para predicción de diabetes tipo 2
# Investigador: Fredy Edgardo Castellon Osorto
# Universidad Nacional Autónoma de Honduras — Campus Choluteca
# =============================================================================
# Este script verifica que el entorno de trabajo esté correctamente configurado
# antes de iniciar el experimento. Comprueba:
#   1. Versión de Python
#   2. Disponibilidad e importación de todas las librerías necesarias
#   3. Versiones de cada librería
#   4. Existencia de los datasets CSV (PIDD y Frankfurt)
#   5. Estructura básica de ambos datasets (filas, columnas, encabezados)
# Al finalizar, guarda un reporte en resumenes/fase0_entorno/reporte_entorno.txt
# =============================================================================

import sys
import os
import datetime

# ---------------------------------------------------------------------------
# Rutas base del proyecto
# ---------------------------------------------------------------------------
RUTA_BASE    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUTA_DATA    = os.path.join(RUTA_BASE, "data")
RUTA_REPORTE = os.path.join(RUTA_BASE, "resumenes", "fase0_entorno", "reporte_entorno.txt")

CSV_PIDD       = os.path.join(RUTA_DATA, "PimaIndiansDiabetesDatabase.csv")
CSV_FRANKFURT  = os.path.join(RUTA_DATA, "FrankfurtHospitalDiabetesDataset.csv")

# ---------------------------------------------------------------------------
# Librerías requeridas: (nombre_import, nombre_pip, atributo_version)
# ---------------------------------------------------------------------------
LIBRERIAS_REQUERIDAS = [
    ("sklearn",             "scikit-learn",           "__version__"),
    ("imblearn",            "imbalanced-learn",       "__version__"),
    ("xgboost",             "xgboost",                "__version__"),
    ("lightgbm",            "lightgbm",               "__version__"),
    ("pandas",              "pandas",                 "__version__"),
    ("numpy",               "numpy",                  "__version__"),
    ("joblib",              "joblib",                 "__version__"),
    ("streamlit",           "streamlit",              "__version__"),
    ("scipy",               "scipy",                  "__version__"),
    ("mysql.connector",     "mysql-connector-python", "__version__"),
    ("docx",                "python-docx",            "__version__"),
]

# ---------------------------------------------------------------------------
# Columnas esperadas en ambos datasets
# ---------------------------------------------------------------------------
COLUMNAS_ESPERADAS = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age", "Outcome"
]

# ---------------------------------------------------------------------------
# Funciones de verificación
# ---------------------------------------------------------------------------

def separador(titulo=""):
    linea = "=" * 65
    if titulo:
        return f"\n{linea}\n  {titulo}\n{linea}"
    return linea


def verificar_python():
    """Verifica que Python sea 3.10 o superior."""
    version = sys.version_info
    version_str = f"{version.major}.{version.minor}.{version.micro}"
    ok = version.major == 3 and version.minor >= 10
    estado = "OK" if ok else "ADVERTENCIA"
    msg = f"  [{estado}] Python {version_str}"
    if not ok:
        msg += "  ← Se recomienda Python 3.10+"
    return ok, msg, version_str


def verificar_librerias():
    """Intenta importar cada librería y obtiene su versión."""
    resultados = []
    todas_ok = True
    for nombre_import, nombre_pip, attr_version in LIBRERIAS_REQUERIDAS:
        try:
            modulo = __import__(nombre_import)
            # Para paquetes con punto (mysql.connector) el import devuelve el padre
            if "." in nombre_import:
                for parte in nombre_import.split(".")[1:]:
                    modulo = getattr(modulo, parte)
            version = getattr(modulo, attr_version, "desconocida")
            resultados.append((True, nombre_pip, version, ""))
        except ImportError as e:
            todas_ok = False
            resultados.append((False, nombre_pip, "NO INSTALADA", str(e)))
    return todas_ok, resultados


def verificar_dataset(ruta_csv, nombre_dataset):
    """Verifica existencia, tamaño y columnas del dataset."""
    if not os.path.exists(ruta_csv):
        return False, [f"  [ERROR] Archivo no encontrado: {ruta_csv}"]

    try:
        import pandas as pd
        df = pd.read_csv(ruta_csv)
        filas, cols = df.shape
        lineas = []

        # Encabezados
        columnas_reales = list(df.columns)
        columnas_ok = columnas_reales == COLUMNAS_ESPERADAS
        estado_col = "OK" if columnas_ok else "ADVERTENCIA"

        lineas.append(f"  [OK] Archivo encontrado: {os.path.basename(ruta_csv)}")
        lineas.append(f"  [OK] Dimensiones: {filas} filas × {cols} columnas")
        lineas.append(f"  [{estado_col}] Columnas: {columnas_reales}")

        if not columnas_ok:
            lineas.append(f"  [ESPERADAS]  : {COLUMNAS_ESPERADAS}")

        # Distribución de clases
        if "Outcome" in df.columns:
            dist = df["Outcome"].value_counts().to_dict()
            total = filas
            pct_0 = dist.get(0, 0) / total * 100
            pct_1 = dist.get(1, 0) / total * 100
            lineas.append(f"  [OK] Clases  → Outcome 0 (no diabético): {dist.get(0,0)} ({pct_0:.1f}%)")
            lineas.append(f"                 Outcome 1 (diabético)   : {dist.get(1,0)} ({pct_1:.1f}%)")

        # Ceros biológicos
        cols_bio = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
        lineas.append(f"  [INFO] Ceros biológicos detectados:")
        for col in cols_bio:
            if col in df.columns:
                n_ceros = (df[col] == 0).sum()
                pct = n_ceros / filas * 100
                lineas.append(f"         {col:30s}: {n_ceros:4d} ceros ({pct:.1f}%)")

        return columnas_ok, lineas

    except Exception as e:
        return False, [f"  [ERROR] No se pudo leer el archivo: {e}"]


def verificar_conexion_mysql():
    """Intenta conectar a MySQL (XAMPP) sin seleccionar base de datos."""
    try:
        import mysql.connector
        conn = mysql.connector.connect(
            host="localhost",
            user="root",
            password=""
        )
        conn.close()
        return True, "  [OK] Conexión a MySQL (localhost, root, sin password) exitosa"
    except Exception as e:
        return False, f"  [ERROR] No se pudo conectar a MySQL: {e}\n         Verifica que XAMPP esté corriendo con MySQL activo."


# ---------------------------------------------------------------------------
# Ejecución principal
# ---------------------------------------------------------------------------

def main():
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lineas_reporte = []

    encabezado = [
        "=" * 65,
        "  REPORTE DE VERIFICACIÓN DE ENTORNO — FASE 0",
        "  Tesis: Comparación de algoritmos ML / Diabetes Tipo 2",
        f"  Investigador: Fredy Edgardo Castellon Osorto",
        f"  Fecha y hora: {timestamp}",
        "=" * 65,
    ]
    for l in encabezado:
        print(l)
    lineas_reporte.extend(encabezado)

    errores_totales = 0

    # ------------------------------------------------------------------
    # 1. Python
    # ------------------------------------------------------------------
    bloque = [separador("1. VERSIÓN DE PYTHON")]
    ok_py, msg_py, ver_py = verificar_python()
    bloque.append(msg_py)
    if not ok_py:
        errores_totales += 1
    for l in bloque:
        print(l)
    lineas_reporte.extend(bloque)

    # ------------------------------------------------------------------
    # 2. Librerías
    # ------------------------------------------------------------------
    bloque = [separador("2. LIBRERÍAS REQUERIDAS")]
    todas_ok, resultados_libs = verificar_librerias()
    if not todas_ok:
        errores_totales += 1
    for ok, pip_name, version, error in resultados_libs:
        if ok:
            linea = f"  [OK]    {pip_name:30s} → {version}"
        else:
            linea = f"  [FALTA] {pip_name:30s} → {version}"
            if error:
                linea += f"\n           Instalar con: pip install {pip_name}"
        bloque.append(linea)
    for l in bloque:
        print(l)
    lineas_reporte.extend(bloque)

    # ------------------------------------------------------------------
    # 3. Datasets CSV
    # ------------------------------------------------------------------
    bloque = [separador("3. DATASETS CSV")]

    bloque.append("\n  --- PIDD (Pima Indians Diabetes Database) ---")
    ok_pidd, msgs_pidd = verificar_dataset(CSV_PIDD, "PIDD")
    if not ok_pidd:
        errores_totales += 1
    bloque.extend(msgs_pidd)

    bloque.append("\n  --- Frankfurt Hospital Diabetes Dataset ---")
    ok_ffm, msgs_ffm = verificar_dataset(CSV_FRANKFURT, "Frankfurt")
    if not ok_ffm:
        errores_totales += 1
    bloque.extend(msgs_ffm)

    for l in bloque:
        print(l)
    lineas_reporte.extend(bloque)

    # ------------------------------------------------------------------
    # 4. Conexión MySQL
    # ------------------------------------------------------------------
    bloque = [separador("4. CONEXIÓN MYSQL (XAMPP)")]
    ok_mysql, msg_mysql = verificar_conexion_mysql()
    if not ok_mysql:
        errores_totales += 1
    bloque.append(msg_mysql)
    for l in bloque:
        print(l)
    lineas_reporte.extend(bloque)

    # ------------------------------------------------------------------
    # 5. Estructura de carpetas del proyecto
    # ------------------------------------------------------------------
    bloque = [separador("5. ESTRUCTURA DE CARPETAS DEL PROYECTO")]
    carpetas_requeridas = [
        "fases", "instrumento", "dashboard", "modelos", "data_procesada",
        os.path.join("resultados", "csv"),
        os.path.join("resultados", "fichas_word"),
        os.path.join("graficas", "fase2_eda"),
        os.path.join("graficas", "fase3_preprocesamiento"),
        os.path.join("graficas", "fase7_estadistico"),
        os.path.join("graficas", "fase9_finales"),
        os.path.join("resumenes", "fase0_entorno"),
        os.path.join("resumenes", "resumen_general"),
    ]
    for carpeta in carpetas_requeridas:
        ruta = os.path.join(RUTA_BASE, carpeta)
        existe = os.path.isdir(ruta)
        estado = "OK" if existe else "FALTA"
        bloque.append(f"  [{estado}] {carpeta}")
        if not existe:
            errores_totales += 1
    for l in bloque:
        print(l)
    lineas_reporte.extend(bloque)

    # ------------------------------------------------------------------
    # Resumen final
    # ------------------------------------------------------------------
    bloque = [separador("RESULTADO FINAL")]
    if errores_totales == 0:
        bloque.append("  ENTORNO LISTO — Todas las verificaciones pasaron correctamente.")
        bloque.append("  Puede confirmar 'Fase 0 confirmada' para avanzar a la Fase 1.")
    else:
        bloque.append(f"  ATENCIÓN — Se encontraron {errores_totales} problema(s).")
        bloque.append("  Corrija los errores marcados con [FALTA] o [ERROR] antes de continuar.")
    bloque.append("=" * 65)
    for l in bloque:
        print(l)
    lineas_reporte.extend(bloque)

    # ------------------------------------------------------------------
    # Guardar reporte en archivo
    # ------------------------------------------------------------------
    try:
        with open(RUTA_REPORTE, "w", encoding="utf-8") as f:
            f.write("\n".join(lineas_reporte))
        print(f"\n  Reporte guardado en: {RUTA_REPORTE}")
    except Exception as e:
        print(f"\n  [ADVERTENCIA] No se pudo guardar el reporte: {e}")


if __name__ == "__main__":
    main()
