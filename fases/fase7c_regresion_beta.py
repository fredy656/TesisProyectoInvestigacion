# =============================================================================
# FASE 7C — Regresión Beta (modelo conjunto con interacciones)
# Tesis: Comparación de algoritmos de ML para predicción de diabetes tipo 2
# Investigador: Fredy Edgardo Castellon Osorto
# Universidad Nacional Autónoma de Honduras — Campus Choluteca
# =============================================================================
# Fundamento: Ferrari, S., & Cribari-Neto, F. (2004). Beta Regression for
# Modelling Rates and Proportions. Journal of Applied Statistics, 31(7),
# 799-815.
#
# Recall es una proporción acotada en [0,1] -- la Regresión Beta es la
# técnica correcta (no regresión lineal, que podría predecir fuera de
# [0,1]; no logística, que es para variable dependiente BINARIA, y Recall
# no lo es).
#
# A diferencia de Fase 7 (4 análisis SEPARADOS por combinación
# Normalización x Balanceo), este modelo usa los 200 casos COMPLETOS en
# UN SOLO modelo, con un término de interacción Algoritmo:Balanceo -- para
# poder detectar si el efecto de SMOTE depende de qué algoritmo se use,
# algo que las pruebas separadas de Fase 7 no pueden responder.
#
# Categorías de referencia (más interpretables como línea base):
#   Algoritmo     -> Regresión Logística
#   Normalización -> MinMax Scaling
#   Balanceo      -> SMOTE (intra-fold)
# =============================================================================

import os
import sys
import datetime

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.othermod.betareg import BetaModel
import mysql.connector

RUTA_BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if RUTA_BASE not in sys.path:
    sys.path.insert(0, RUTA_BASE)

import config

ALFA = 0.05

RUTA_REPORTE = os.path.join(
    config.RUTA_RESUMENES, "fase7c_regresion_beta", "reporte_regresion_beta.txt")
RUTA_CSV_REGRESION = os.path.join(config.RUTA_CSV, "regresion_beta.csv")

os.makedirs(os.path.dirname(RUTA_REPORTE), exist_ok=True)
os.makedirs(config.RUTA_CSV, exist_ok=True)

ALGORITMO_REF = "Regresión Logística"
NORMALIZACION_REF = "MinMax Scaling"
BALANCEO_REF = config.BALANCEO_SMOTE  # "SMOTE (intra-fold)"

ORDEN_ALGORITMOS = ["Regresión Logística", "SVM", "Random Forest", "XGBoost", "LightGBM"]
ORDEN_NORMALIZACIONES = ["MinMax Scaling", "Z-score Standardization"]
ORDEN_BALANCEOS = [config.BALANCEO_SMOTE, config.BALANCEO_SIN]

_SQL_CREAR_TABLA_REGRESION = """
CREATE TABLE IF NOT EXISTS regresion_beta (
    ID              INT           AUTO_INCREMENT PRIMARY KEY,
    Variable        VARCHAR(80)   NOT NULL,
    Coeficiente     DECIMAL(14,6) NULL,
    Error_Estandar  DECIMAL(14,6) NULL,
    Z_valor         DECIMAL(14,6) NULL,
    P_valor         DECIMAL(14,8) NULL,
    Significativo   VARCHAR(5)    NULL,
    Fecha_registro  DATETIME      NOT NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
"""

CSV_CAMPOS_REGRESION = [
    "ID", "Variable", "Coeficiente", "Error_Estandar", "Z_valor", "P_valor",
    "Significativo", "Fecha_registro",
]


def separador(titulo=""):
    linea = "=" * 65
    return f"\n{linea}\n  {titulo}\n{linea}" if titulo else linea


def conectar():
    return mysql.connector.connect(**config.DB_CONFIG)


def cargar_datos(cur):
    cur.execute("""
        SELECT Recall, Algoritmo, Normalizacion, Balanceo
        FROM registro_experimental
        WHERE Run_ID IN ('FASE5', 'FASE6')
    """)
    filas = cur.fetchall()
    df = pd.DataFrame(filas, columns=["Recall", "Algoritmo", "Normalizacion", "Balanceo"])
    df["Recall"] = df["Recall"].astype(float)
    return df


def construir_matriz_diseño(df):
    """
    Construye manualmente la matriz de diseño (dummies + interacción),
    en vez de usar la API de fórmulas de patsy, porque "SMOTE
    (intra-fold)" contiene paréntesis que rompen su parser.
    """
    df = df.copy()
    df["Algoritmo"] = pd.Categorical(df["Algoritmo"], categories=ORDEN_ALGORITMOS)
    df["Normalizacion"] = pd.Categorical(df["Normalizacion"], categories=ORDEN_NORMALIZACIONES)
    df["Balanceo"] = pd.Categorical(df["Balanceo"], categories=ORDEN_BALANCEOS)

    dummies_algo = pd.get_dummies(df["Algoritmo"], prefix="Algoritmo", drop_first=True)
    dummies_norm = pd.get_dummies(df["Normalizacion"], prefix="Normalizacion", drop_first=True)
    dummies_bal = pd.get_dummies(df["Balanceo"], prefix="Balanceo", drop_first=True)

    # Interacción Algoritmo:Balanceo — Balanceo solo tiene 1 columna dummy
    # (2 categorías), así que la interacción es 1 columna por cada
    # categoría no-referencia de Algoritmo (4 columnas).
    col_bal = dummies_bal.columns[0]
    interaccion = pd.DataFrame(index=df.index)
    for col_algo in dummies_algo.columns:
        interaccion[f"{col_algo}:{col_bal}"] = (
            dummies_algo[col_algo].astype(int) * dummies_bal[col_bal].astype(int))

    X = pd.concat([dummies_algo.astype(int), dummies_norm.astype(int),
                    dummies_bal.astype(int), interaccion], axis=1)
    X = sm.add_constant(X, has_constant="add")
    return X


def aplicar_correccion_smithson_verkuilen(y):
    """
    Smithson & Verkuilen (2006): la distribución Beta no admite y=0 ni
    y=1 exactos. Si existe algún caso así, se transforma TODO el vector
    (no solo los valores límite, para mantener la escala consistente):
        y' = (y*(n-1) + 0.5) / n
    """
    n = len(y)
    if np.any((y <= 0.0) | (y >= 1.0)):
        return (y * (n - 1) + 0.5) / n, True
    return y, False


def guardar_resultado_regresion(cur, variable, coef, se, z, p, significativo):
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cur.execute("""
        INSERT INTO regresion_beta
            (Variable, Coeficiente, Error_Estandar, Z_valor, P_valor,
             Significativo, Fecha_registro)
        VALUES (%s,%s,%s,%s,%s,%s,%s)
    """, (variable,
          None if coef is None else round(float(coef), 6),
          None if se is None else round(float(se), 6),
          None if z is None else round(float(z), 6),
          None if p is None else round(float(p), 8),
          significativo, timestamp))


def exportar_regresion_csv():
    conn = conectar()
    cur = conn.cursor(dictionary=True)
    cur.execute("SELECT * FROM regresion_beta ORDER BY ID")
    filas = cur.fetchall()
    conn.close()

    import csv
    with open(RUTA_CSV_REGRESION, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_CAMPOS_REGRESION)
        writer.writeheader()
        for fila in filas:
            writer.writerow({k: fila.get(k, "") for k in CSV_CAMPOS_REGRESION})


def etiqueta_legible(nombre_col):
    """Traduce el nombre técnico de la columna dummy a una etiqueta legible."""
    if nombre_col == "const":
        return f"Intercepto (línea base: {ALGORITMO_REF} + {NORMALIZACION_REF} + {BALANCEO_REF})"
    if ":" in nombre_col:
        partes = nombre_col.split(":")
        algo = partes[0].replace("Algoritmo_", "")
        bal = partes[1].replace("Balanceo_", "")
        return f"Interacción: Algoritmo={algo} x Balanceo={bal}"
    if nombre_col.startswith("Algoritmo_"):
        return f"Algoritmo = {nombre_col.replace('Algoritmo_', '')}"
    if nombre_col.startswith("Normalizacion_"):
        return f"Normalización = {nombre_col.replace('Normalizacion_', '')}"
    if nombre_col.startswith("Balanceo_"):
        return f"Balanceo = {nombre_col.replace('Balanceo_', '')}"
    return nombre_col


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass

    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lineas_reporte = []

    encabezado = [
        "=" * 65,
        "  REPORTE FASE 7C — REGRESIÓN BETA (modelo conjunto con interacciones)",
        "  Tesis: Comparación de algoritmos ML / Diabetes Tipo 2",
        "  Investigador: Fredy Edgardo Castellon Osorto",
        f"  Fecha y hora: {timestamp}",
        "  Alfa = 0.05",
        "",
        "  Modelo: Recall ~ Algoritmo + Normalización + Balanceo + "
        "Algoritmo:Balanceo",
        f"  Categorías de referencia: Algoritmo={ALGORITMO_REF}, "
        f"Normalización={NORMALIZACION_REF}, Balanceo={BALANCEO_REF}",
        "  Los 200 casos de Fase 5 + Fase 6 se usan en UN SOLO modelo "
        "(no se dividen en 4 análisis como en Fase 7) -- precisamente "
        "para poder estimar la interacción Algoritmo:Balanceo.",
        "=" * 65,
    ]
    for l in encabezado:
        print(l)
    lineas_reporte.extend(encabezado)

    conn = conectar()
    cur = conn.cursor()
    df = cargar_datos(cur)

    bloque = [separador("1. DATOS DE ENTRADA")]
    for l in bloque:
        print(l)
    lineas_reporte.extend(bloque)
    linea = f"  {len(df)} casos cargados (Run_ID IN FASE5, FASE6)"
    print(linea)
    lineas_reporte.append(linea)

    # ------------------------------------------------------------------
    # Corrección de Smithson y Verkuilen (2006), si aplica
    # ------------------------------------------------------------------
    y_original = df["Recall"].values
    y, se_corrigio = aplicar_correccion_smithson_verkuilen(y_original)
    linea = (f"  Corrección Smithson-Verkuilen (y'=(y*(n-1)+0.5)/n) aplicada: "
              f"{'SÍ' if se_corrigio else 'NO (no hay valores exactamente 0 o 1 en Recall)'}")
    print(linea)
    lineas_reporte.append(linea)

    X = construir_matriz_diseño(df)
    linea = f"  Matriz de diseño: {X.shape[0]} filas x {X.shape[1]} columnas: {list(X.columns)}"
    print(linea)
    lineas_reporte.append(linea)

    # ------------------------------------------------------------------
    # 2. Ajustar el modelo
    # ------------------------------------------------------------------
    bloque = [separador("2. AJUSTANDO EL MODELO DE REGRESIÓN BETA")]
    for l in bloque:
        print(l)
    lineas_reporte.extend(bloque)

    modelo = BetaModel(y, X)
    resultado = modelo.fit(disp=False)

    linea = str(resultado.summary())
    print(linea)
    lineas_reporte.append(linea)

    # ------------------------------------------------------------------
    # 3. Extraer coeficientes del submodelo de la media (excluye precisión)
    # ------------------------------------------------------------------
    bloque = [separador("3. COEFICIENTES DEL MODELO (submodelo de la media)")]
    for l in bloque:
        print(l)
    lineas_reporte.extend(bloque)

    nombres_exog = list(X.columns)
    params = resultado.params
    bse = resultado.bse
    tvalues = resultado.tvalues
    pvalues = resultado.pvalues

    cur.execute(_SQL_CREAR_TABLA_REGRESION)
    cur.execute("DELETE FROM regresion_beta")

    filas_reporte_legibles = []
    for nombre in nombres_exog:
        coef = params[nombre]
        se = bse[nombre]
        z = tvalues[nombre]
        p = pvalues[nombre]
        sig = p < ALFA
        etiqueta = etiqueta_legible(nombre)

        guardar_resultado_regresion(cur, nombre, coef, se, z, p, "Sí" if sig else "No")

        linea = (f"  {etiqueta:70s} coef={coef:8.4f}  EE={se:7.4f}  "
                  f"z={z:7.3f}  p={p:.4f}  {'*SIGNIFICATIVO*' if sig else ''}")
        print(linea)
        lineas_reporte.append(linea)
        filas_reporte_legibles.append((nombre, etiqueta, coef, se, z, p, sig))
    conn.commit()

    # ------------------------------------------------------------------
    # 4. Pseudo R-cuadrado
    # ------------------------------------------------------------------
    bloque = [separador("4. PSEUDO R-CUADRADO (McFadden)")]
    for l in bloque:
        print(l)
    lineas_reporte.extend(bloque)

    pseudo_r2 = getattr(resultado, "prsquared", None)
    if pseudo_r2 is None:
        # Fallback: McFadden manual = 1 - (logLik modelo / logLik nulo)
        try:
            X_nulo = sm.add_constant(pd.DataFrame(index=X.index), has_constant="add")
            modelo_nulo = BetaModel(y, X_nulo)
            resultado_nulo = modelo_nulo.fit(disp=False)
            pseudo_r2 = 1 - (resultado.llf / resultado_nulo.llf)
        except Exception as e:
            pseudo_r2 = None
            linea = f"  [ADVERTENCIA] No se pudo calcular pseudo R²: {e}"
            print(linea)
            lineas_reporte.append(linea)

    if pseudo_r2 is not None:
        linea = f"  Pseudo R² (McFadden) = {pseudo_r2:.4f}"
        print(linea)
        lineas_reporte.append(linea)

        # Se guarda como una fila más (Variable='Pseudo_R2_McFadden',
        # valor en la columna Coeficiente) -- reutiliza la estructura ya
        # existente de regresion_beta en vez de agregar una columna
        # nueva a la tabla (no requiere ALTER TABLE, no rompe nada de lo
        # ya construido). Sin Error_Estandar/Z_valor/P_valor/
        # Significativo, porque el Pseudo R² es una medida de bondad de
        # ajuste global del modelo, no una prueba de hipótesis individual.
        guardar_resultado_regresion(cur, "Pseudo_R2_McFadden", pseudo_r2,
                                     None, None, None, None)
        conn.commit()

    cur.close()
    conn.close()
    exportar_regresion_csv()

    # ------------------------------------------------------------------
    # 5. Interpretación en lenguaje simple
    # ------------------------------------------------------------------
    bloque = [separador("5. INTERPRETACIÓN EN LENGUAJE SIMPLE")]
    for l in bloque:
        print(l)
    lineas_reporte.extend(bloque)

    # Nota: los términos de interacción también empiezan con "Algoritmo_"
    # (ej. "Algoritmo_SVM:Balanceo_Sin balanceo"), por eso se excluyen
    # explícitamente con "':' not in f[0]" en el filtro de algoritmos.
    algos_sig = [f for f in filas_reporte_legibles
                 if f[0].startswith("Algoritmo_") and ":" not in f[0] and f[6]]
    norm_sig = [f for f in filas_reporte_legibles
                if f[0].startswith("Normalizacion_") and f[6]]
    bal_sig = [f for f in filas_reporte_legibles
               if f[0].startswith("Balanceo_") and ":" not in f[0] and f[6]]
    inter_sig = [f for f in filas_reporte_legibles if ":" in f[0] and f[6]]

    if algos_sig:
        linea = (f"  - Algoritmo(s) con coeficiente significativamente distinto "
                  f"de {ALGORITMO_REF} (la categoría de referencia): " +
                  ", ".join(f[1].replace("Algoritmo = ", "") for f in algos_sig))
    else:
        linea = (f"  - Ningún algoritmo mostró un coeficiente significativamente "
                  f"distinto de {ALGORITMO_REF} (categoría de referencia) en este "
                  f"modelo conjunto.")
    print(linea)
    lineas_reporte.append(linea)

    linea = (f"  - La normalización {'SÍ' if norm_sig else 'NO'} resultó "
              f"significativa como predictor del Recall en este modelo.")
    print(linea)
    lineas_reporte.append(linea)

    linea = (f"  - El balanceo {'SÍ' if bal_sig else 'NO'} resultó significativo "
              f"como predictor del Recall en este modelo.")
    print(linea)
    lineas_reporte.append(linea)

    if inter_sig:
        linea = (f"  - La interacción Algoritmo:Balanceo SÍ fue significativa "
                  f"en: " + ", ".join(f[1] for f in inter_sig) +
                  " -- esto indica que el efecto de SMOTE SÍ depende de qué "
                  "algoritmo se use.")
    else:
        linea = ("  - La interacción Algoritmo:Balanceo NO fue significativa "
                  "en ningún término -- no hay evidencia, en este modelo, de "
                  "que el efecto de SMOTE dependa de qué algoritmo se use "
                  "(su efecto parece consistente entre algoritmos).")
    print(linea)
    lineas_reporte.append(linea)

    # ------------------------------------------------------------------
    # Resultado final
    # ------------------------------------------------------------------
    bloque_fin = [
        separador("RESULTADO FINAL"),
        "  Fase 7C (Regresión Beta) completada.",
        "",
        "  Salidas generadas:",
        "    MySQL      → regresion_beta "
        f"({len(nombres_exog)} filas de coeficientes + 1 fila Pseudo_R2_McFadden "
        f"= {len(nombres_exog) + (1 if pseudo_r2 is not None else 0)} filas totales)",
        "    CSV        → resultados/csv/regresion_beta.csv",
        "    Reporte    → resumenes/fase7c_regresion_beta/reporte_regresion_beta.txt",
        "",
        "  Puede confirmar 'Fase 7C confirmada, sigue'.",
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
