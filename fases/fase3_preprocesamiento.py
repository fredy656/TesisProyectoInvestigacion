# =============================================================================
# FASE 3 — Preprocesamiento Inicial
# Tesis: Comparación de algoritmos de ML para predicción de diabetes tipo 2
# Investigador: Fredy Edgardo Castellon Osorto
# Universidad Nacional Autónoma de Honduras — Campus Choluteca
# =============================================================================
# Reemplaza ceros biológicos por NaN en las columnas correspondientes y
# serializa ambos datasets en archivos .pkl para las fases siguientes.
#
# IMPORTANTE ANTI-LEAKAGE:
#   La imputación de NaN (SimpleImputer con la mediana) se aplica DENTRO de
#   cada fold en Fase 5/6, únicamente sobre el conjunto de entrenamiento.
#   Aquí solo se marcan los ceros como datos faltantes (NaN).
# =============================================================================

import os
import sys
import datetime
import pickle
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# ---------------------------------------------------------------------------
# Rutas
# ---------------------------------------------------------------------------
RUTA_BASE       = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUTA_DATA       = os.path.join(RUTA_BASE, "data")
RUTA_PROCESADA  = os.path.join(RUTA_BASE, "data_procesada")
RUTA_GRAFICAS   = os.path.join(RUTA_BASE, "graficas", "fase3_preprocesamiento")
RUTA_REPORTE    = os.path.join(RUTA_BASE, "resumenes", "fase3_preprocesamiento", "reporte_preprocesamiento.txt")

CSV_PIDD        = os.path.join(RUTA_DATA, "PimaIndiansDiabetesDatabase.csv")
CSV_FRANKFURT   = os.path.join(RUTA_DATA, "FrankfurtHospitalDiabetesDataset.csv")
PKL_PIDD        = os.path.join(RUTA_PROCESADA, "pidd_preprocessed.pkl")
PKL_FRANKFURT   = os.path.join(RUTA_PROCESADA, "frankfurt_preprocessed.pkl")

COLS_BIOLOGICAS = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

os.makedirs(RUTA_PROCESADA, exist_ok=True)
os.makedirs(RUTA_GRAFICAS, exist_ok=True)
os.makedirs(os.path.dirname(RUTA_REPORTE), exist_ok=True)

sns.set_theme(style="whitegrid", palette="muted")

# ---------------------------------------------------------------------------
# Funciones
# ---------------------------------------------------------------------------

def separador(titulo=""):
    linea = "=" * 65
    return f"\n{linea}\n  {titulo}\n{linea}" if titulo else linea


def reemplazar_ceros_biologicos(df):
    """Devuelve copia del df con ceros → NaN en columnas biológicas."""
    df2 = df.copy()
    for col in COLS_BIOLOGICAS:
        if col in df2.columns:
            df2[col] = df2[col].replace(0, np.nan)
    return df2


def resumen_nan(df_original, df_procesado, nombre, lineas):
    lineas.append(separador(f"ANÁLISIS DE CEROS → NaN: {nombre}"))
    total = len(df_original)
    for col in COLS_BIOLOGICAS:
        if col not in df_original.columns:
            continue
        ceros_antes = (df_original[col] == 0).sum()
        nan_despues = df_procesado[col].isna().sum()
        pct = nan_despues / total * 100
        lineas.append(
            f"  {col:30s}: {ceros_antes:4d} ceros → {nan_despues:4d} NaN ({pct:.1f}%)"
        )
    lineas.append(f"\n  Total NaN por columna tras preprocesamiento:")
    for col in df_procesado.columns:
        n = df_procesado[col].isna().sum()
        if n > 0:
            lineas.append(f"    {col:30s}: {n}")
    return lineas


def grafica_comparacion_nan(df_original, df_procesado, nombre_dataset, archivo):
    """Gráfica de barras comparando ceros antes vs NaN después."""
    cols  = [c for c in COLS_BIOLOGICAS if c in df_original.columns]
    total = len(df_original)

    antes   = [(df_original[c] == 0).sum() / total * 100 for c in cols]
    despues = [df_procesado[c].isna().sum() / total * 100 for c in cols]

    x = np.arange(len(cols))
    ancho = 0.35

    fig, ax = plt.subplots(figsize=(9, 5))
    b1 = ax.bar(x - ancho/2, antes,   ancho, label="Ceros en datos crudos",  color="#4C72B0", alpha=0.85)
    b2 = ax.bar(x + ancho/2, despues, ancho, label="NaN tras preprocesamiento", color="#DD8452", alpha=0.85)

    for b in list(b1) + list(b2):
        h = b.get_height()
        if h > 0:
            ax.text(b.get_x() + b.get_width()/2, h + 0.5,
                    f"{h:.1f}%", ha="center", va="bottom", fontsize=8)

    ax.set_title(f"Ceros → NaN por Variable — {nombre_dataset}",
                 fontsize=13, fontweight="bold", pad=14)
    ax.set_ylabel("% de registros afectados", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(cols, rotation=20, ha="right", fontsize=10)
    ax.legend(fontsize=10)
    ax.set_ylim(0, max(antes + despues) * 1.25 if antes else 10)
    sns.despine(left=True)
    plt.tight_layout()
    plt.savefig(archivo, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [OK] {os.path.basename(archivo)}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lineas_reporte = []

    encabezado = [
        "=" * 65,
        "  REPORTE PREPROCESAMIENTO — FASE 3",
        "  Tesis: Comparación de algoritmos ML / Diabetes Tipo 2",
        "  Investigador: Fredy Edgardo Castellon Osorto",
        f"  Fecha y hora: {timestamp}",
        "=" * 65,
    ]
    for l in encabezado:
        print(l)
    lineas_reporte.extend(encabezado)

    # ------------------------------------------------------------------
    # 1. Cargar datasets
    # ------------------------------------------------------------------
    print(separador("1. CARGANDO DATASETS"))
    lineas_reporte.append(separador("1. CARGANDO DATASETS"))

    df_pidd       = pd.read_csv(CSV_PIDD)
    df_frankfurt  = pd.read_csv(CSV_FRANKFURT)
    print(f"  [OK] PIDD      : {df_pidd.shape[0]} filas × {df_pidd.shape[1]} columnas")
    print(f"  [OK] Frankfurt : {df_frankfurt.shape[0]} filas × {df_frankfurt.shape[1]} columnas")
    lineas_reporte.append(f"  [OK] PIDD      : {df_pidd.shape[0]} × {df_pidd.shape[1]}")
    lineas_reporte.append(f"  [OK] Frankfurt : {df_frankfurt.shape[0]} × {df_frankfurt.shape[1]}")

    # ------------------------------------------------------------------
    # 2. Reemplazar ceros biológicos por NaN
    # ------------------------------------------------------------------
    print(separador("2. REEMPLAZANDO CEROS BIOLÓGICOS → NaN"))
    lineas_reporte.append(separador("2. REEMPLAZANDO CEROS BIOLÓGICOS → NaN"))
    lineas_reporte.append(f"  Columnas tratadas: {COLS_BIOLOGICAS}")
    lineas_reporte.append("  (La imputación real ocurre dentro de cada fold en Fase 5/6)")

    df_pidd_proc      = reemplazar_ceros_biologicos(df_pidd)
    df_frankfurt_proc = reemplazar_ceros_biologicos(df_frankfurt)

    lineas_reporte = resumen_nan(df_pidd,      df_pidd_proc,      "PIDD",      lineas_reporte)
    lineas_reporte = resumen_nan(df_frankfurt, df_frankfurt_proc, "Frankfurt", lineas_reporte)

    # imprimir resumen en consola también
    for l in lineas_reporte[-20:]:
        print(l)

    # ------------------------------------------------------------------
    # 3. Serializar en .pkl
    # ------------------------------------------------------------------
    bloque_pkl = [separador("3. SERIALIZACIÓN EN .pkl")]
    for l in bloque_pkl:
        print(l)
    lineas_reporte.extend(bloque_pkl)

    with open(PKL_PIDD, "wb") as f:
        pickle.dump(df_pidd_proc, f)
    print(f"  [OK] {PKL_PIDD}")
    lineas_reporte.append(f"  [OK] pidd_preprocessed.pkl  — {df_pidd_proc.shape[0]} filas")

    with open(PKL_FRANKFURT, "wb") as f:
        pickle.dump(df_frankfurt_proc, f)
    print(f"  [OK] {PKL_FRANKFURT}")
    lineas_reporte.append(f"  [OK] frankfurt_preprocessed.pkl — {df_frankfurt_proc.shape[0]} filas")

    # verificación rápida de integridad
    with open(PKL_PIDD, "rb") as f:
        check = pickle.load(f)
    assert check.shape == df_pidd_proc.shape, "Error: pkl PIDD corrupto"
    with open(PKL_FRANKFURT, "rb") as f:
        check = pickle.load(f)
    assert check.shape == df_frankfurt_proc.shape, "Error: pkl Frankfurt corrupto"
    print("  [OK] Integridad de archivos .pkl verificada")
    lineas_reporte.append("  [OK] Integridad de archivos .pkl verificada")

    # ------------------------------------------------------------------
    # 4. Gráficas
    # ------------------------------------------------------------------
    bloque_g = [separador("4. GENERANDO GRÁFICAS")]
    for l in bloque_g:
        print(l)
    lineas_reporte.extend(bloque_g)

    grafica_comparacion_nan(
        df_pidd, df_pidd_proc, "PIDD",
        os.path.join(RUTA_GRAFICAS, "g1_ceros_nan_pidd.png"))

    grafica_comparacion_nan(
        df_frankfurt, df_frankfurt_proc, "Frankfurt",
        os.path.join(RUTA_GRAFICAS, "g2_ceros_nan_frankfurt.png"))

    lineas_reporte.append(f"  Carpeta: {RUTA_GRAFICAS}")
    lineas_reporte.append("  [OK] g1_ceros_nan_pidd.png")
    lineas_reporte.append("  [OK] g2_ceros_nan_frankfurt.png")

    # ------------------------------------------------------------------
    # Resultado final
    # ------------------------------------------------------------------
    bloque_fin = [
        separador("RESULTADO FINAL"),
        "  Preprocesamiento inicial completado correctamente.",
        "  Archivos .pkl listos en data_procesada/",
        "  Gráficas generadas en graficas/fase3_preprocesamiento/",
        "  Puede confirmar 'Fase 3 confirmada, sigue'.",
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
