# =============================================================================
# FASE 2 — Exploración de Datos (EDA)
# Tesis: Comparación de algoritmos de ML para predicción de diabetes tipo 2
# Investigador: Fredy Edgardo Castellon Osorto
# Universidad Nacional Autónoma de Honduras — Campus Choluteca
# =============================================================================
# Genera 4 gráficas y un reporte textual de ambos datasets (PIDD y Frankfurt).
# No realiza ningún preprocesamiento — solo análisis exploratorio sobre datos crudos.
# =============================================================================

import os
import sys
import datetime
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # sin ventana gráfica, solo guarda archivos
import matplotlib.pyplot as plt
import seaborn as sns

# ---------------------------------------------------------------------------
# Rutas
# ---------------------------------------------------------------------------
RUTA_BASE      = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUTA_DATA      = os.path.join(RUTA_BASE, "data")
RUTA_GRAFICAS  = os.path.join(RUTA_BASE, "graficas", "fase2_eda")
RUTA_REPORTE   = os.path.join(RUTA_BASE, "resumenes", "fase2_eda", "reporte_eda.txt")

CSV_PIDD       = os.path.join(RUTA_DATA, "PimaIndiansDiabetesDatabase.csv")
CSV_FRANKFURT  = os.path.join(RUTA_DATA, "FrankfurtHospitalDiabetesDataset.csv")

COLS_BIOLOGICAS = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

os.makedirs(RUTA_GRAFICAS, exist_ok=True)
os.makedirs(os.path.dirname(RUTA_REPORTE), exist_ok=True)

# ---------------------------------------------------------------------------
# Estilo visual unificado
# ---------------------------------------------------------------------------
sns.set_theme(style="whitegrid", palette="muted")
COLOR_0  = "#4C72B0"   # azul — no diabético
COLOR_1  = "#DD8452"   # naranja — diabético
FIGSIZE  = (8, 5)

# ---------------------------------------------------------------------------
# Funciones auxiliares
# ---------------------------------------------------------------------------

def separador(titulo=""):
    linea = "=" * 65
    return f"\n{linea}\n  {titulo}\n{linea}" if titulo else linea


def cargar_dataset(ruta, nombre):
    df = pd.read_csv(ruta)
    print(f"  [OK] {nombre}: {df.shape[0]} filas × {df.shape[1]} columnas")
    return df


def resumen_basico(df, nombre, lineas):
    lineas.append(separador(f"DATASET: {nombre}"))
    lineas.append(f"  Dimensiones : {df.shape[0]} filas × {df.shape[1]} columnas")
    lineas.append(f"  Columnas    : {list(df.columns)}")
    lineas.append(f"  Tipos       :")
    for col, dtype in df.dtypes.items():
        lineas.append(f"    {col:30s}: {dtype}")
    lineas.append(f"  Valores nulos (NaN reales):")
    for col in df.columns:
        n = df[col].isna().sum()
        lineas.append(f"    {col:30s}: {n}")
    # Distribución de clases
    dist = df["Outcome"].value_counts().sort_index()
    total = len(df)
    lineas.append(f"  Distribución de clases (Outcome):")
    lineas.append(f"    0 — No diabético: {dist.get(0,0):5d}  ({dist.get(0,0)/total*100:.1f}%)")
    lineas.append(f"    1 — Diabético   : {dist.get(1,0):5d}  ({dist.get(1,0)/total*100:.1f}%)")
    # Estadísticas descriptivas
    lineas.append(f"  Estadísticas descriptivas:")
    desc = df.describe().round(3).to_string()
    for l in desc.split("\n"):
        lineas.append(f"    {l}")
    # Ceros biológicos
    lineas.append(f"  Ceros biológicos detectados:")
    for col in COLS_BIOLOGICAS:
        if col in df.columns:
            n = (df[col] == 0).sum()
            pct = n / total * 100
            lineas.append(f"    {col:30s}: {n:5d} ({pct:.1f}%)")
    return lineas


# ---------------------------------------------------------------------------
# Gráficas
# ---------------------------------------------------------------------------

def grafica_distribucion_clases(df, nombre_dataset, archivo):
    """Gráfica 1 o 2 — distribución de clases."""
    dist = df["Outcome"].value_counts().sort_index()
    total = len(df)
    etiquetas = ["No diabético (0)", "Diabético (1)"]
    valores   = [dist.get(0, 0), dist.get(1, 0)]
    porcentajes = [v / total * 100 for v in valores]

    fig, ax = plt.subplots(figsize=FIGSIZE)
    barras = ax.bar(etiquetas, valores, color=[COLOR_0, COLOR_1], edgecolor="white", linewidth=0.8)
    for barra, pct in zip(barras, porcentajes):
        ax.text(barra.get_x() + barra.get_width() / 2,
                barra.get_height() + total * 0.01,
                f"{barra.get_height():,}\n({pct:.1f}%)",
                ha="center", va="bottom", fontsize=11, fontweight="bold")
    ax.set_title(f"Distribución de Clases — {nombre_dataset}", fontsize=13, fontweight="bold", pad=14)
    ax.set_ylabel("Número de registros", fontsize=11)
    ax.set_ylim(0, max(valores) * 1.18)
    ax.tick_params(axis="x", labelsize=11)
    sns.despine(left=True)
    plt.tight_layout()
    plt.savefig(archivo, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [OK] {os.path.basename(archivo)}")


def grafica_ceros_biologicos(df, nombre_dataset, archivo):
    """Gráfica 3 o 4 — porcentaje de ceros biológicos por columna."""
    total = len(df)
    cols  = [c for c in COLS_BIOLOGICAS if c in df.columns]
    pcts  = [(df[c] == 0).sum() / total * 100 for c in cols]
    counts = [(df[c] == 0).sum() for c in cols]

    fig, ax = plt.subplots(figsize=FIGSIZE)
    barras = ax.barh(cols, pcts, color="#E07B54", edgecolor="white", linewidth=0.8)
    for barra, cnt, pct in zip(barras, counts, pcts):
        ax.text(pct + 0.5, barra.get_y() + barra.get_height() / 2,
                f"{cnt} ({pct:.1f}%)",
                va="center", fontsize=10)
    ax.set_title(f"Ceros Biológicos por Variable — {nombre_dataset}",
                 fontsize=13, fontweight="bold", pad=14)
    ax.set_xlabel("Porcentaje de registros con valor = 0 (%)", fontsize=11)
    ax.set_xlim(0, max(pcts) * 1.3 if max(pcts) > 0 else 10)
    sns.despine(left=True, bottom=False)
    plt.tight_layout()
    plt.savefig(archivo, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [OK] {os.path.basename(archivo)}")



# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass

    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lineas_reporte = []

    encabezado = [
        "=" * 65,
        "  REPORTE EDA — FASE 2",
        "  Tesis: Comparación de algoritmos ML / Diabetes Tipo 2",
        "  Investigador: Fredy Edgardo Castellon Osorto",
        f"  Fecha y hora: {timestamp}",
        "=" * 65,
    ]
    for l in encabezado:
        print(l)
    lineas_reporte.extend(encabezado)

    # ------------------------------------------------------------------
    # Cargar datasets
    # ------------------------------------------------------------------
    print(separador("CARGANDO DATASETS"))
    lineas_reporte.append(separador("CARGANDO DATASETS"))
    df_pidd      = cargar_dataset(CSV_PIDD,      "PIDD")
    df_frankfurt = cargar_dataset(CSV_FRANKFURT, "Frankfurt")

    # ------------------------------------------------------------------
    # Resúmenes estadísticos
    # ------------------------------------------------------------------
    lineas_reporte = resumen_basico(df_pidd,      "PIDD (Pima Indians)",   lineas_reporte)
    lineas_reporte = resumen_basico(df_frankfurt, "Frankfurt Hospital",     lineas_reporte)

    # ------------------------------------------------------------------
    # Gráficas
    # ------------------------------------------------------------------
    bloque_g = [separador("GENERANDO GRÁFICAS")]
    for l in bloque_g:
        print(l)
    lineas_reporte.extend(bloque_g)

    grafica_distribucion_clases(
        df_pidd, "PIDD",
        os.path.join(RUTA_GRAFICAS, "g1_distribucion_clases_pidd.png"))

    grafica_distribucion_clases(
        df_frankfurt, "Frankfurt",
        os.path.join(RUTA_GRAFICAS, "g2_distribucion_clases_frankfurt.png"))

    grafica_ceros_biologicos(
        df_pidd, "PIDD",
        os.path.join(RUTA_GRAFICAS, "g3_ceros_biologicos_pidd.png"))

    grafica_ceros_biologicos(
        df_frankfurt, "Frankfurt",
        os.path.join(RUTA_GRAFICAS, "g4_ceros_biologicos_frankfurt.png"))

    graficas_generadas = [
        "g1_distribucion_clases_pidd.png",
        "g2_distribucion_clases_frankfurt.png",
        "g3_ceros_biologicos_pidd.png",
        "g4_ceros_biologicos_frankfurt.png",
    ]
    lineas_reporte.append(f"\n  Carpeta: {RUTA_GRAFICAS}")
    for g in graficas_generadas:
        lineas_reporte.append(f"  [OK] {g}")

    # ------------------------------------------------------------------
    # Resultado final
    # ------------------------------------------------------------------
    bloque_fin = [
        separador("RESULTADO FINAL"),
        "  EDA completado correctamente.",
        f"  Gráficas generadas : {len(graficas_generadas)}  →  graficas/fase2_eda/",
        f"  Reporte guardado   : resumenes/fase2_eda/reporte_eda.txt",
        "  Puede confirmar 'Fase 2 confirmada, sigue'.",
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
