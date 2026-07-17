# =============================================================================
# FASE 9 — Visualizaciones Finales
# Tesis: Comparación de algoritmos de ML para predicción de diabetes tipo 2
# Investigador: Fredy Edgardo Castellon Osorto
# Universidad Nacional Autónoma de Honduras — Campus Choluteca
# =============================================================================
# Genera 10 gráficas finales a partir de datos ya registrados (no entrena
# nada nuevo, salvo el recálculo interno de predict_proba para las curvas
# ROC/PR, que reproduce la misma semilla y no toca MySQL/CSV):
#   1. Heatmap de Recall promedio — Algoritmo x (Normalización + Balanceo),
#      las 20 configuraciones reales de resumen_configuracion.
#   2. Boxplot de Recall por Algoritmo — distribución de los 40 valores
#      crudos por fold de cada algoritmo (Fase 5 + Fase 6, ambas
#      normalizaciones), desde registro_experimental.
#   3. Matriz de confusión agregada — PIDD, mejor configuración (suma de
#      VP/FP/FN/VN de sus 10 folds).
#   4. Matriz de confusión — Frankfurt (caso 201, Fase 8, validación
#      externa, un solo caso, sin agregación).
#   5. Radar (araña) — 5 algoritmos, cada uno con su mejor configuración
#      (mayor Recall_Promedio), 5 ejes = Accuracy/Precisión/Recall/
#      F1-Score/AUC-ROC.
#   6. Radar (araña) — SVM, sus 4 condiciones experimentales
#      (MinMax/Z-score x SMOTE/Sin balanceo), mismos 5 ejes.
#   7. Curvas ROC + Precision-Recall — mejor configuración (10 curvas de
#      fold, promedio interno, y curva externa sobre Frankfurt desde
#      modelo_final.pkl). Recalcula predict_proba reproduciendo el mismo
#      StratifiedKFold(random_state=42) de motor_experimento.py -- NO
#      inserta nada nuevo en MySQL/CSV, solo recalcula para graficar.
#   8. Barras — ranking de las 20 configuraciones por Recall promedio.
#   9. Forest plot — coeficientes de la Regresión Beta (Fase 7C) con IC 95%.
#  10. Boxplot — Recall Con SMOTE vs Sin balanceo (complementa Fase 7B).
# =============================================================================

import os
import sys
import pickle
import datetime

import numpy as np
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import seaborn as sns
import mysql.connector
from sklearn.model_selection import StratifiedKFold
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_curve, precision_recall_curve, auc as sk_auc
from imblearn.over_sampling import SMOTE

RUTA_BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if RUTA_BASE not in sys.path:
    sys.path.insert(0, RUTA_BASE)

import config

RUTA_GRAFICAS = os.path.join(config.RUTA_GRAFICAS, "fase9_finales")
RUTA_REPORTE = os.path.join(config.RUTA_RESUMENES, "fase9_finales", "reporte_fase9.txt")

os.makedirs(RUTA_GRAFICAS, exist_ok=True)
os.makedirs(os.path.dirname(RUTA_REPORTE), exist_ok=True)

sns.set_theme(style="whitegrid", palette="muted")

ORDEN_ALGORITMOS = ["Regresión Logística", "SVM", "Random Forest", "XGBoost", "LightGBM"]
ORDEN_COMBOS = [
    ("MinMax Scaling", config.BALANCEO_SMOTE, "MinMax\n+ SMOTE"),
    ("Z-score Standardization", config.BALANCEO_SMOTE, "Z-score\n+ SMOTE"),
    ("MinMax Scaling", config.BALANCEO_SIN, "MinMax\nSin SMOTE"),
    ("Z-score Standardization", config.BALANCEO_SIN, "Z-score\nSin SMOTE"),
]


def separador(titulo=""):
    linea = "=" * 65
    return f"\n{linea}\n  {titulo}\n{linea}" if titulo else linea


def conectar():
    return mysql.connector.connect(**config.DB_CONFIG)


# ---------------------------------------------------------------------------
# 1. Heatmap de Recall promedio por combinación
# ---------------------------------------------------------------------------

def grafica_heatmap_recall(cur):
    cur.execute("""
        SELECT Algoritmo, Normalizacion, Balanceo, Recall_Promedio
        FROM resumen_configuracion
    """)
    filas = cur.fetchall()
    mapa = {(f["Algoritmo"], f["Normalizacion"], f["Balanceo"]): float(f["Recall_Promedio"])
            for f in filas}

    matriz = np.zeros((len(ORDEN_ALGORITMOS), len(ORDEN_COMBOS)))
    for i, algo in enumerate(ORDEN_ALGORITMOS):
        for j, (norm, bal, _) in enumerate(ORDEN_COMBOS):
            matriz[i, j] = mapa.get((algo, norm, bal), np.nan)

    fig, ax = plt.subplots(figsize=(8.5, 6))
    sns.heatmap(matriz, annot=True, fmt=".4f", cmap="YlGnBu",
                xticklabels=[c[2] for c in ORDEN_COMBOS],
                yticklabels=ORDEN_ALGORITMOS,
                linewidths=0.6, linecolor="white",
                cbar_kws={"label": "Recall promedio"}, ax=ax,
                annot_kws={"size": 10})
    ax.set_title("Recall Promedio por Configuración\n"
                  "(Algoritmo x Normalización x Balanceo — 20 configuraciones)",
                 fontsize=12, fontweight="bold", pad=14)
    plt.xticks(rotation=0, fontsize=9)
    plt.yticks(rotation=0, fontsize=9)
    plt.tight_layout()
    ruta = os.path.join(RUTA_GRAFICAS, "heatmap_recall_algoritmo_normalizacion.png")
    plt.savefig(ruta, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [OK] {os.path.basename(ruta)}")
    return len(filas)


# ---------------------------------------------------------------------------
# 2. Boxplot de Recall por algoritmo (datos crudos por fold)
# ---------------------------------------------------------------------------

def grafica_boxplot_recall(cur):
    cur.execute("""
        SELECT Algoritmo, Recall
        FROM registro_experimental
        WHERE Run_ID IN ('FASE5', 'FASE6')
    """)
    filas = cur.fetchall()
    datos_por_algo = {a: [] for a in ORDEN_ALGORITMOS}
    for f in filas:
        datos_por_algo[f["Algoritmo"]].append(float(f["Recall"]))

    valores = [datos_por_algo[a] for a in ORDEN_ALGORITMOS]

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.boxplot(valores, tick_labels=ORDEN_ALGORITMOS, patch_artist=True,
               boxprops=dict(facecolor="#4C72B0", alpha=0.7),
               medianprops=dict(color="#1F3864", linewidth=2))
    for i, v in enumerate(valores, start=1):
        ax.scatter([i] * len(v), v, alpha=0.25, color="#1F3864", s=14, zorder=3)

    ax.set_title("Distribución de Recall por Algoritmo\n"
                  "(200 casos: 5 algoritmos x 2 normalizaciones x 2 balanceos x 10 folds)",
                 fontsize=12, fontweight="bold", pad=14)
    ax.set_ylabel("Recall")
    plt.xticks(rotation=15, ha="right")
    sns.despine(left=True)
    plt.tight_layout()
    ruta = os.path.join(RUTA_GRAFICAS, "boxplot_recall_por_algoritmo.png")
    plt.savefig(ruta, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [OK] {os.path.basename(ruta)}")
    return sum(len(v) for v in valores)


# ---------------------------------------------------------------------------
# 3 y 4. Matrices de confusión (PIDD agregada + Frankfurt)
# ---------------------------------------------------------------------------

def _dibujar_matriz_confusion(vp, fp, fn, vn, titulo, subtitulo, ruta):
    total = vp + fp + fn + vn
    matriz = np.array([[vn, fp], [fn, vp]])
    etiquetas = np.array([
        [f"VN\n{vn}\n({vn/total*100:.1f}%)", f"FP\n{fp}\n({fp/total*100:.1f}%)"],
        [f"FN\n{fn}\n({fn/total*100:.1f}%)", f"VP\n{vp}\n({vp/total*100:.1f}%)"],
    ])

    fig, ax = plt.subplots(figsize=(6, 5.5))
    sns.heatmap(matriz, annot=etiquetas, fmt="", cmap="Blues",
                xticklabels=["Predicho: NO (0)", "Predicho: SÍ (1)"],
                yticklabels=["Real: NO (0)", "Real: SÍ (1)"],
                linewidths=1, linecolor="white", cbar=False, ax=ax,
                annot_kws={"size": 11, "fontweight": "bold"})
    ax.set_title(f"{titulo}\n{subtitulo}", fontsize=12, fontweight="bold", pad=14)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(ruta, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [OK] {os.path.basename(ruta)}")


def grafica_matriz_pidd(cur):
    cur.execute("""
        SELECT Algoritmo, Normalizacion, Balanceo, Config_ID, VP, FP, FN, VN
        FROM registro_experimental
        WHERE Config_ID = (
            SELECT Config_ID FROM resumen_configuracion
            ORDER BY Recall_Promedio DESC LIMIT 1
        )
    """)
    filas = cur.fetchall()
    vp = sum(f["VP"] for f in filas)
    fp = sum(f["FP"] for f in filas)
    fn = sum(f["FN"] for f in filas)
    vn = sum(f["VN"] for f in filas)

    subtitulo = (f"{filas[0]['Algoritmo']} + {filas[0]['Normalizacion']} + "
                  f"{filas[0]['Balanceo']} — suma de 10 folds (validación cruzada)")
    ruta = os.path.join(RUTA_GRAFICAS, "matriz_confusion_pidd.png")
    _dibujar_matriz_confusion(vp, fp, fn, vn, "Matriz de Confusión — PIDD (agregada)",
                               subtitulo, ruta)
    return vp, fp, fn, vn, filas[0]["Config_ID"]


def grafica_matriz_frankfurt(cur):
    cur.execute("""
        SELECT Algoritmo, Normalizacion, Balanceo, VP, FP, FN, VN
        FROM registro_experimental
        WHERE Run_ID = 'FASE8'
        LIMIT 1
    """)
    fila = cur.fetchone()
    subtitulo = (f"{fila['Algoritmo']} + {fila['Normalizacion']} + {fila['Balanceo']} — "
                  f"entrenado en PIDD completo, evaluado sin reentrenar")
    ruta = os.path.join(RUTA_GRAFICAS, "matriz_confusion_frankfurt.png")
    _dibujar_matriz_confusion(fila["VP"], fila["FP"], fila["FN"], fila["VN"],
                               "Matriz de Confusión — Frankfurt (validación externa)",
                               subtitulo, ruta)
    return fila["VP"], fila["FP"], fila["FN"], fila["VN"]


# ---------------------------------------------------------------------------
# 5 y 6. Gráficas de radar (araña) — 5 métricas por eje
# ---------------------------------------------------------------------------

METRICAS_RADAR = ["Accuracy", "Precisión", "Recall", "F1-Score", "AUC-ROC"]


def _promedios_metricas_config(cur, config_id):
    """[Accuracy, Precision, Recall, F1, AUC-ROC] promedio para un Config_ID.
    Accuracy/Recall/F1/AUC-ROC salen ya agregados de resumen_configuracion;
    Precision se promedia aquí mismo desde registro_experimental porque
    resumen_configuracion NO tiene columna Precision_Promedio (no se altera
    esa tabla ya aprobada, solo se calcula el promedio al vuelo)."""
    cur.execute("""
        SELECT Accuracy_Promedio, Recall_Promedio, F1_Promedio, AUC_ROC_Promedio
        FROM resumen_configuracion WHERE Config_ID = %s
    """, (config_id,))
    r = cur.fetchone()
    cur.execute("""
        SELECT AVG(Precision_val) AS precision_prom
        FROM registro_experimental
        WHERE Config_ID = %s AND Run_ID IN ('FASE5', 'FASE6')
    """, (config_id,))
    p = cur.fetchone()
    return [
        float(r["Accuracy_Promedio"]),
        float(p["precision_prom"]),
        float(r["Recall_Promedio"]),
        float(r["F1_Promedio"]),
        float(r["AUC_ROC_Promedio"]),
    ]


def _dibujar_radar(series: dict, titulo, ruta):
    """series: {nombre_serie: [Accuracy, Precision, Recall, F1, AUC-ROC]}"""
    n = len(METRICAS_RADAR)
    angulos = [i / n * 2 * np.pi for i in range(n)]
    angulos += angulos[:1]

    fig, ax = plt.subplots(figsize=(7.5, 7.5), subplot_kw=dict(polar=True))
    colores = sns.color_palette("muted", n_colors=len(series))

    for (nombre, valores), color in zip(series.items(), colores):
        vals = valores + valores[:1]
        ax.plot(angulos, vals, linewidth=2, label=nombre, color=color)
        ax.fill(angulos, vals, alpha=0.12, color=color)

    ax.set_xticks(angulos[:-1])
    ax.set_xticklabels(METRICAS_RADAR, fontsize=10)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"], fontsize=8)
    ax.set_title(titulo, fontsize=12, fontweight="bold", pad=28)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.12), fontsize=9)
    plt.tight_layout()
    plt.savefig(ruta, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [OK] {os.path.basename(ruta)}")


def grafica_radar_algoritmos(cur):
    """Radar 1: un polígono por algoritmo, usando su MEJOR configuración
    (mayor Recall_Promedio entre sus 4 configuraciones)."""
    series = {}
    mejores_config = {}
    for algo in ORDEN_ALGORITMOS:
        cur.execute("""
            SELECT Config_ID FROM resumen_configuracion
            WHERE Algoritmo = %s ORDER BY Recall_Promedio DESC LIMIT 1
        """, (algo,))
        config_id = cur.fetchone()["Config_ID"]
        mejores_config[algo] = config_id
        series[algo] = _promedios_metricas_config(cur, config_id)

    ruta = os.path.join(RUTA_GRAFICAS, "radar_algoritmos_mejor_config.png")
    _dibujar_radar(
        series,
        "Comparación de Algoritmos — Mejor Configuración de cada uno\n"
        "(Accuracy, Precisión, Recall, F1-Score, AUC-ROC)",
        ruta)
    return mejores_config


def grafica_radar_svm_condiciones(cur):
    """Radar 2: un polígono por cada una de las 4 configuraciones de SVM."""
    cur.execute("""
        SELECT Config_ID, Normalizacion, Balanceo FROM resumen_configuracion
        WHERE Algoritmo = 'SVM'
    """)
    filas = cur.fetchall()
    series = {}
    for f in filas:
        etiqueta = f"{f['Normalizacion'].split()[0]} + {f['Balanceo']}"
        series[etiqueta] = _promedios_metricas_config(cur, f["Config_ID"])

    ruta = os.path.join(RUTA_GRAFICAS, "radar_svm_condiciones.png")
    _dibujar_radar(
        series,
        "SVM — Comparación de las 4 Condiciones Experimentales\n"
        "(Accuracy, Precisión, Recall, F1-Score, AUC-ROC)",
        ruta)
    return len(series)


# ---------------------------------------------------------------------------
# 7. Curvas ROC + Precision-Recall — mejor configuración (interna + externa)
# ---------------------------------------------------------------------------

def _obtener_probabilidades_cv(algoritmo, normalizacion, balanceo):
    """Reproduce el mismo StratifiedKFold(k=10, random_state=42) de
    motor_experimento.ejecutar_experimento() para la configuración dada, y
    devuelve las listas (y_test, y_proba) de cada uno de los 10 folds.
    NO llama a FRELogger ni inserta nada en MySQL/CSV -- solo recalcula
    predict_proba (con la misma semilla y los mismos datos que la corrida
    oficial) para poder graficar la curva ROC/PR, que no se almacena como
    dato tabular en el instrumento."""
    with open(config.PKL_PIDD, "rb") as f:
        df = pickle.load(f)
    X = df.drop(columns=["Outcome"]).values
    y = df["Outcome"].values

    skf = StratifiedKFold(n_splits=config.K_FOLDS, shuffle=True,
                           random_state=config.RANDOM_STATE)

    y_test_folds, y_proba_folds = [], []
    for train_idx, test_idx in skf.split(X, y):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        imputer = SimpleImputer(strategy="median")
        X_train = imputer.fit_transform(X_train)
        X_test = imputer.transform(X_test)

        scaler = config.NORMALIZACIONES[normalizacion]()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

        if balanceo == config.BALANCEO_SMOTE:
            smote = SMOTE(random_state=config.RANDOM_STATE)
            X_train, y_train = smote.fit_resample(X_train, y_train)

        modelo = config.ALGORITMOS[algoritmo]()
        modelo.fit(X_train, y_train)
        y_proba = modelo.predict_proba(X_test)[:, 1]

        y_test_folds.append(y_test)
        y_proba_folds.append(y_proba)

    return y_test_folds, y_proba_folds


def grafica_roc_pr(cur):
    """Panel doble: ROC (izq) y Precision-Recall (der) de la mejor
    configuración -- 10 curvas de fold (delgadas, internas) + promedio
    interno + curva externa (Frankfurt, desde modelo_final.pkl ya
    entrenado con PIDD completo, sin reentrenar)."""
    cur.execute("""
        SELECT Algoritmo, Normalizacion, Balanceo FROM resumen_configuracion
        ORDER BY Recall_Promedio DESC LIMIT 1
    """)
    mejor = cur.fetchone()
    algoritmo = mejor["Algoritmo"]
    normalizacion = mejor["Normalizacion"]
    balanceo = mejor["Balanceo"]

    y_test_folds, y_proba_folds = _obtener_probabilidades_cv(
        algoritmo, normalizacion, balanceo)

    modelo_dict = joblib.load(os.path.join(config.RUTA_MODELOS, "modelo_final.pkl"))
    pipeline = modelo_dict["pipeline"]
    with open(config.PKL_FRANKFURT, "rb") as f:
        df_frank = pickle.load(f)
    X_frank = df_frank.drop(columns=["Outcome"]).values
    y_frank = df_frank["Outcome"].values
    y_proba_frank = pipeline.predict_proba(X_frank)[:, 1]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # --- Panel 1: ROC ---
    mean_fpr = np.linspace(0, 1, 200)
    tprs = []
    for y_t, y_p in zip(y_test_folds, y_proba_folds):
        fpr, tpr, _ = roc_curve(y_t, y_p)
        ax1.plot(fpr, tpr, color="gray", alpha=0.25, linewidth=1)
        tpr_interp = np.interp(mean_fpr, fpr, tpr)
        tpr_interp[0] = 0.0
        tprs.append(tpr_interp)
    mean_tpr = np.mean(tprs, axis=0)
    mean_tpr[-1] = 1.0
    auc_cv = sk_auc(mean_fpr, mean_tpr)
    ax1.plot(mean_fpr, mean_tpr, color="#1F3864", linewidth=2.5,
              label=f"CV interna (media 10 folds), AUC={auc_cv:.4f}")

    fpr_ext, tpr_ext, _ = roc_curve(y_frank, y_proba_frank)
    auc_ext = sk_auc(fpr_ext, tpr_ext)
    ax1.plot(fpr_ext, tpr_ext, color="#C0392B", linewidth=2.5,
              label=f"Externa (Frankfurt), AUC={auc_ext:.4f}")
    ax1.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
    ax1.set_xlabel("Tasa de Falsos Positivos (1 − Especificidad)")
    ax1.set_ylabel("Tasa de Verdaderos Positivos (Recall)")
    ax1.set_title("Curva ROC", fontsize=12, fontweight="bold")
    ax1.legend(loc="lower right", fontsize=9)

    # --- Panel 2: Precision-Recall ---
    for y_t, y_p in zip(y_test_folds, y_proba_folds):
        prec, rec, _ = precision_recall_curve(y_t, y_p)
        ax2.plot(rec, prec, color="gray", alpha=0.25, linewidth=1)

    mean_recall = np.linspace(0, 1, 200)
    precisions = []
    for y_t, y_p in zip(y_test_folds, y_proba_folds):
        prec, rec, _ = precision_recall_curve(y_t, y_p)
        orden = np.argsort(rec)
        precisions.append(np.interp(mean_recall, rec[orden], prec[orden]))
    mean_precision = np.mean(precisions, axis=0)
    ax2.plot(mean_recall, mean_precision, color="#1F3864", linewidth=2.5,
              label="CV interna (media 10 folds)")

    prec_ext, rec_ext, _ = precision_recall_curve(y_frank, y_proba_frank)
    ax2.plot(rec_ext, prec_ext, color="#C0392B", linewidth=2.5,
              label="Externa (Frankfurt)")

    prevalencia_cv = float(np.concatenate(y_test_folds).mean())
    ax2.axhline(prevalencia_cv, linestyle="--", color="gray", linewidth=1,
                 label=f"Línea base (prevalencia={prevalencia_cv:.3f})")
    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precisión")
    ax2.set_title("Curva Precisión-Recall", fontsize=12, fontweight="bold")
    ax2.legend(loc="lower left", fontsize=9)

    fig.suptitle(f"{algoritmo} + {normalizacion} + {balanceo} — Mejor Configuración",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    ruta = os.path.join(RUTA_GRAFICAS, "roc_pr_mejor_modelo.png")
    plt.savefig(ruta, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [OK] {os.path.basename(ruta)}")
    return algoritmo, normalizacion, balanceo, auc_cv, auc_ext


# ---------------------------------------------------------------------------
# 8. Barras — ranking de 20 configuraciones por Recall
# ---------------------------------------------------------------------------

def grafica_ranking_configuraciones(cur):
    cur.execute("""
        SELECT Config_ID, Algoritmo, Normalizacion, Balanceo, Recall_Promedio
        FROM resumen_configuracion ORDER BY Recall_Promedio ASC
    """)
    filas = cur.fetchall()
    etiquetas = [
        f"{f['Algoritmo']} + {f['Normalizacion'].split()[0]} + "
        f"{'SMOTE' if f['Balanceo'] == config.BALANCEO_SMOTE else 'Sin bal.'}"
        for f in filas
    ]
    valores = [float(f["Recall_Promedio"]) for f in filas]
    colores = ["#4C72B0" if f["Balanceo"] == config.BALANCEO_SMOTE else "#DD8452"
               for f in filas]

    fig, ax = plt.subplots(figsize=(9, 9))
    barras = ax.barh(etiquetas, valores, color=colores)
    for barra, valor in zip(barras, valores):
        ax.text(valor + 0.006, barra.get_y() + barra.get_height() / 2,
                 f"{valor:.4f}", va="center", fontsize=8)

    leyenda = [Patch(facecolor="#4C72B0", label="SMOTE (intra-fold)"),
               Patch(facecolor="#DD8452", label="Sin balanceo")]
    ax.legend(handles=leyenda, loc="lower right", fontsize=9)

    ax.set_xlabel("Recall promedio (10 folds)")
    ax.set_title("Ranking de las 20 Configuraciones Experimentales por Recall",
                 fontsize=12, fontweight="bold", pad=14)
    ax.set_xlim(0, 1)
    plt.tight_layout()
    ruta = os.path.join(RUTA_GRAFICAS, "ranking_configuraciones_recall.png")
    plt.savefig(ruta, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [OK] {os.path.basename(ruta)}")
    return len(filas)


# ---------------------------------------------------------------------------
# 9. Forest plot — coeficientes de la Regresión Beta (Fase 7C)
# ---------------------------------------------------------------------------

def grafica_forest_regresion_beta(cur):
    cur.execute("""
        SELECT Variable, Coeficiente, Error_Estandar, Significativo
        FROM regresion_beta WHERE Variable != 'Pseudo_R2_McFadden' ORDER BY ID
    """)
    filas = cur.fetchall()
    variables = [f["Variable"] for f in filas]
    coefs = [float(f["Coeficiente"]) for f in filas]
    ic95 = [1.96 * float(f["Error_Estandar"]) for f in filas]
    colores = ["#C0392B" if f["Significativo"] == "Sí" else "#7f8c8d" for f in filas]

    fig, ax = plt.subplots(figsize=(9, 7))
    y_pos = np.arange(len(variables))
    for x, y, err, color in zip(coefs, y_pos, ic95, colores):
        ax.errorbar([x], [y], xerr=[[err], [err]], fmt="none", ecolor=color,
                     elinewidth=2, capsize=4, zorder=2)
    ax.scatter(coefs, y_pos, color=colores, s=45, zorder=3)

    ax.axvline(0, linestyle="--", color="gray", linewidth=1)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(variables, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Coeficiente (escala logit) con IC 95%")
    ax.set_title("Regresión Beta — Coeficientes del Modelo Conjunto\n"
                  "(rojo = significativo p<0.05, gris = no significativo)",
                 fontsize=12, fontweight="bold", pad=14)
    plt.tight_layout()
    ruta = os.path.join(RUTA_GRAFICAS, "forest_regresion_beta.png")
    plt.savefig(ruta, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [OK] {os.path.basename(ruta)}")
    return len(filas)


# ---------------------------------------------------------------------------
# 10. Boxplot — Recall: Con SMOTE vs Sin balanceo
# ---------------------------------------------------------------------------

def grafica_boxplot_balanceo(cur):
    cur.execute("""
        SELECT Balanceo, Recall FROM registro_experimental
        WHERE Run_ID IN ('FASE5', 'FASE6')
    """)
    filas = cur.fetchall()
    con_smote = [float(f["Recall"]) for f in filas if f["Balanceo"] == config.BALANCEO_SMOTE]
    sin_bal = [float(f["Recall"]) for f in filas if f["Balanceo"] == config.BALANCEO_SIN]

    fig, ax = plt.subplots(figsize=(7, 6))
    valores = [con_smote, sin_bal]
    etiquetas = ["Con SMOTE\n(intra-fold)", "Sin balanceo"]
    ax.boxplot(valores, tick_labels=etiquetas, patch_artist=True,
               boxprops=dict(facecolor="#4C72B0", alpha=0.7),
               medianprops=dict(color="#1F3864", linewidth=2))
    for i, v in enumerate(valores, start=1):
        ax.scatter([i] * len(v), v, alpha=0.2, color="#1F3864", s=12, zorder=3)

    ax.set_ylabel("Recall")
    ax.set_title("Recall: Con SMOTE vs Sin Balanceo\n"
                  "(100 casos por grupo — Mann-Whitney U, Fase 7B)",
                 fontsize=12, fontweight="bold", pad=14)
    sns.despine(left=True)
    plt.tight_layout()
    ruta = os.path.join(RUTA_GRAFICAS, "boxplot_recall_balanceo.png")
    plt.savefig(ruta, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [OK] {os.path.basename(ruta)}")
    return len(con_smote), len(sin_bal)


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
        "  REPORTE FASE 9 — VISUALIZACIONES FINALES",
        "  Tesis: Comparación de algoritmos ML / Diabetes Tipo 2",
        "  Investigador: Fredy Edgardo Castellon Osorto",
        f"  Fecha y hora: {timestamp}",
        "=" * 65,
    ]
    for l in encabezado:
        print(l)
    lineas_reporte.extend(encabezado)

    conn = conectar()
    cur = conn.cursor(dictionary=True)

    bloque = [separador("1. HEATMAP — RECALL POR CONFIGURACIÓN")]
    for l in bloque:
        print(l)
    lineas_reporte.extend(bloque)
    n_configs = grafica_heatmap_recall(cur)
    lineas_reporte.append(f"  [OK] heatmap_recall_algoritmo_normalizacion.png "
                           f"({n_configs} configuraciones)")

    bloque = [separador("2. BOXPLOT — RECALL POR ALGORITMO")]
    for l in bloque:
        print(l)
    lineas_reporte.extend(bloque)
    n_casos = grafica_boxplot_recall(cur)
    lineas_reporte.append(f"  [OK] boxplot_recall_por_algoritmo.png ({n_casos} casos)")

    bloque = [separador("3. MATRIZ DE CONFUSIÓN — PIDD (agregada, mejor configuración)")]
    for l in bloque:
        print(l)
    lineas_reporte.extend(bloque)
    vp1, fp1, fn1, vn1, config_id_pidd = grafica_matriz_pidd(cur)
    linea = (f"  Config_ID: {config_id_pidd}  ->  VP={vp1} FP={fp1} FN={fn1} VN={vn1}  "
              f"(N total={vp1+fp1+fn1+vn1})")
    print(linea)
    lineas_reporte.append(linea)

    bloque = [separador("4. MATRIZ DE CONFUSIÓN — FRANKFURT (validación externa)")]
    for l in bloque:
        print(l)
    lineas_reporte.extend(bloque)
    vp2, fp2, fn2, vn2 = grafica_matriz_frankfurt(cur)
    linea = f"  VP={vp2} FP={fp2} FN={fn2} VN={vn2}  (N total={vp2+fp2+fn2+vn2})"
    print(linea)
    lineas_reporte.append(linea)

    bloque = [separador("5. RADAR — COMPARACIÓN DE ALGORITMOS (mejor configuración de cada uno)")]
    for l in bloque:
        print(l)
    lineas_reporte.extend(bloque)
    mejores_config = grafica_radar_algoritmos(cur)
    for algo, cfg in mejores_config.items():
        linea = f"    {algo}: {cfg}"
        print(linea)
        lineas_reporte.append(linea)

    bloque = [separador("6. RADAR — SVM: 4 CONDICIONES EXPERIMENTALES")]
    for l in bloque:
        print(l)
    lineas_reporte.extend(bloque)
    n_series_svm = grafica_radar_svm_condiciones(cur)
    linea = f"    {n_series_svm} condiciones graficadas"
    print(linea)
    lineas_reporte.append(linea)

    bloque = [separador("7. CURVAS ROC + PRECISION-RECALL — MEJOR CONFIGURACIÓN")]
    for l in bloque:
        print(l)
    lineas_reporte.extend(bloque)
    algo_roc, norm_roc, bal_roc, auc_cv, auc_ext = grafica_roc_pr(cur)
    linea = (f"    {algo_roc} + {norm_roc} + {bal_roc}\n"
              f"    AUC interna (media 10 folds) = {auc_cv:.4f}   "
              f"AUC externa (Frankfurt) = {auc_ext:.4f}")
    print(linea)
    lineas_reporte.append(linea)

    bloque = [separador("8. BARRAS — RANKING DE 20 CONFIGURACIONES POR RECALL")]
    for l in bloque:
        print(l)
    lineas_reporte.extend(bloque)
    n_ranking = grafica_ranking_configuraciones(cur)
    lineas_reporte.append(f"    {n_ranking} configuraciones graficadas")

    bloque = [separador("9. FOREST PLOT — COEFICIENTES DE LA REGRESIÓN BETA (Fase 7C)")]
    for l in bloque:
        print(l)
    lineas_reporte.extend(bloque)
    n_coefs = grafica_forest_regresion_beta(cur)
    lineas_reporte.append(f"    {n_coefs} coeficientes graficados (excluye Pseudo_R2_McFadden)")

    bloque = [separador("10. BOXPLOT — RECALL: CON SMOTE VS SIN BALANCEO")]
    for l in bloque:
        print(l)
    lineas_reporte.extend(bloque)
    n_smote, n_sin = grafica_boxplot_balanceo(cur)
    lineas_reporte.append(f"    Con SMOTE: n={n_smote}   Sin balanceo: n={n_sin}")

    cur.close()
    conn.close()

    bloque_fin = [
        separador("RESULTADO FINAL"),
        "  Fase 9 completada.",
        "",
        "  Salidas generadas en graficas/fase9_finales/:",
        "    heatmap_recall_algoritmo_normalizacion.png",
        "    boxplot_recall_por_algoritmo.png",
        "    matriz_confusion_pidd.png",
        "    matriz_confusion_frankfurt.png",
        "    radar_algoritmos_mejor_config.png",
        "    radar_svm_condiciones.png",
        "    roc_pr_mejor_modelo.png",
        "    ranking_configuraciones_recall.png",
        "    forest_regresion_beta.png",
        "    boxplot_recall_balanceo.png",
        "",
        "  Reporte    → resumenes/fase9_finales/reporte_fase9.txt",
        "",
        "  Puede confirmar 'Fase 9 confirmada, sigue'.",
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
