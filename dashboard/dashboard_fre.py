# =============================================================================
# dashboard_fre.py — Visor FRE (Streamlit, solo lectura, conectado a MySQL)
# Tesis: Comparación de algoritmos de ML para predicción de diabetes tipo 2
# Investigador: Fredy Edgardo Castellon Osorto
# Universidad Nacional Autónoma de Honduras — Campus Choluteca
# =============================================================================
# Tres vistas:
#   1. Casos individuales — cada métrica con su calificación al lado.
#   2. Resumen por configuración — 20 configuraciones con promedio,
#      desviación estándar y calificación, ordenable por columna.
#   3. Resultados y Análisis (Capítulo IV) — replica las 5 secciones del
#      Capítulo IV de la tesis (descriptivo, supuestos, inferencial,
#      validación externa, veredicto de hipótesis), combinando las
#      tablas de MySQL (resultados_estadisticos, analisis_complementario,
#      regresion_beta) con las gráficas ya generadas en graficas/ y una
#      explicación de cada hallazgo. Solo lectura, no genera ni modifica
#      nada -- reutiliza lo que las Fases 7/7B/7C/7D/8/9 ya produjeron.
#
# Lanzar con: py -3.13 -m streamlit run dashboard/dashboard_fre.py
# =============================================================================

import os
import sys

import pandas as pd
import mysql.connector
import streamlit as st

RUTA_BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if RUTA_BASE not in sys.path:
    sys.path.insert(0, RUTA_BASE)
sys.path.insert(0, os.path.join(RUTA_BASE, "instrumento"))

import config
from fre_logger import DICCIONARIO_FRE

st.set_page_config(page_title="Visor FRE — Tesis ML Diabetes", layout="wide")


# ---------------------------------------------------------------------------
# Carga de datos (solo lectura)
# ---------------------------------------------------------------------------

def _query_casos() -> pd.DataFrame:
    conn = mysql.connector.connect(**config.DB_CONFIG)
    df = pd.read_sql(
        "SELECT * FROM registro_experimental ORDER BY Caso_ID DESC", conn)
    conn.close()
    return df


def _query_resumen() -> pd.DataFrame:
    conn = mysql.connector.connect(**config.DB_CONFIG)
    df = pd.read_sql(
        "SELECT * FROM resumen_configuracion ORDER BY Config_ID", conn)
    conn.close()
    return df


def _query_estadisticos() -> pd.DataFrame:
    conn = mysql.connector.connect(**config.DB_CONFIG)
    df = pd.read_sql(
        "SELECT * FROM resultados_estadisticos ORDER BY ID", conn)
    conn.close()
    return df


def _query_complementario() -> pd.DataFrame:
    conn = mysql.connector.connect(**config.DB_CONFIG)
    df = pd.read_sql(
        "SELECT * FROM analisis_complementario ORDER BY ID", conn)
    conn.close()
    return df


def _query_regresion_beta() -> pd.DataFrame:
    conn = mysql.connector.connect(**config.DB_CONFIG)
    df = pd.read_sql("SELECT * FROM regresion_beta ORDER BY ID", conn)
    conn.close()
    return df


def _query_externa() -> pd.DataFrame:
    conn = mysql.connector.connect(**config.DB_CONFIG)
    df = pd.read_sql(
        "SELECT * FROM registro_experimental WHERE Run_ID='FASE8'", conn)
    conn.close()
    return df


@st.cache_data(ttl=30, show_spinner="Consultando MySQL...")
def cargar_casos() -> pd.DataFrame:
    return _query_casos()


@st.cache_data(ttl=30, show_spinner="Consultando MySQL...")
def cargar_resumen() -> pd.DataFrame:
    return _query_resumen()


@st.cache_data(ttl=30, show_spinner="Consultando MySQL...")
def cargar_estadisticos() -> pd.DataFrame:
    return _query_estadisticos()


@st.cache_data(ttl=30, show_spinner="Consultando MySQL...")
def cargar_complementario() -> pd.DataFrame:
    return _query_complementario()


@st.cache_data(ttl=30, show_spinner="Consultando MySQL...")
def cargar_regresion_beta() -> pd.DataFrame:
    return _query_regresion_beta()


@st.cache_data(ttl=30, show_spinner="Consultando MySQL...")
def cargar_externa() -> pd.DataFrame:
    return _query_externa()


# ---------------------------------------------------------------------------
# Rutas de las gráficas ya generadas (Fases 7, 9 y 7D) -- solo se leen,
# nunca se regeneran desde el dashboard.
# ---------------------------------------------------------------------------
_G7 = os.path.join(config.RUTA_GRAFICAS, "fase7_estadistico")
_G9 = os.path.join(config.RUTA_GRAFICAS, "fase9_finales")
_G7D = os.path.join(config.RUTA_GRAFICAS, "fase7d_analisis_complementario")

IMG_HEATMAP = os.path.join(_G9, "heatmap_recall_algoritmo_normalizacion.png")
IMG_RANKING = os.path.join(_G9, "ranking_configuraciones_recall.png")
IMG_HIST_NORMALIDAD = os.path.join(_G7D, "histograma_normalidad_recall.png")
IMG_BOXPLOT_KW = os.path.join(_G7, "g1_boxplot_recall_4analisis.png")
IMG_EFECTO_KW = os.path.join(_G7, "g2_tamano_efecto_comparativo.png")
IMG_KENDALL = os.path.join(_G7D, "kendall_w_por_combinacion.png")
IMG_BOX_BALANCEO = os.path.join(_G9, "boxplot_recall_balanceo.png")
IMG_FOREST_BETA = os.path.join(_G9, "forest_regresion_beta.png")
IMG_MATRIZ_PIDD = os.path.join(_G9, "matriz_confusion_pidd.png")
IMG_MATRIZ_FRANKFURT = os.path.join(_G9, "matriz_confusion_frankfurt.png")
IMG_ROC_PR = os.path.join(_G9, "roc_pr_mejor_modelo.png")
IMG_DELTA = os.path.join(_G7D, "delta_generalizacion.png")
IMG_RADAR_ALGOS = os.path.join(_G9, "radar_algoritmos_mejor_config.png")
IMG_RADAR_SVM = os.path.join(_G9, "radar_svm_condiciones.png")
IMG_BOXPLOT_ALGO = os.path.join(_G9, "boxplot_recall_por_algoritmo.png")


def mostrar_imagen(ruta, caption=None):
    """Muestra una imagen ya generada si existe; si no, un aviso discreto
    (evita que el dashboard se rompa si alguna gráfica no se ha corrido)."""
    if os.path.exists(ruta):
        st.image(ruta, caption=caption, use_container_width=True)
    else:
        st.info(f"Gráfica no encontrada todavía: {os.path.basename(ruta)} "
                "(corré la fase correspondiente para generarla).")


# ---------------------------------------------------------------------------
# Encabezado
# ---------------------------------------------------------------------------

st.title("🧪 Visor FRE — Tesis ML Diabetes Tipo 2")
st.caption(
    "Comparación de algoritmos de ML para predicción de diabetes tipo 2 — "
    "UNAH Campus Choluteca. Conectado a MySQL en tiempo real, solo lectura.")

with st.expander("📖 Diccionario de datos del instrumento FRE"):
    for campo, definicion in DICCIONARIO_FRE.items():
        st.markdown(f"**{campo}** — {definicion}")

if st.sidebar.button("🔄 Actualizar datos"):
    st.cache_data.clear()

vista = st.sidebar.radio(
    "Vista", ["Casos individuales", "Resumen por configuración",
              "Resultados y Análisis (Capítulo IV)"])

# ---------------------------------------------------------------------------
# Vista 1 — Casos individuales
# ---------------------------------------------------------------------------

if vista == "Casos individuales":
    df = cargar_casos()

    if df.empty:
        st.info("Todavía no hay casos registrados en MySQL.")
        st.stop()

    st.subheader(f"Casos individuales ({len(df)} registrados)")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        run_sel = st.selectbox("Run_ID", ["Todos"] + sorted(df["Run_ID"].dropna().unique().tolist()))
    with col2:
        algo_sel = st.selectbox("Algoritmo", ["Todos"] + sorted(df["Algoritmo"].dropna().unique().tolist()))
    with col3:
        norm_sel = st.selectbox("Normalización", ["Todos"] + sorted(df["Normalizacion"].dropna().unique().tolist()))
    with col4:
        bal_sel = st.selectbox("Balanceo", ["Todos"] + sorted(df["Balanceo"].dropna().unique().tolist()))

    df_filtrado = df.copy()
    if run_sel != "Todos":
        df_filtrado = df_filtrado[df_filtrado["Run_ID"] == run_sel]
    if algo_sel != "Todos":
        df_filtrado = df_filtrado[df_filtrado["Algoritmo"] == algo_sel]
    if norm_sel != "Todos":
        df_filtrado = df_filtrado[df_filtrado["Normalizacion"] == norm_sel]
    if bal_sel != "Todos":
        df_filtrado = df_filtrado[df_filtrado["Balanceo"] == bal_sel]

    columnas_mostrar = [
        "Caso_ID", "Run_ID", "Config_ID", "Algoritmo", "Normalizacion",
        "Balanceo", "Fold", "K_Folds",
        "VP", "FP", "FN", "VN",
        "Accuracy", "Accuracy_Calificacion",
        "Precision_val", "Precision_Calificacion",
        "Recall", "Recall_Calificacion",
        "F1", "F1_Calificacion",
        "AUC_ROC", "AUC_ROC_Calificacion",
        "Tiempo_seg", "Fecha_registro",
    ]
    columnas_presentes = [c for c in columnas_mostrar if c in df_filtrado.columns]

    st.caption(f"{len(df_filtrado)} caso(s) con los filtros actuales. "
               "Haz clic en el encabezado de una columna para ordenar.")
    st.dataframe(df_filtrado[columnas_presentes], use_container_width=True,
                 hide_index=True)

# ---------------------------------------------------------------------------
# Vista 2 — Resumen por configuración
# ---------------------------------------------------------------------------

elif vista == "Resumen por configuración":
    df = cargar_resumen()

    if df.empty:
        st.info("Todavía no hay ninguna configuración con los 10 folds "
                "completados (la tabla resumen_configuracion se llena al "
                "cerrar cada configuración).")
        st.stop()

    st.subheader(f"Resumen por configuración ({len(df)} / 20 configuraciones)")
    st.caption("Ordenable por columna — haz clic en el encabezado.")

    columnas_mostrar = [
        "Config_ID", "Algoritmo", "Normalizacion", "Balanceo",
        "Recall_Promedio", "Recall_DesvEst", "Recall_Calificacion",
        "Accuracy_Promedio", "Accuracy_DesvEst", "Accuracy_Calificacion",
        "F1_Promedio", "F1_DesvEst", "F1_Calificacion",
        "AUC_ROC_Promedio", "AUC_ROC_DesvEst", "AUC_ROC_Calificacion",
        "Ultima_Actualizacion",
    ]
    columnas_presentes = [c for c in columnas_mostrar if c in df.columns]

    st.dataframe(df[columnas_presentes], use_container_width=True,
                 hide_index=True)

# ---------------------------------------------------------------------------
# Vista 3 — Resultados y Análisis (Capítulo IV)
# ---------------------------------------------------------------------------

else:
    st.subheader("Resultados y Análisis — Capítulo IV")
    st.caption(
        "Replica las 5 secciones del Capítulo IV de la tesis, con las tablas "
        "de MySQL y las gráficas ya generadas por las Fases 7, 7B, 7C, 7D, "
        "8 y 9. Vista de solo lectura — no ejecuta ni modifica nada.")

    df_resumen = cargar_resumen()
    df_estad = cargar_estadisticos()
    df_compl = cargar_complementario()
    df_beta = cargar_regresion_beta()
    df_ext = cargar_externa()

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "4.2 Descriptivo", "4.3 Supuestos", "4.4 Inferencial",
        "4.5 Validación externa", "4.6 Veredicto de hipótesis",
    ])

    # -- 4.2 Análisis descriptivo -------------------------------------
    with tab1:
        st.markdown("#### Estadísticos descriptivos globales (n=200)")
        if not df_compl.empty:
            desc = df_compl[df_compl["Prueba"] == "Descriptivo global"][
                ["Grupo_A", "Interpretacion"]
            ].rename(columns={"Grupo_A": "Métrica", "Interpretacion": "Estadísticos"})
            st.dataframe(desc, use_container_width=True, hide_index=True)
        st.markdown(
            "El Recall (métrica principal) tiene una media de 0.6469 "
            "(desempeño entre pobre y aceptable), con una dispersión amplia "
            "(0.4074 a 0.9630) que anticipa diferencias apreciables entre "
            "configuraciones. El ROC-AUC promedio (0.8205) se ubica en "
            "discriminación excelente, es decir: incluso las configuraciones "
            "de menor Recall conservan buena capacidad de distinguir "
            "pacientes diabéticos de no diabéticos.")

        st.markdown("#### Ranking de las 20 configuraciones por Recall")
        if not df_resumen.empty:
            ranking = df_resumen.sort_values("Recall_Promedio", ascending=False)[
                ["Config_ID", "Algoritmo", "Normalizacion", "Balanceo",
                 "Recall_Promedio", "Recall_Calificacion"]
            ]
            st.dataframe(ranking, use_container_width=True, hide_index=True)
        col_a, col_b = st.columns(2)
        with col_a:
            mostrar_imagen(IMG_HEATMAP, "Heatmap de Recall por algoritmo y normalización")
        with col_b:
            mostrar_imagen(IMG_RANKING, "Ranking de las 20 configuraciones")
        st.markdown(
            "**Configuración ganadora: SVM + MinMax Scaling + SMOTE "
            "intra-fold (Recall=0.7650).** Patrón clave: las 10 primeras "
            "posiciones del ranking corresponden, sin excepción, a "
            "configuraciones con SMOTE activo — el balanceo de clases "
            "domina el ranking más que el algoritmo elegido.")

    # -- 4.3 Verificación de supuestos ---------------------------------
    with tab2:
        st.markdown("#### Shapiro-Wilk (normalidad por grupo, 20 pruebas)")
        if not df_estad.empty:
            shapiro = df_estad[df_estad["Prueba"] == "Shapiro-Wilk"][
                ["Normalizacion", "Balanceo", "Grupo_A", "Estadistico",
                 "P_valor", "Significativo"]
            ].rename(columns={"Grupo_A": "Algoritmo"})
            st.dataframe(shapiro, use_container_width=True, hide_index=True)
        st.markdown(
            "De las 20 pruebas, 18 no rechazan normalidad; solo Random "
            "Forest y Regresión Logística (ambos en MinMax + Sin balanceo) "
            "sí la rechazan. Esta evidencia mixta, sumada al tamaño de "
            "muestra pequeño por grupo (n=10), sustenta usar pruebas no "
            "paramétricas.")

        st.markdown("#### Kolmogorov-Smirnov con Lilliefors (normalidad global, n=200)")
        if not df_compl.empty:
            ks = df_compl[df_compl["Prueba"] == "Kolmogorov-Smirnov (Lilliefors)"][
                ["Grupo_A", "Estadistico", "P_valor", "Significativo", "Interpretacion"]
            ]
            st.dataframe(ks, use_container_width=True, hide_index=True)
        mostrar_imagen(IMG_HIST_NORMALIDAD)
        st.markdown(
            "Se rechaza la normalidad de la mezcla global (D=0.1128, "
            "p=0.001) — resultado esperado al combinar 5 distribuciones con "
            "medias distintas. **No contradice ni reemplaza los 20 "
            "Shapiro-Wilk por grupo de arriba**, evalúa una pregunta "
            "distinta (la mezcla completa, no cada grupo por separado).")

        st.markdown("#### Levene (homogeneidad de varianzas, 5 algoritmos)")
        if not df_compl.empty:
            levene = df_compl[df_compl["Prueba"] == "Levene"][
                ["Grupo_A", "Estadistico", "P_valor", "Significativo"]
            ].rename(columns={"Grupo_A": "Combinación"})
            st.dataframe(levene, use_container_width=True, hide_index=True)
        st.markdown(
            "En las 4 combinaciones no se rechaza homogeneidad de varianzas "
            "(p > 0.05) — ningún algoritmo es más inestable que los demás "
            "entre folds.")

    # -- 4.4 Análisis inferencial ---------------------------------------
    with tab3:
        st.markdown("#### Kruskal-Wallis (análisis exploratorio secundario)")
        if not df_estad.empty:
            kw = df_estad[df_estad["Prueba"] == "Kruskal-Wallis"][
                ["Normalizacion", "Balanceo", "Estadistico", "P_valor", "Significativo"]
            ]
            st.dataframe(kw, use_container_width=True, hide_index=True)
        col_a, col_b = st.columns(2)
        with col_a:
            mostrar_imagen(IMG_BOXPLOT_KW, "Distribución de Recall por algoritmo (4 análisis)")
        with col_b:
            mostrar_imagen(IMG_EFECTO_KW, "Tamaño de efecto (ε²) comparado")
        st.markdown(
            "Significativo únicamente en MinMax + Sin balanceo (H=11.5030, "
            "p=0.0215), pero ese valor no sobrevive la corrección de "
            "Bonferroni de la prueba principal — se reporta solo como "
            "indicio exploratorio.")

        st.markdown("#### Friedman + Kendall's W (contraste principal, folds pareados)")
        if not df_estad.empty:
            cols_fried = ["Normalizacion", "Balanceo", "Estadistico", "P_valor",
                          "Significativo", "Significativo_Bonferroni"]
            cols_fried = [c for c in cols_fried if c in df_estad.columns]
            fried = df_estad[df_estad["Prueba"] == "Friedman"][cols_fried].rename(
                columns={"Significativo": "Significativo (nominal α=0.05)",
                         "Significativo_Bonferroni": "Significativo (formal, Bonferroni α=0.0125)"})
            st.dataframe(fried, use_container_width=True, hide_index=True)
            st.caption(
                "**Significativo (nominal)** = criterio sin ajustar (α=0.05). "
                "**Significativo (formal, Bonferroni)** = criterio corregido "
                "(α=0.0125) que determina el veredicto Hi/H0 real — es la "
                "columna que importa para la conclusión de la tesis.")
        if not df_compl.empty:
            kendall = df_compl[df_compl["Prueba"] == "Kendall's W"][
                ["Grupo_A", "Estadistico", "Interpretacion"]
            ].rename(columns={"Grupo_A": "Combinación", "Estadistico": "Kendall's W"})
            st.dataframe(kendall, use_container_width=True, hide_index=True)
        mostrar_imagen(IMG_KENDALL)
        st.markdown(
            "Friedman fue significativo (p<0.05 sin corregir) en las 4 "
            "combinaciones, con efecto moderado y consistente (Kendall's W "
            "0.26–0.29) — pero **ninguno sobrevive la corrección de "
            "Bonferroni (α ajustado=0.0125)**. No se rechaza H0 bajo el "
            "criterio formal, aunque el patrón nominal sugiere una "
            "tendencia real que el tamaño muestral (n=10 folds) no tuvo "
            "potencia suficiente para confirmar.")

        if not df_estad.empty:
            nemenyi = df_estad[
                (df_estad["Prueba"] == "Nemenyi") & (df_estad["Significativo"] == "Sí")
            ][["Normalizacion", "Balanceo", "Grupo_A", "Grupo_B", "P_valor"]]
            if not nemenyi.empty:
                st.markdown("**Pares significativos (Nemenyi post hoc):**")
                st.dataframe(nemenyi, use_container_width=True, hide_index=True)

        st.markdown("#### Normalización vs. Balanceo (Fase 7B)")
        if not df_compl.empty:
            wilcoxon = df_compl[df_compl["Prueba"] == "Wilcoxon signed-rank"][
                ["Grupo_A", "Grupo_B", "Estadistico", "P_valor", "Significativo"]
            ]
            mannwhit = df_compl[df_compl["Prueba"] == "Mann-Whitney U"][
                ["Grupo_A", "Grupo_B", "Estadistico", "P_valor", "Significativo"]
            ]
        else:
            wilcoxon = mannwhit = pd.DataFrame()
        # Fase 7B también guarda algunas filas en resultados_estadisticos
        if not df_estad.empty:
            wilcoxon_7b = df_estad[df_estad["Prueba"] == "Wilcoxon signed-rank"][
                ["Grupo_A", "Grupo_B", "Estadistico", "P_valor", "Significativo"]
            ]
            mannwhit_7b = df_estad[
                (df_estad["Prueba"] == "Mann-Whitney U") & (df_estad["Fase"] == "7B")
            ][["Grupo_A", "Grupo_B", "Estadistico", "P_valor", "Significativo"]]
            wilcoxon = pd.concat([wilcoxon, wilcoxon_7b]).drop_duplicates()
            mannwhit = pd.concat([mannwhit, mannwhit_7b]).drop_duplicates()
        st.markdown("**Normalización (pareado por fold — Wilcoxon signed-rank):**")
        st.dataframe(wilcoxon, use_container_width=True, hide_index=True)
        st.markdown("**Balanceo (independiente — Mann-Whitney U):**")
        st.dataframe(mannwhit, use_container_width=True, hide_index=True)
        mostrar_imagen(IMG_BOX_BALANCEO)
        st.markdown(
            "La normalización **no** produjo diferencias significativas "
            "(Wilcoxon W=347.00, p=0.9457). El balanceo con SMOTE **sí** "
            "tuvo un efecto grande y muy significativo (Mann-Whitney "
            "U=7753.00, p<0.000001, r=-0.5506) — el hallazgo con mayor peso "
            "estadístico del estudio.")

        st.markdown("#### Regresión Beta: modelo conjunto con interacciones (Fase 7C)")
        if not df_beta.empty:
            beta = df_beta[df_beta["Variable"] != "Pseudo_R2_McFadden"]
            st.dataframe(beta, use_container_width=True, hide_index=True)
            pseudo_r2 = df_beta[df_beta["Variable"] == "Pseudo_R2_McFadden"]
            if not pseudo_r2.empty:
                st.metric("Pseudo R² (McFadden)",
                          f"{float(pseudo_r2.iloc[0]['Coeficiente']):.4f}")
        mostrar_imagen(IMG_FOREST_BETA)
        st.markdown(
            "Los términos de interacción Algoritmo × Sin balanceo son "
            "significativos para Random Forest, XGBoost y LightGBM (todos "
            "con coeficiente positivo) — los métodos de ensamble son "
            "**menos sensibles** a la falta de SMOTE que Regresión "
            "Logística y SVM. El efecto del balanceo **no es homogéneo** "
            "entre algoritmos.")

    # -- 4.5 Validación externa -------------------------------------------
    with tab4:
        st.markdown("#### Resultados sobre el Frankfurt Hospital Diabetes Dataset")
        if not df_ext.empty:
            cols_ext = ["Algoritmo", "Normalizacion", "Balanceo", "Accuracy",
                        "Accuracy_Calificacion", "Precision_val",
                        "Precision_Calificacion", "Recall",
                        "Recall_Calificacion", "F1", "F1_Calificacion",
                        "AUC_ROC", "AUC_ROC_Calificacion"]
            cols_presentes = [c for c in cols_ext if c in df_ext.columns]
            st.dataframe(df_ext[cols_presentes], use_container_width=True, hide_index=True)
        col_a, col_b = st.columns(2)
        with col_a:
            mostrar_imagen(IMG_MATRIZ_PIDD, "Matriz de confusión — PIDD (interna)")
        with col_b:
            mostrar_imagen(IMG_MATRIZ_FRANKFURT, "Matriz de confusión — Frankfurt (externa)")
        mostrar_imagen(IMG_ROC_PR)
        st.markdown(
            "Modelo ganador (SVM + MinMax + SMOTE) evaluado en Frankfurt "
            "(2,000 casos) **sin reentrenar**: Recall=0.8450 (excelente), "
            "AUC-ROC=0.8811 (discriminación excelente). La curva "
            "Precisión-Recall evidencia el trade-off esperado: al priorizar "
            "un Recall alto, la precisión baja a 0.6690 (pobre).")

        st.markdown("#### Δ de generalización")
        if not df_compl.empty:
            delta_row = df_compl[df_compl["Prueba"] == "Delta de generalizacion"][
                ["Grupo_A", "Grupo_B", "Estadistico", "Interpretacion"]
            ]
            st.dataframe(delta_row, use_container_width=True, hide_index=True)
        mostrar_imagen(IMG_DELTA)
        st.markdown(
            "**Δ = +0.0801** (Recall externo 0.8450 − interno 0.7650), IC "
            "95% bootstrap = [0.8173, 0.8713]. El signo positivo y el IC "
            "(que no baja del Recall interno) indican que el modelo "
            "**generalizó bien, sin señales de sobreajuste** al aplicarse "
            "sobre una población clínica distinta a la de entrenamiento.")

        col_a, col_b = st.columns(2)
        with col_a:
            mostrar_imagen(IMG_RADAR_ALGOS, "Comparación de algoritmos (mejor config. c/u)")
        with col_b:
            mostrar_imagen(IMG_RADAR_SVM, "SVM bajo las 4 condiciones experimentales")
        mostrar_imagen(IMG_BOXPLOT_ALGO, "Distribución de Recall por algoritmo (200 casos)")

    # -- 4.6 Veredicto de hipótesis ---------------------------------------
    with tab5:
        st.markdown("#### Hi / H0 — hipótesis principal (diferencia entre algoritmos)")
        st.warning(
            "**No se rechaza H0** bajo el criterio corregido (Bonferroni, "
            "α ajustado=0.0125): la prueba de Friedman fue significativa "
            "de forma nominal (sin corregir) en las 4 combinaciones "
            "(p entre 0.0216 y 0.0335), con efecto moderado y consistente "
            "(Kendall's W 0.26–0.29), pero ninguno sobrevive el umbral "
            "corregido. Se interpreta como una **tendencia exploratoria**, "
            "no como evidencia estadística confirmada — limitación de "
            "potencia por el tamaño muestral (n=10 folds por combinación), "
            "no ausencia de efecto.")

        st.markdown("#### Hi2 / H0₂ — hipótesis de generalización externa")
        st.success(
            "**Se acepta Hi2**: el modelo con mejor desempeño en el PIDD "
            "(SVM + MinMax Scaling + SMOTE intra-fold) mantiene —de hecho, "
            "supera— su capacidad predictiva en el Frankfurt Hospital "
            "Diabetes Dataset sin reentrenamiento (Δ=+0.0801, IC 95% "
            "bootstrap=[0.8173, 0.8713], que no incluye valores por debajo "
            "del Recall interno).")

        st.caption(
            "Fuente: Capítulo IV de TESIS_FredyCastellon_Final.docx, "
            "apartados 4.6.1 y 4.6.2.")
