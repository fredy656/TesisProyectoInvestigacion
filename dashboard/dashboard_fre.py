# =============================================================================
# dashboard_fre.py — Visor FRE (Streamlit, solo lectura, conectado a MySQL)
# Tesis: Comparación de algoritmos de ML para predicción de diabetes tipo 2
# Investigador: Fredy Edgardo Castellon Osorto
# Universidad Nacional Autónoma de Honduras — Campus Choluteca
# =============================================================================
# Dos vistas:
#   1. Casos individuales — cada métrica con su calificación al lado.
#   2. Resumen por configuración — 20 configuraciones con promedio,
#      desviación estándar y calificación, ordenable por columna.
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


@st.cache_data(ttl=30, show_spinner="Consultando MySQL...")
def cargar_casos() -> pd.DataFrame:
    return _query_casos()


@st.cache_data(ttl=30, show_spinner="Consultando MySQL...")
def cargar_resumen() -> pd.DataFrame:
    return _query_resumen()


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
    "Vista", ["Casos individuales", "Resumen por configuración"])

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

else:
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
