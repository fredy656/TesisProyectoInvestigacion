# =============================================================================
# FASE 1 — Instalación de Dependencias
# Tesis: Comparación de algoritmos de ML para predicción de diabetes tipo 2
# Investigador: Fredy Edgardo Castellon Osorto
# Universidad Nacional Autónoma de Honduras — Campus Choluteca
# =============================================================================
# Este script verifica todas las librerías necesarias con versiones exactas
# compatibles con Python 3.13, y genera el archivo requirements.txt en la
# carpeta raíz del proyecto.
# =============================================================================

import subprocess
import sys
import os
import datetime

# ---------------------------------------------------------------------------
# Ruta raíz del proyecto
# ---------------------------------------------------------------------------
RUTA_BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUTA_REQUIREMENTS = os.path.join(RUTA_BASE, "requirements.txt")
RUTA_REPORTE = os.path.join(RUTA_BASE, "resumenes", "fase1_requirements", "reporte_requirements.txt")

# ---------------------------------------------------------------------------
# Librerías con versiones exactas (compatibles con Python 3.12)
# ---------------------------------------------------------------------------
LIBRERIAS = [
    "scikit-learn==1.8.0",
    "imbalanced-learn==0.14.1",
    "xgboost==3.2.0",
    "lightgbm==4.6.0",
    "pandas==3.0.3",
    "numpy==2.4.6",
    "joblib==1.5.3",
    "streamlit==1.58.0",
    "scipy==1.17.1",
    "mysql-connector-python==9.7.0",
    "python-docx==1.2.0",
    "matplotlib",
    "seaborn",
]


def separador(titulo=""):
    linea = "=" * 65
    if titulo:
        return f"\n{linea}\n  {titulo}\n{linea}"
    return linea


def instalar_libreria(paquete):
    """Instala un paquete usando pip y retorna (ok, salida)."""
    resultado = subprocess.run(
        [sys.executable, "-m", "pip", "install", paquete, "--quiet"],
        capture_output=True,
        text=True
    )
    ok = resultado.returncode == 0
    return ok, resultado.stdout + resultado.stderr


def verificar_importacion(nombre_import):
    """Verifica que el módulo se puede importar después de instalar."""
    try:
        __import__(nombre_import)
        return True
    except ImportError:
        return False


# Mapa de nombre pip → nombre de import para verificación
MAPA_IMPORTS = {
    "scikit-learn":           "sklearn",
    "imbalanced-learn":       "imblearn",
    "xgboost":                "xgboost",
    "lightgbm":               "lightgbm",
    "pandas":                 "pandas",
    "numpy":                  "numpy",
    "joblib":                 "joblib",
    "streamlit":              "streamlit",
    "scipy":                  "scipy",
    "mysql-connector-python": "mysql.connector",
    "python-docx":            "docx",
    "matplotlib":             "matplotlib.pyplot",
    "seaborn":                "seaborn",
}


def main():
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    print("=" * 65)
    print("  FASE 1 — INSTALACIÓN DE DEPENDENCIAS")
    print(f"  Fecha y hora: {timestamp}")
    print(f"  Python: {sys.version}")
    print("=" * 65)
    print(f"\n  Se instalarán {len(LIBRERIAS)} paquetes.")
    print("  Esto puede tardar varios minutos según tu conexión.\n")

    resultados = []
    errores = []

    for paquete in LIBRERIAS:
        import re as _re
        nombre_base = _re.split(r'[=><!\s]', paquete)[0]
        nombre_import = MAPA_IMPORTS.get(nombre_base, nombre_base)
        version = paquete.split("==")[1] if "==" in paquete else "latest"

        print(f"  Instalando {nombre_base} {version}...", end=" ", flush=True)
        ok_install, salida = instalar_libreria(paquete)

        if ok_install:
            ok_import = verificar_importacion(nombre_import)
            if ok_import:
                print("OK")
                resultados.append((True, paquete, "Instalado e importado correctamente"))
            else:
                print("ADVERTENCIA (instalado pero import falló)")
                resultados.append((False, paquete, "Instalado pero no se pudo importar"))
                errores.append(paquete)
        else:
            print("ERROR")
            resultados.append((False, paquete, salida.strip()[:200]))
            errores.append(paquete)

    # ------------------------------------------------------------------
    # Generar requirements.txt
    # ------------------------------------------------------------------
    print(separador("GENERANDO requirements.txt"))
    try:
        contenido_req = [
            "# requirements.txt — Tesis ML Diabetes",
            "# Investigador: Fredy Edgardo Castellon Osorto",
            f"# Generado: {timestamp}",
            "# Python: 3.13.x",
            "",
        ]
        contenido_req.extend(LIBRERIAS)
        with open(RUTA_REQUIREMENTS, "w", encoding="utf-8") as f:
            f.write("\n".join(contenido_req))
        print(f"  [OK] requirements.txt generado en: {RUTA_REQUIREMENTS}")
    except Exception as e:
        print(f"  [ERROR] No se pudo generar requirements.txt: {e}")

    # ------------------------------------------------------------------
    # Resumen final
    # ------------------------------------------------------------------
    print(separador("RESUMEN FINAL"))
    ok_total = sum(1 for ok, _, _ in resultados if ok)
    for ok, paquete, msg in resultados:
        estado = "OK   " if ok else "ERROR"
        print(f"  [{estado}] {paquete}")

    print()
    if not errores:
        print("  TODAS LAS LIBRERÍAS INSTALADAS CORRECTAMENTE.")
        print("  Puede confirmar 'Fase 1 confirmada, sigue'.")
    else:
        print(f"  ATENCIÓN: {len(errores)} paquete(s) con error:")
        for e in errores:
            print(f"    pip install {e}")
        print("\n  Ejecute los comandos anteriores manualmente y vuelva a correr")
        print("  este script para confirmar que todo quedó instalado.")
    print("=" * 65)

    # ------------------------------------------------------------------
    # Guardar reporte en resumenes/fase1_requirements/
    # ------------------------------------------------------------------
    try:
        os.makedirs(os.path.dirname(RUTA_REPORTE), exist_ok=True)
        lineas = [
            "=" * 65,
            "  REPORTE FASE 1 — INSTALACIÓN DE DEPENDENCIAS",
            "  Tesis: Comparación de algoritmos ML / Diabetes Tipo 2",
            f"  Investigador: Fredy Edgardo Castellon Osorto",
            f"  Fecha y hora: {timestamp}",
            f"  Python: {sys.version.split()[0]}",
            "=" * 65,
            "",
        ]
        for ok, paquete, _ in resultados:
            estado = "OK   " if ok else "ERROR"
            lineas.append(f"  [{estado}] {paquete}")
        lineas.append("")
        if not errores:
            lineas.append("  RESULTADO: TODAS LAS LIBRERIAS INSTALADAS CORRECTAMENTE.")
        else:
            lineas.append(f"  RESULTADO: {len(errores)} paquete(s) con error.")
        lineas.append("=" * 65)
        with open(RUTA_REPORTE, "w", encoding="utf-8") as f:
            f.write("\n".join(lineas))
        print(f"\n  Reporte guardado en: {RUTA_REPORTE}")
    except Exception as e:
        print(f"\n  [ADVERTENCIA] No se pudo guardar el reporte: {e}")


if __name__ == "__main__":
    main()
