# =============================================================================
# limpiar_piloto.py — Backup y limpieza de los datos de la prueba piloto
# Tesis: Comparación de algoritmos de ML para predicción de diabetes tipo 2
# Investigador: Fredy Edgardo Castellon Osorto
# Universidad Nacional Autónoma de Honduras — Campus Choluteca
# =============================================================================
# Los 10-12 casos con Run_ID='PILOTO' (fase4_piloto.py) solo validaron que
# el pipeline funciona — no deben mezclarse con los 200 casos reales de
# Fase 5/6, porque FRELogger.verificar_integridad() espera exactamente
# K_FOLDS filas por Config_ID real.
#
# Este script:
#   1. Respalda las filas Run_ID='PILOTO' de MySQL y del CSV.
#   2. Las elimina de MySQL y las remueve de fre_casos.csv.
#   3. Deja FRE_Piloto.docx intacto como evidencia del sanity check.
# Se ejecuta UNA sola vez, antes de Fase 5.
# =============================================================================

import os
import sys
import csv
import datetime
import mysql.connector

RUTA_BASE = os.path.dirname(os.path.abspath(__file__))
if RUTA_BASE not in sys.path:
    sys.path.insert(0, RUTA_BASE)
import config

RUTA_CSV           = os.path.join(RUTA_BASE, "resultados", "csv", "fre_casos.csv")
RUTA_BACKUP_DIR     = os.path.join(RUTA_BASE, "resumenes", "fase4_piloto")
RUTA_BACKUP_MYSQL  = os.path.join(RUTA_BACKUP_DIR, "piloto_backup_mysql.csv")
RUTA_BACKUP_CSV    = os.path.join(RUTA_BACKUP_DIR, "piloto_backup_csv.csv")
RUTA_REPORTE       = os.path.join(RUTA_BACKUP_DIR, "reporte_limpieza_piloto.txt")

os.makedirs(RUTA_BACKUP_DIR, exist_ok=True)


def separador(titulo=""):
    linea = "=" * 65
    return f"\n{linea}\n  {titulo}\n{linea}" if titulo else linea


def main():
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lineas_reporte = []

    encabezado = [
        "=" * 65,
        "  REPORTE — LIMPIEZA DE DATOS DEL PILOTO (previo a Fase 5)",
        "  Tesis: Comparación de algoritmos ML / Diabetes Tipo 2",
        "  Investigador: Fredy Edgardo Castellon Osorto",
        f"  Fecha y hora: {timestamp}",
        "=" * 65,
    ]
    for l in encabezado:
        print(l)
    lineas_reporte.extend(encabezado)

    # ------------------------------------------------------------------
    # 1. Backup + DELETE en MySQL
    # ------------------------------------------------------------------
    bloque = [separador("1. BACKUP Y LIMPIEZA EN MYSQL")]
    for l in bloque:
        print(l)
    lineas_reporte.extend(bloque)

    conn = mysql.connector.connect(**config.DB_CONFIG)
    cur = conn.cursor(dictionary=True)
    cur.execute("SELECT * FROM registro_experimental WHERE Run_ID='PILOTO'")
    filas_mysql = cur.fetchall()
    n_mysql = len(filas_mysql)

    if n_mysql > 0:
        campos = list(filas_mysql[0].keys())
        with open(RUTA_BACKUP_MYSQL, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=campos)
            writer.writeheader()
            writer.writerows(filas_mysql)
    linea = f"  [OK] Backup MySQL -> {RUTA_BACKUP_MYSQL} ({n_mysql} filas)"
    print(linea)
    lineas_reporte.append(linea)

    cur.execute("DELETE FROM registro_experimental WHERE Run_ID='PILOTO'")
    conn.commit()
    borradas = cur.rowcount
    linea = f"  [OK] DELETE ejecutado — {borradas} filas eliminadas de MySQL"
    print(linea)
    lineas_reporte.append(linea)

    cur.execute("SELECT COUNT(*) AS total FROM registro_experimental")
    restantes_mysql = cur.fetchone()["total"]
    linea = f"  [OK] Filas restantes en MySQL: {restantes_mysql}"
    print(linea)
    lineas_reporte.append(linea)

    cur.close()
    conn.close()

    # ------------------------------------------------------------------
    # 2. Backup + limpieza de fre_casos.csv
    # ------------------------------------------------------------------
    bloque = [separador("2. BACKUP Y LIMPIEZA DE fre_casos.csv")]
    for l in bloque:
        print(l)
    lineas_reporte.extend(bloque)

    with open(RUTA_CSV, "r", newline="", encoding="utf-8") as f:
        lector = csv.DictReader(f)
        campos_csv = lector.fieldnames
        todas_filas = list(lector)

    filas_piloto = [f for f in todas_filas if f["Run_ID"] == "PILOTO"]
    filas_restantes = [f for f in todas_filas if f["Run_ID"] != "PILOTO"]

    with open(RUTA_BACKUP_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=campos_csv)
        writer.writeheader()
        writer.writerows(filas_piloto)
    linea = f"  [OK] Backup CSV -> {RUTA_BACKUP_CSV} ({len(filas_piloto)} filas)"
    print(linea)
    lineas_reporte.append(linea)

    with open(RUTA_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=campos_csv)
        writer.writeheader()
        writer.writerows(filas_restantes)
    linea = (f"  [OK] fre_casos.csv reescrito sin filas PILOTO — "
             f"{len(filas_restantes)} filas restantes")
    print(linea)
    lineas_reporte.append(linea)

    # ------------------------------------------------------------------
    # 3. Ficha Word
    # ------------------------------------------------------------------
    bloque = [
        separador("3. FICHA WORD DEL PILOTO"),
        "  [OK] FRE_Piloto.docx se conserva intacto como evidencia del "
        "sanity check.",
        "       No se mezcla con las fichas de Fase 5/6.",
    ]
    for l in bloque:
        print(l)
    lineas_reporte.extend(bloque)

    # ------------------------------------------------------------------
    # Resultado final
    # ------------------------------------------------------------------
    bloque_fin = [
        separador("RESULTADO FINAL"),
        f"  MySQL: {borradas} filas PILOTO eliminadas, "
        f"{restantes_mysql} filas restantes.",
        f"  CSV:   {len(filas_piloto)} filas PILOTO respaldadas y removidas, "
        f"{len(filas_restantes)} filas restantes.",
        "",
        "  Backups disponibles en resumenes/fase4_piloto/:",
        "    - piloto_backup_mysql.csv",
        "    - piloto_backup_csv.csv",
        "",
        "  Base de datos y CSV listos para Fase 5 sin contaminación del piloto.",
        "  Puede confirmar 'Limpieza del piloto confirmada, sigue'.",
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
