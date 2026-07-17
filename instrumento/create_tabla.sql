-- =============================================================================
-- create_tabla.sql
-- Tesis: Comparación de algoritmos de ML para predicción de diabetes tipo 2
-- Investigador: Fredy Edgardo Castellon Osorto
-- Universidad Nacional Autónoma de Honduras — Campus Choluteca
-- =============================================================================
-- Crea la base de datos "tesis_fre" y la tabla "registro_experimental".
-- Ejecutar en phpMyAdmin o desde la terminal MySQL antes de la Fase 4.
--
-- IMPORTANTE — este es el esquema INICIAL de registro_experimental (23
-- columnas), tal como se creó para la puesta en marcha de Fase 4. NO
-- refleja el esquema final completo:
--   - Las 5 columnas de calificación (Accuracy_Calificacion,
--     Precision_Calificacion, Recall_Calificacion, F1_Calificacion,
--     AUC_ROC_Calificacion) se agregan automáticamente al final de la
--     tabla vía ALTER TABLE, la primera vez que se instancia FRELogger
--     (instrumento/fre_logger.py) — migración no destructiva, ejecutar
--     este .sql una segunda vez no es necesario para obtenerlas.
--   - Las tablas resumen_configuracion, resultados_estadisticos,
--     regresion_beta y analisis_complementario NO están definidas en
--     este archivo — también las crea FRELogger / los scripts de
--     fase7*.py automáticamente (CREATE TABLE IF NOT EXISTS) la primera
--     vez que se necesitan.
-- Este .sql solo sirve para el arranque inicial de registro_experimental;
-- no hace falta tocarlo ni volver a ejecutarlo en el resto del proyecto.
-- =============================================================================

CREATE DATABASE IF NOT EXISTS tesis_fre
    CHARACTER SET utf8mb4
    COLLATE utf8mb4_unicode_ci;

USE tesis_fre;

DROP TABLE IF EXISTS registro_experimental;

CREATE TABLE registro_experimental (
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
    Observaciones    TEXT
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- Índices para consultas frecuentes
CREATE INDEX idx_config    ON registro_experimental (Config_ID);
CREATE INDEX idx_run       ON registro_experimental (Run_ID);
CREATE INDEX idx_algoritmo ON registro_experimental (Algoritmo);

SELECT 'Tabla registro_experimental creada correctamente.' AS resultado;
