# Comparacion de algoritmos de Machine Learning para prediccion de diabetes tipo 2

Proyecto de investigacion (tesis) de Ingenieria en Sistemas, UNAH Campus Choluteca, Honduras.

## Descripcion

Pipeline experimental en Python que compara algoritmos de aprendizaje supervisado para predecir diabetes tipo 2 con el dataset PIDD (Pima Indians Diabetes). Cada combinacion de algoritmo, normalizacion y balanceo de clases se evalua con validacion cruzada estratificada.

## Que incluye

**Pipeline sin fuga de datos:** la imputacion (mediana), la normalizacion y SMOTE se ajustan solo con los datos de entrenamiento de cada fold.

**Validacion cruzada estratificada** (StratifiedKFold) con semilla fija para que los resultados sean reproducibles.

**Experimentos con y sin SMOTE**, con varias normalizaciones, configurables en config.py.

**Metricas por fold:** accuracy, precision, recall, F1, AUC-ROC, matriz de confusion y tiempo de ejecucion.

**Registro automatico** de cada corrida en archivos (Word, CSV) y base de datos, y generacion de un Excel con los resultados.

**Interfaz de escritorio** con customtkinter para lanzar corridas manuales.

## Estructura

motor_experimento.py ejecuta el pipeline para cada combinacion. config.py define algoritmos, normalizaciones, balanceo y parametros. La carpeta fases/ tiene los scripts de cada fase (piloto, con SMOTE, sin SMOTE). interfaz_customtkinter.py es la interfaz grafica y generar_excel_resultados.py exporta los resultados a Excel. Las carpetas data, data_procesada, resultados, graficas y modelos guardan datos, salidas y modelos.

## Tecnologias

Python, scikit-learn, imbalanced-learn (SMOTE), pandas, customtkinter.

## Como ejecutarlo

Instalar dependencias con `pip install -r requirements.txt` y abrir la interfaz con `python interfaz_customtkinter.py`.

## Autor

Fredy Edgardo Castellon Osorto, Universidad Nacional Autonoma de Honduras (UNAH), Campus Choluteca.
