# =============================================================================
# interfaz_customtkinter.py — Panel de configuración y lanzamiento de corridas
# (versión CustomTkinter — esquinas redondeadas, compacto)
# Tesis: Comparación de algoritmos de ML para predicción de diabetes tipo 2
# Investigador: Fredy Edgardo Castellon Osorto
# Universidad Nacional Autónoma de Honduras — Campus Choluteca
# =============================================================================
# Misma lógica que interfaz_tkinter.py (config.py + motor_experimento.py),
# solo cambia la capa visual. Se mantienen ambas versiones para que el
# investigador elija cuál usar; ninguna duplica la lógica del experimento.
# =============================================================================

import os
import sys
import queue
import threading
import tkinter as tk
import customtkinter as ctk

RUTA_BASE = os.path.dirname(os.path.abspath(__file__))
if RUTA_BASE not in sys.path:
    sys.path.insert(0, RUTA_BASE)

import config
from motor_experimento import ejecutar_experimento

# ---------------------------------------------------------------------------
# Paleta — misma identidad visual que las fichas Word y las gráficas EDA
# ---------------------------------------------------------------------------
COLOR_HEADER_BG   = "#1F3864"
COLOR_HEADER_FG   = "#FFFFFF"
COLOR_HEADER_SUB  = "#C9D6EC"
COLOR_BG          = "#EEF1F5"
COLOR_CARD_BG     = "#FFFFFF"
COLOR_CARD_BORDER = "#D7DCE3"
COLOR_TEXT        = "#1F2937"
COLOR_MUTED       = "#6B7280"
COLOR_SUMMARY_BG  = "#E9EEF7"
COLOR_SUMMARY_FG  = "#1F3864"
COLOR_PRIMARY     = "#1F3864"
COLOR_PRIMARY_HOV = "#274a82"
COLOR_ACCENT      = "#4C72B0"

CHIP_SEL_BG       = "#E9EEF7"
CHIP_SEL_FG       = "#1F3864"
CHIP_SEL_BORDER   = "#1F3864"
CHIP_UNSEL_BG     = "#FAFBFC"
CHIP_UNSEL_FG     = "#6B7280"
CHIP_UNSEL_BORDER = "#D7DCE3"

COLOR_CONSOLE_BG  = "#1A202C"
COLOR_CONSOLE_FG  = "#D7E3FC"
COLOR_CONSOLE_OK  = "#8BD17C"
COLOR_CONSOLE_ERR = "#F28B82"
COLOR_CONSOLE_CMB = "#9FB8E8"
COLOR_CONSOLE_MUT = "#6B7A93"

ICONOS_ALGORITMO = {
    "Regresión Logística": "Σ",
    "SVM": "◈",
    "Random Forest": "🌲",
    "XGBoost": "⚡",
    "LightGBM": "🚀",
}

ctk.set_appearance_mode("light")
ctk.set_default_color_theme("blue")


class InterfazExperimento(ctk.CTk):

    def __init__(self):
        super().__init__()
        self.title("Panel de Corridas — Tesis ML Diabetes Tipo 2")
        self.geometry("960x800")
        self.minsize(860, 680)
        self.configure(fg_color=COLOR_BG)

        self._cola_log = queue.Queue()
        self._hilo_ejecucion = None
        self._total_filas_corrida = 0
        self._filas_completadas = 0

        self._vars_algoritmos = {n: tk.BooleanVar(value=True)
                                  for n in config.ALGORITMOS}
        self._chips_algoritmo = {}   # nombre -> (card, icono_lbl, texto_lbl)

        self._var_normalizacion = tk.StringVar(value=config.ETIQUETA_AMBAS)
        self._var_balanceo = tk.StringVar(value=config.ETIQUETA_AMBAS)

        self._construir_widgets()
        self._refrescar_chips_algoritmos()
        self._actualizar_total_casos()
        self._poll_cola_log()

    # ------------------------------------------------------------------
    # Construcción de la interfaz
    # ------------------------------------------------------------------

    def _construir_widgets(self):
        # ---------------- Encabezado ----------------
        header = ctk.CTkFrame(self, fg_color=COLOR_HEADER_BG, corner_radius=0,
                               height=72)
        header.pack(fill="x", side="top")
        header.pack_propagate(False)
        marco_h = ctk.CTkFrame(header, fg_color="transparent")
        marco_h.pack(side="left", padx=20, pady=10)
        ctk.CTkLabel(marco_h, text="🧪  Panel de Corridas Experimentales",
                     text_color=COLOR_HEADER_FG,
                     font=ctk.CTkFont("Segoe UI Semibold", 16)).pack(anchor="w")
        ctk.CTkLabel(marco_h,
                     text="Comparación de algoritmos ML para predicción de "
                          "diabetes tipo 2 — UNAH Campus Choluteca",
                     text_color=COLOR_HEADER_SUB,
                     font=ctk.CTkFont("Segoe UI", 10)).pack(anchor="w", pady=(1, 0))

        # ---------------- Cuerpo con scroll ----------------
        cuerpo = ctk.CTkScrollableFrame(self, fg_color=COLOR_BG,
                                         scrollbar_button_color=COLOR_ACCENT)
        cuerpo.pack(fill="both", expand=True, padx=14, pady=12)

        # ---------------- Tarjeta: Algoritmos (chips compactos) ---------
        card_algo = self._crear_tarjeta(cuerpo)
        self._encabezado_tarjeta(
            card_algo, "🧬", "Algoritmos",
            "Elige uno o varios modelos a comparar. Todos activos por defecto.",
            botones=[("Seleccionar todos", lambda: self._marcar_todos(True)),
                     ("Ninguno", lambda: self._marcar_todos(False))])

        fila_chips = ctk.CTkFrame(card_algo, fg_color="transparent")
        fila_chips.pack(fill="x", padx=14, pady=(4, 12))
        for i in range(5):
            fila_chips.columnconfigure(i, weight=1, uniform="chip")

        for i, nombre in enumerate(config.ALGORITMOS.keys()):
            chip = self._crear_chip_algoritmo(fila_chips, nombre)
            chip.grid(row=0, column=i, sticky="nsew", padx=4, pady=2)

        # ---------------- Fila: Normalización + Balanceo (radios) -------
        fila_pares = ctk.CTkFrame(cuerpo, fg_color="transparent")
        fila_pares.pack(fill="x")
        fila_pares.columnconfigure(0, weight=1)
        fila_pares.columnconfigure(1, weight=1)

        card_norm = self._crear_tarjeta(fila_pares, grid=(0, 0), padx=(0, 6))
        self._encabezado_tarjeta(
            card_norm, "🔀", "Normalización",
            "\"Ambas\" ejecuta la corrida completa con las dos técnicas, "
            "se expande automáticamente.")
        fila_pn = ctk.CTkFrame(card_norm, fg_color="transparent")
        fila_pn.pack(fill="x", padx=14, pady=(2, 12), anchor="w")
        for opcion in list(config.NORMALIZACIONES.keys()) + [config.ETIQUETA_AMBAS]:
            ctk.CTkRadioButton(
                fila_pn, text=opcion, variable=self._var_normalizacion,
                value=opcion, font=ctk.CTkFont("Segoe UI", 10),
                fg_color=COLOR_PRIMARY, hover_color=COLOR_PRIMARY_HOV,
                border_color=COLOR_CARD_BORDER, radiobutton_width=16,
                radiobutton_height=16,
                command=self._actualizar_total_casos).pack(
                anchor="w", pady=3)

        card_bal = self._crear_tarjeta(fila_pares, grid=(0, 1), padx=(6, 0))
        self._encabezado_tarjeta(
            card_bal, "⚖️", "Balanceo de clases",
            "\"Ambas\" ejecuta la corrida completa con y sin SMOTE.")
        fila_pb = ctk.CTkFrame(card_bal, fg_color="transparent")
        fila_pb.pack(fill="x", padx=14, pady=(2, 12), anchor="w")
        for opcion in list(config.OPCIONES_BALANCEO) + [config.ETIQUETA_AMBAS]:
            ctk.CTkRadioButton(
                fila_pb, text=opcion, variable=self._var_balanceo,
                value=opcion, font=ctk.CTkFont("Segoe UI", 10),
                fg_color=COLOR_PRIMARY, hover_color=COLOR_PRIMARY_HOV,
                border_color=COLOR_CARD_BORDER, radiobutton_width=16,
                radiobutton_height=16,
                command=self._actualizar_total_casos).pack(
                anchor="w", pady=3)

        # ---------------- Tarjeta: Parámetros ----------------
        card_param = self._crear_tarjeta(cuerpo)
        self._encabezado_tarjeta(card_param, "📋", "Parámetros de la corrida", None)

        grid_param = ctk.CTkFrame(card_param, fg_color="transparent")
        grid_param.pack(fill="x", padx=14, pady=(2, 12))

        # --- Fila 1: Run_ID + K-Folds, juntos y compactos ---
        fila_id = ctk.CTkFrame(grid_param, fg_color="transparent")
        fila_id.pack(fill="x", anchor="w")

        ctk.CTkLabel(fila_id, text="Identificador (Run_ID)",
                     text_color=COLOR_TEXT, font=ctk.CTkFont("Segoe UI", 10)).pack(
            side="left", padx=(0, 8))
        self._entry_run_id = ctk.CTkEntry(fila_id, width=180, height=30,
                                           corner_radius=6)
        self._entry_run_id.insert(0, "MANUAL")
        self._entry_run_id.pack(side="left")

        ctk.CTkLabel(fila_id, text="K-Folds",
                     text_color=COLOR_TEXT, font=ctk.CTkFont("Segoe UI", 10)).pack(
            side="left", padx=(24, 8))
        self._entry_k_folds = ctk.CTkEntry(fila_id, width=60, height=30,
                                            corner_radius=6,
                                            font=ctk.CTkFont("Segoe UI", 12))
        self._entry_k_folds.insert(0, str(config.K_FOLDS))
        self._entry_k_folds.pack(side="left")
        self._entry_k_folds.bind("<KeyRelease>", lambda e: self._actualizar_total_casos())

        # --- Hint: qué es el Run_ID ---
        ctk.CTkLabel(
            grid_param,
            text="El Run_ID agrupa todos los casos de esta corrida en MySQL/CSV/Word "
                 "(ej. \"FASE5\", \"PRUEBA_SVM\"). \"MANUAL\" es solo el valor por "
                 "defecto para corridas exploratorias — cámbialo antes de ejecutar.",
            text_color=COLOR_MUTED, font=ctk.CTkFont("Segoe UI", 9),
            justify="left", wraplength=820, anchor="w").pack(
            anchor="w", pady=(4, 10))

        # --- Fila 1.5: Modo Demostración (aislamiento total de datos) ---
        marco_demo = ctk.CTkFrame(grid_param, fg_color="#FFF4E5", corner_radius=8,
                                   border_width=1, border_color="#F0B429")
        marco_demo.pack(fill="x", pady=(0, 10))
        self._var_modo_demo = tk.BooleanVar(value=False)
        ctk.CTkCheckBox(marco_demo, text="🧪 Modo Demostración",
                         variable=self._var_modo_demo,
                         onvalue=True, offvalue=False,
                         font=ctk.CTkFont("Segoe UI Semibold", 10),
                         text_color="#7A4A00",
                         checkbox_width=16, checkbox_height=16,
                         fg_color="#F0B429", hover_color="#D99A1F",
                         border_color="#F0B429",
                         command=self._actualizar_total_casos).pack(
            anchor="w", padx=10, pady=(8, 2))
        ctk.CTkLabel(
            marco_demo,
            text="Guarda todo en una base de datos, CSV y carpeta Word "
                 "SEPARADAS (tesis_fre_demo) — imposible que toque los 200 "
                 "casos reales del experimento, sin importar el Run_ID.",
            text_color="#7A4A00", font=ctk.CTkFont("Segoe UI", 9),
            justify="left", wraplength=800, anchor="w").pack(
            anchor="w", padx=10, pady=(0, 8))

        # --- Fila 2: checkbox Word ---
        self._var_generar_word = tk.BooleanVar(value=True)
        ctk.CTkCheckBox(grid_param, text="Generar ficha Word",
                         variable=self._var_generar_word,
                         onvalue=True, offvalue=False,
                         command=self._toggle_word_entry,
                         font=ctk.CTkFont("Segoe UI", 10),
                         checkbox_width=16, checkbox_height=16,
                         fg_color=COLOR_PRIMARY, hover_color=COLOR_PRIMARY_HOV).pack(
            anchor="w", pady=(0, 6))

        # --- Fila 3: Archivo Word (ancho completo) ---
        fila_word = ctk.CTkFrame(grid_param, fg_color="transparent")
        fila_word.pack(fill="x")
        ctk.CTkLabel(fila_word, text="Archivo Word",
                     text_color=COLOR_TEXT, font=ctk.CTkFont("Segoe UI", 10)).pack(
            side="left", padx=(0, 10))
        self._entry_word = ctk.CTkEntry(fila_word, height=30, corner_radius=6)
        self._entry_word.insert(0, "resultados/fichas_word/FRE_Manual.docx")
        self._entry_word.pack(side="left", fill="x", expand=True)

        # ---------------- Resumen + botón ejecutar ----------------
        franja_final = ctk.CTkFrame(cuerpo, fg_color="transparent")
        franja_final.pack(fill="x", pady=(0, 12))
        franja_final.columnconfigure(0, weight=1)

        card_resumen = ctk.CTkFrame(franja_final, fg_color=COLOR_SUMMARY_BG,
                                     corner_radius=10, border_width=1,
                                     border_color=COLOR_CARD_BORDER)
        card_resumen.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        self._label_total = ctk.CTkLabel(
            card_resumen, text="", text_color=COLOR_SUMMARY_FG,
            font=ctk.CTkFont("Segoe UI Semibold", 13), justify="center",
            wraplength=560)
        self._label_total.pack(expand=True, fill="both", padx=16, pady=14)

        self._boton_ejecutar = ctk.CTkButton(
            franja_final, text="▶  EJECUTAR EXPERIMENTO",
            corner_radius=10, height=44, fg_color=COLOR_PRIMARY,
            hover_color=COLOR_PRIMARY_HOV,
            font=ctk.CTkFont("Segoe UI Semibold", 11),
            command=self._on_ejecutar)
        self._boton_ejecutar.grid(row=0, column=1, sticky="ns")

        # ---------------- Terminal ----------------
        card_term = ctk.CTkFrame(cuerpo, fg_color=COLOR_CONSOLE_BG,
                                  corner_radius=10)
        card_term.pack(fill="both", expand=True)

        barra_term = ctk.CTkFrame(card_term, fg_color="transparent")
        barra_term.pack(fill="x", padx=14, pady=(10, 0))
        ctk.CTkLabel(barra_term, text="🖥  Consola de Entrenamiento",
                     text_color=COLOR_HEADER_SUB,
                     font=ctk.CTkFont("Segoe UI", 10)).pack(side="left")
        puntos = ctk.CTkFrame(barra_term, fg_color="transparent")
        puntos.pack(side="right")
        for color in ("#F87171", "#FBBF24", "#4ADE80"):
            ctk.CTkLabel(puntos, text="●", text_color=color,
                         font=ctk.CTkFont("Segoe UI", 11)).pack(side="left", padx=2)

        self._barra_progreso = ctk.CTkProgressBar(
            card_term, corner_radius=6, height=8,
            progress_color=COLOR_ACCENT, fg_color="#2D3648")
        self._barra_progreso.set(0)
        self._barra_progreso.pack(fill="x", padx=14, pady=(8, 6))

        self._texto_log = ctk.CTkTextbox(
            card_term, height=240, fg_color=COLOR_CONSOLE_BG,
            text_color=COLOR_CONSOLE_FG, font=ctk.CTkFont("Consolas", 10),
            corner_radius=8, border_width=0)
        self._texto_log.pack(fill="both", expand=True, padx=14, pady=(0, 14))
        self._texto_log.configure(state="disabled")
        for tag, color in (("ok", COLOR_CONSOLE_OK), ("error", COLOR_CONSOLE_ERR),
                           ("combo", COLOR_CONSOLE_CMB), ("muted", COLOR_CONSOLE_MUT)):
            self._texto_log.tag_config(tag, foreground=color)

        self._log("[SYSTEM] Esperando parámetros de entrada...", "muted")
        self._log("[READY] Motor cargado — dataset PIDD preprocesado listo.", "ok")

        # ---------------- Barra de estado ----------------
        self._label_estado = ctk.CTkLabel(
            self, text="Listo para ejecutar.", text_color=COLOR_HEADER_FG,
            fg_color=COLOR_HEADER_BG, corner_radius=0, anchor="w",
            font=ctk.CTkFont("Segoe UI", 9), height=26)
        self._label_estado.pack(fill="x", side="bottom")

    # ------------------------------------------------------------------
    # Helpers de tarjetas
    # ------------------------------------------------------------------

    def _crear_tarjeta(self, padre, grid=None, padx=0):
        card = ctk.CTkFrame(padre, fg_color=COLOR_CARD_BG, corner_radius=12,
                             border_width=1, border_color=COLOR_CARD_BORDER)
        if grid is not None:
            r, c = grid
            card.grid(row=r, column=c, sticky="nsew", padx=padx, pady=(0, 12))
        else:
            card.pack(fill="x", pady=(0, 12))
        return card

    def _encabezado_tarjeta(self, card, icono, titulo, hint, botones=None):
        fila = ctk.CTkFrame(card, fg_color="transparent")
        fila.pack(fill="x", padx=14, pady=(10, 0))
        ctk.CTkLabel(fila, text=f"{icono}  {titulo}", text_color=COLOR_SUMMARY_FG,
                     font=ctk.CTkFont("Segoe UI Semibold", 12)).pack(side="left")
        if botones:
            marco_btn = ctk.CTkFrame(fila, fg_color="transparent")
            marco_btn.pack(side="right")
            for texto, comando in botones:
                ctk.CTkButton(marco_btn, text=texto, corner_radius=6, height=24,
                              width=104, fg_color="transparent",
                              text_color=COLOR_PRIMARY, border_width=1,
                              border_color=COLOR_PRIMARY, hover_color="#EEF1F5",
                              font=ctk.CTkFont("Segoe UI", 9),
                              command=comando).pack(side="left", padx=(6, 0))
        if hint:
            ctk.CTkLabel(card, text=hint, text_color=COLOR_MUTED,
                         font=ctk.CTkFont("Segoe UI", 9), justify="left",
                         wraplength=880, anchor="w").pack(
                anchor="w", padx=14, pady=(1, 0))

    # ------------------------------------------------------------------
    # Chips de algoritmos — compactos: icono + checkbox + etiqueta
    # ------------------------------------------------------------------

    def _crear_chip_algoritmo(self, padre, nombre):
        card = ctk.CTkFrame(padre, corner_radius=8, border_width=1,
                             fg_color=CHIP_UNSEL_BG, border_color=CHIP_UNSEL_BORDER,
                             height=64)
        card.grid_propagate(False)

        fila_top = ctk.CTkFrame(card, fg_color="transparent")
        fila_top.pack(fill="x", padx=8, pady=(6, 0))

        icono_lbl = ctk.CTkLabel(fila_top, text=ICONOS_ALGORITMO.get(nombre, "•"),
                                  font=ctk.CTkFont("Segoe UI", 14),
                                  text_color=CHIP_UNSEL_FG)
        icono_lbl.pack(side="left")

        var = self._vars_algoritmos[nombre]
        chk = ctk.CTkCheckBox(fila_top, text="", variable=var, width=16, height=16,
                               checkbox_width=16, checkbox_height=16,
                               fg_color=COLOR_PRIMARY, hover_color=COLOR_PRIMARY_HOV,
                               command=lambda: self._on_toggle_checkbox())
        chk.pack(side="right")

        texto_lbl = ctk.CTkLabel(card, text=nombre, font=ctk.CTkFont("Segoe UI", 9,
                                  "bold"), text_color=CHIP_UNSEL_FG,
                                  wraplength=98, justify="center")
        texto_lbl.pack(pady=(2, 6))

        for widget in (card, fila_top, icono_lbl, texto_lbl):
            widget.bind("<Button-1>", lambda e, n=nombre: self._toggle_algoritmo(n))

        self._chips_algoritmo[nombre] = (card, icono_lbl, texto_lbl)
        return card

    def _on_toggle_checkbox(self):
        self._refrescar_chips_algoritmos()
        self._actualizar_total_casos()

    def _toggle_algoritmo(self, nombre):
        var = self._vars_algoritmos[nombre]
        var.set(not var.get())
        self._refrescar_chips_algoritmos()
        self._actualizar_total_casos()

    def _refrescar_chips_algoritmos(self):
        for nombre, (card, icono_lbl, texto_lbl) in self._chips_algoritmo.items():
            seleccionado = self._vars_algoritmos[nombre].get()
            bg = CHIP_SEL_BG if seleccionado else CHIP_UNSEL_BG
            borde = CHIP_SEL_BORDER if seleccionado else CHIP_UNSEL_BORDER
            fg = CHIP_SEL_FG if seleccionado else CHIP_UNSEL_FG
            card.configure(fg_color=bg, border_color=borde)
            icono_lbl.configure(text_color=fg)
            texto_lbl.configure(text_color=fg)

    def _marcar_todos(self, valor):
        for var in self._vars_algoritmos.values():
            var.set(valor)
        self._refrescar_chips_algoritmos()
        self._actualizar_total_casos()

    def _toggle_word_entry(self):
        estado = "normal" if self._var_generar_word.get() else "disabled"
        self._entry_word.configure(state=estado)

    # ------------------------------------------------------------------
    # Lógica de selección
    # ------------------------------------------------------------------

    def _algoritmos_seleccionados(self):
        return [n for n, v in self._vars_algoritmos.items() if v.get()]

    def _normalizaciones_seleccionadas(self):
        return config.expandir_seleccion(
            self._var_normalizacion.get(), list(config.NORMALIZACIONES.keys()))

    def _balanceos_seleccionados(self):
        return config.expandir_seleccion(
            self._var_balanceo.get(), config.OPCIONES_BALANCEO)

    def _k_folds_actual(self):
        try:
            k = int(self._entry_k_folds.get())
            return k if k > 1 else config.K_FOLDS
        except ValueError:
            return config.K_FOLDS

    def _actualizar_total_casos(self):
        n_algo = len(self._algoritmos_seleccionados())
        n_norm = len(self._normalizaciones_seleccionadas())
        n_bal  = len(self._balanceos_seleccionados())
        k      = self._k_folds_actual()
        total_combos = n_algo * n_norm * n_bal
        total_filas  = total_combos * k
        destino = ("🧪 tesis_fre_demo (Modo Demostración — datos reales intactos)"
                   if self._var_modo_demo.get() else "MySQL + CSV" +
                   (" + Word" if self._var_generar_word.get() else ""))
        self._label_total.configure(
            text=(f"📊  {n_algo} algoritmo(s)  ×  {n_norm} normalización(es)  ×  "
                  f"{n_bal} balanceo(s)  =  {total_combos} configuración(es)  ×  "
                  f"{k} folds\n→  {total_filas} casos se registrarán en {destino}"))

    # ------------------------------------------------------------------
    # Ejecución en segundo plano
    # ------------------------------------------------------------------

    def _on_ejecutar(self):
        algoritmos = self._algoritmos_seleccionados()
        normalizaciones = self._normalizaciones_seleccionadas()
        balanceos = self._balanceos_seleccionados()
        run_id = self._entry_run_id.get().strip()
        k_folds = self._k_folds_actual()

        if not algoritmos:
            self._mostrar_aviso("Selecciona al menos un algoritmo.")
            return
        if not run_id:
            self._mostrar_aviso("El Run_ID no puede estar vacío.")
            return

        modo_demo = self._var_modo_demo.get()
        word_path = self._entry_word.get().strip() if self._var_generar_word.get() else None
        total = len(algoritmos) * len(normalizaciones) * len(balanceos) * k_folds

        if modo_demo:
            mensaje = (f"🧪 MODO DEMOSTRACIÓN — se registrarán {total} casos en la "
                       f"base de datos 'tesis_fre_demo' (separada de tus datos "
                       f"reales) con Run_ID='{run_id}'.\n\n¿Continuar?")
        else:
            mensaje = (f"Se registrarán {total} casos en MySQL + CSV"
                       f"{' + Word' if word_path else ''} con Run_ID='{run_id}'.\n\n"
                       f"¿Continuar?")

        if not self._confirmar(mensaje):
            return

        self._boton_ejecutar.configure(state="disabled")
        self._limpiar_log()
        self._total_filas_corrida = total
        self._filas_completadas = 0
        self._barra_progreso.set(0)
        self._label_estado.configure(text=f"Ejecutando Run_ID='{run_id}'  —  0 / {total} casos")
        if modo_demo:
            self._log(f"[RUN] 🧪 MODO DEMOSTRACIÓN — Run_ID='{run_id}' — "
                       f"{total} casos previstos en tesis_fre_demo...", "ok")
        else:
            self._log(f"[RUN] Iniciando corrida Run_ID='{run_id}' — {total} casos previstos...", "ok")

        self._hilo_ejecucion = threading.Thread(
            target=self._ejecutar_en_hilo,
            args=(algoritmos, normalizaciones, balanceos, run_id, k_folds,
                  word_path, modo_demo),
            daemon=True)
        self._hilo_ejecucion.start()

    def _ejecutar_en_hilo(self, algoritmos, normalizaciones, balanceos,
                           run_id, k_folds, word_path, modo_demo):
        def callback(linea):
            if linea.strip().startswith("Fold"):
                self._cola_log.put(("progreso", linea))
            else:
                self._cola_log.put(("combo", linea))

        kwargs_destino = {}
        if modo_demo:
            os.makedirs(config.RUTA_CSV_DEMO_DIR, exist_ok=True)
            os.makedirs(config.RUTA_FICHAS_WORD_DEMO, exist_ok=True)
            kwargs_destino = {
                "db_config": config.DB_CONFIG_DEMO,
                "ruta_csv": config.RUTA_CSV_DEMO,
                "ruta_csv_resumen": config.RUTA_CSV_RESUMEN_DEMO,
                "ruta_word_dir": config.RUTA_FICHAS_WORD_DEMO,
            }
            if word_path:
                word_path = os.path.join(config.RUTA_FICHAS_WORD_DEMO,
                                          os.path.basename(word_path))

        try:
            resultados = ejecutar_experimento(
                algoritmos=algoritmos, normalizaciones=normalizaciones,
                balanceos=balanceos, run_id=run_id, k_folds=k_folds,
                word_path=word_path,
                observaciones=("Corrida DEMO desde interfaz_customtkinter.py"
                               if modo_demo else
                               "Corrida lanzada desde interfaz_customtkinter.py"),
                callback=callback, **kwargs_destino)
            promedio_recall = sum(r["Recall"] for r in resultados) / len(resultados)
            self._cola_log.put(("ok",
                f"[OK] Corrida finalizada — {len(resultados)} casos registrados. "
                f"Recall promedio: {promedio_recall:.4f}"))
        except Exception as e:
            self._cola_log.put(("error", f"[ERROR] La corrida falló: {e}"))
        finally:
            self._cola_log.put(("fin", None))

    # ------------------------------------------------------------------
    # Consola de progreso
    # ------------------------------------------------------------------

    def _poll_cola_log(self):
        try:
            while True:
                tipo, contenido = self._cola_log.get_nowait()
                if tipo == "fin":
                    self._boton_ejecutar.configure(state="normal")
                    self._label_estado.configure(text="Listo para ejecutar.")
                elif tipo == "progreso":
                    self._filas_completadas += 1
                    if self._total_filas_corrida:
                        frac = self._filas_completadas / self._total_filas_corrida
                        self._barra_progreso.set(frac)
                    self._label_estado.configure(
                        text=f"Ejecutando  —  {self._filas_completadas} / "
                             f"{self._total_filas_corrida} casos")
                    self._log("    " + contenido)
                elif tipo == "combo":
                    self._log(contenido, "combo")
                elif tipo == "ok":
                    self._barra_progreso.set(1)
                    self._log(contenido, "ok")
                elif tipo == "error":
                    self._log(contenido, "error")
        except queue.Empty:
            pass
        self.after(150, self._poll_cola_log)

    def _log(self, texto, tag=None):
        self._texto_log.configure(state="normal")
        if tag:
            self._texto_log.insert("end", texto + "\n", tag)
        else:
            self._texto_log.insert("end", texto + "\n")
        self._texto_log.see("end")
        self._texto_log.configure(state="disabled")

    def _limpiar_log(self):
        self._texto_log.configure(state="normal")
        self._texto_log.delete("1.0", "end")
        self._texto_log.configure(state="disabled")

    def _mostrar_aviso(self, mensaje):
        ventana = ctk.CTkToplevel(self)
        ventana.title("Aviso")
        ventana.geometry("360x140")
        ctk.CTkLabel(ventana, text=mensaje, wraplength=320).pack(padx=20, pady=20)
        ctk.CTkButton(ventana, text="Entendido", command=ventana.destroy).pack(pady=10)

    def _confirmar(self, mensaje):
        resultado = {"ok": False}
        ventana = ctk.CTkToplevel(self)
        ventana.title("Confirmar corrida")
        ventana.geometry("420x200")
        ventana.grab_set()
        ctk.CTkLabel(ventana, text=mensaje, wraplength=380, justify="left").pack(
            padx=20, pady=20)
        marco = ctk.CTkFrame(ventana, fg_color="transparent")
        marco.pack(pady=10)

        def si():
            resultado["ok"] = True
            ventana.destroy()

        ctk.CTkButton(marco, text="Continuar", fg_color=COLOR_PRIMARY,
                      command=si).pack(side="left", padx=6)
        ctk.CTkButton(marco, text="Cancelar", fg_color="transparent",
                      text_color=COLOR_PRIMARY, border_width=1,
                      border_color=COLOR_PRIMARY,
                      command=ventana.destroy).pack(side="left", padx=6)
        ventana.wait_window()
        return resultado["ok"]


if __name__ == "__main__":
    app = InterfazExperimento()
    app.mainloop()
