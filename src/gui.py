"""Interfaz gráfica (Tkinter) del SISTD: formulario de datos del paciente,
análisis en pantalla e informe en Word.

Se ejecuta con:  python interfaz.py   (o  python main.py --gui)

Tkinter viene incluido con Python para Windows, así que la interfaz no
añade dependencias y funciona sin internet. Usa el modelo ya entrenado
(results/models/modelo_final.joblib).

AVISO: sistema académico y educativo; no sustituye la valoración de un
profesional de la salud.
"""

from __future__ import annotations

import os
import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from src.informe import (
    CAMPOS,
    campos_obligatorios,
    generar_informe_word,
    nombre_informe,
    resumen_analisis,
    validar_formulario,
)
from src.pipeline import DecisionSupportSystem
from src.utils import AVISO_LEGAL, cargar_config

SIN_DATO = "(sin dato)"
COLOR_OBLIGATORIO = "#b3261e"
COLOR_OPCIONAL = "#5f6368"
COLOR_ERROR = "#b3261e"
COLOR_TEXTO = "#191919"
COLOR_SECUNDARIO = "#5f6368"
# Estado del nivel de riesgo: siempre con texto (nunca solo color)
COLOR_NIVEL = {"BAJO": "#1e7e34", "INCIERTO": "#9a6700", "ALTO": "#b3261e"}
FONDO_NIVEL = {"BAJO": "#e6f4ea", "INCIERTO": "#fff4d6", "ALTO": "#fce8e6"}

# Paciente FICTICIO para el botón "Cargar ejemplo"
EJEMPLO = {
    "age": "58",
    "sex": "Hombre",
    "cp": "4 - Asintomático",
    "trestbps": "150",
    "chol": "270",
    "fbs": "No",
    "restecg": "2 - Hipertrofia ventricular izquierda",
    "thalach": "128",
    "exang": "Sí",
    "oldpeak": "2,2",
    "slope": "2 - Plana",
    "ca": "1 vaso",
    "thal": "7 - Defecto reversible",
}


class AplicacionSISTD(tk.Tk):
    """Ventana principal.

    Args:
        dss: sistema ya cargado (por defecto se carga el modelo guardado).
        cfg: configuración (por defecto config/config.yaml).
        confirmar: función (titulo, mensaje) -> bool para confirmar el envío;
            por defecto un cuadro de diálogo Sí/No (se sustituye en las pruebas).
    """

    def __init__(
        self, dss: DecisionSupportSystem | None = None, cfg: dict | None = None, confirmar=None
    ):
        super().__init__()
        self.cfg = cfg or cargar_config()
        self.dss = dss or DecisionSupportSystem.cargar(self.cfg)
        self.confirmar = confirmar or (lambda t, m: messagebox.askyesno(t, m, parent=self))
        self.obligatorios = campos_obligatorios(self.dss.variables)
        self.paciente: dict | None = None
        self.resultado: dict | None = None
        self.widgets: dict[str, tk.Widget] = {}
        self.etiquetas: dict[str, ttk.Label] = {}

        self.title("SISTD · Riesgo de enfermedad cardíaca (uso académico)")
        self.geometry("1280x800")
        self.minsize(1100, 680)
        self._estilos()
        self._construir()

    # ------------------------------------------------------------------
    # Construcción de la ventana
    # ------------------------------------------------------------------
    def _estilos(self):
        estilo = ttk.Style(self)
        if "clam" in estilo.theme_names():
            estilo.theme_use("clam")
        estilo.configure("Titulo.TLabel", font=("Segoe UI", 16, "bold"), foreground=COLOR_TEXTO)
        estilo.configure("Sub.TLabel", font=("Segoe UI", 10), foreground=COLOR_SECUNDARIO)
        estilo.configure("Campo.TLabel", font=("Segoe UI", 10))
        estilo.configure(
            "CampoError.TLabel", font=("Segoe UI", 10, "bold"), foreground=COLOR_ERROR
        )
        estilo.configure(
            "Obligatorio.TLabel", font=("Segoe UI", 9, "bold"), foreground=COLOR_OBLIGATORIO
        )
        estilo.configure("Opcional.TLabel", font=("Segoe UI", 9), foreground=COLOR_OPCIONAL)
        estilo.configure("Ayuda.TLabel", font=("Segoe UI", 9), foreground=COLOR_SECUNDARIO)
        estilo.configure("Unidad.TLabel", font=("Segoe UI", 10), foreground=COLOR_SECUNDARIO)
        estilo.configure("Primario.TButton", font=("Segoe UI", 10, "bold"), padding=(14, 6))
        estilo.configure("TButton", padding=(10, 5))
        estilo.configure("TLabelframe.Label", font=("Segoe UI", 11, "bold"))

    def _construir(self):
        cabecera = ttk.Frame(self, padding=(16, 12, 16, 4))
        cabecera.pack(fill="x")
        ttk.Label(
            cabecera, text="Análisis de riesgo de enfermedad cardíaca", style="Titulo.TLabel"
        ).pack(anchor="w")
        ttk.Label(
            cabecera,
            text="Introduce los datos del paciente y pulsa «Analizar». "
            "El modelo de aprendizaje automático estima el riesgo y un sistema experto "
            "lo confirma o lo cuestiona.",
            style="Sub.TLabel",
        ).pack(anchor="w")
        tk.Label(
            cabecera,
            text="⚠ " + AVISO_LEGAL,
            bg="#fff4e5",
            fg="#8a3c00",
            font=("Segoe UI", 9, "bold"),
            anchor="w",
            justify="left",
            padx=8,
            pady=5,
            wraplength=1200,
        ).pack(fill="x", pady=(6, 0))

        cuerpo = ttk.Frame(self, padding=(16, 8, 16, 12))
        cuerpo.pack(fill="both", expand=True)
        cuerpo.columnconfigure(0, weight=0)
        cuerpo.columnconfigure(1, weight=1)
        cuerpo.rowconfigure(0, weight=1)
        self._formulario(cuerpo).grid(row=0, column=0, sticky="nsw", padx=(0, 12))
        self._panel_resultado(cuerpo).grid(row=0, column=1, sticky="nsew")

    def _formulario(self, padre):
        marco = ttk.LabelFrame(padre, text="Datos del paciente", padding=(12, 8))
        n_ob = len(self.obligatorios)
        ttk.Label(
            marco,
            text=f"{n_ob} campos obligatorios y {13 - n_ob} opcionales. "
            "Los opcionales pueden dejarse vacíos.",
            style="Ayuda.TLabel",
        ).grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 6))
        for fila, campo in enumerate(CAMPOS, start=1):
            obligatorio = campo.nombre in self.obligatorios
            etiqueta = ttk.Label(marco, text=campo.etiqueta, style="Campo.TLabel")
            etiqueta.grid(row=fila, column=0, sticky="w", pady=3)
            self.etiquetas[campo.nombre] = etiqueta
            ttk.Label(
                marco,
                text="● Obligatorio" if obligatorio else "○ Opcional",
                style="Obligatorio.TLabel" if obligatorio else "Opcional.TLabel",
            ).grid(row=fila, column=1, sticky="w", padx=(8, 8))
            celda = ttk.Frame(marco)
            celda.grid(row=fila, column=2, sticky="w", pady=3)
            if campo.es_numerico:
                widget = ttk.Entry(celda, width=9)
                widget.pack(side="left")
                # Unidad de medida junto a la casilla (años, mm Hg, mg/dl, lpm, mm)
                ttk.Label(celda, text=campo.unidad, style="Unidad.TLabel").pack(
                    side="left", padx=(6, 0)
                )
            else:
                valores = [t for _, t in campo.opciones]
                if not obligatorio:
                    valores = [SIN_DATO] + valores
                widget = ttk.Combobox(celda, values=valores, state="readonly", width=31)
                widget.pack(side="left")
            self.widgets[campo.nombre] = widget

        botones = ttk.Frame(marco)
        botones.grid(row=len(CAMPOS) + 1, column=0, columnspan=3, sticky="w", pady=(12, 0))
        ttk.Button(botones, text="Analizar", style="Primario.TButton", command=self.analizar).pack(
            side="left"
        )
        ttk.Button(botones, text="Limpiar", command=self.limpiar).pack(side="left", padx=6)
        ttk.Button(
            botones, text="Cargar ejemplo", command=lambda: self.establecer_valores(EJEMPLO)
        ).pack(side="left")
        return marco

    def _panel_resultado(self, padre):
        marco = ttk.LabelFrame(padre, text="Análisis", padding=(12, 8))
        marco.rowconfigure(0, weight=1)
        marco.columnconfigure(0, weight=1)
        self.texto = tk.Text(
            marco,
            wrap="word",
            font=("Segoe UI", 10),
            relief="flat",
            padx=10,
            pady=8,
            background="#ffffff",
            foreground=COLOR_TEXTO,
            spacing1=2,
            spacing3=2,
        )
        barra = ttk.Scrollbar(marco, orient="vertical", command=self.texto.yview)
        self.texto.configure(yscrollcommand=barra.set)
        self.texto.grid(row=0, column=0, sticky="nsew")
        barra.grid(row=0, column=1, sticky="ns")
        t = self.texto
        t.tag_configure("titulo", font=("Segoe UI", 13, "bold"), spacing3=6)
        t.tag_configure("seccion", font=("Segoe UI", 11, "bold"), spacing1=10)
        t.tag_configure("gris", foreground=COLOR_SECUNDARIO)
        t.tag_configure("negrita", font=("Segoe UI", 10, "bold"))
        for nivel, color in COLOR_NIVEL.items():
            t.tag_configure(
                f"nivel_{nivel}",
                foreground=color,
                background=FONDO_NIVEL[nivel],
                font=("Segoe UI", 14, "bold"),
            )
        self._mensaje_inicial()

        pie = ttk.Frame(marco)
        pie.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(8, 0))
        self.boton_word = ttk.Button(
            pie, text="Generar informe Word", state="disabled", command=self.generar_word
        )
        self.boton_word.pack(anchor="w")
        ttk.Label(
            pie,
            text=f"Se guardará en: {self.cfg['informes']['carpeta_word']}",
            style="Ayuda.TLabel",
            wraplength=420,
        ).pack(anchor="w", pady=(4, 0))
        return marco

    # ------------------------------------------------------------------
    # Acciones
    # ------------------------------------------------------------------
    def valores(self) -> dict[str, str]:
        """Texto actual de cada campo ('(sin dato)' cuenta como vacío)."""
        salida = {}
        for nombre, w in self.widgets.items():
            texto = w.get().strip()
            salida[nombre] = "" if texto == SIN_DATO else texto
        return salida

    def establecer_valores(self, valores: dict[str, str]) -> None:
        """Rellena el formulario (botón «Cargar ejemplo» y pruebas)."""
        self.limpiar()
        for nombre, texto in valores.items():
            w = self.widgets[nombre]
            if isinstance(w, ttk.Combobox):
                w.set(texto or (SIN_DATO if nombre not in self.obligatorios else ""))
            else:
                w.insert(0, texto)

    def limpiar(self) -> None:
        for nombre, w in self.widgets.items():
            if isinstance(w, ttk.Combobox):
                w.set("")
            else:
                w.delete(0, "end")
            self.etiquetas[nombre].configure(style="Campo.TLabel")
        self.paciente = self.resultado = None
        self.boton_word.configure(state="disabled")
        self._mensaje_inicial()

    def analizar(self) -> dict | None:
        """Valida, pide confirmación, analiza y muestra el resultado."""
        paciente, errores = validar_formulario(self.valores(), self.obligatorios)
        for nombre, etiqueta in self.etiquetas.items():
            con_error = any(
                f"«{c.etiqueta}»" in e for e in errores for c in CAMPOS if c.nombre == nombre
            )
            etiqueta.configure(style="CampoError.TLabel" if con_error else "Campo.TLabel")
        if errores:
            messagebox.showerror("Revisa los datos", "\n".join(errores), parent=self)
            return None

        from src.informe import valor_legible

        resumen = "\n".join(
            f"{c.etiqueta}: {valor_legible(c.nombre, paciente[c.nombre])}" for c in CAMPOS
        )
        if not self.confirmar(
            "Confirmar envío de datos",
            f"¿Confirmas el envío de estos datos para el análisis?\n\n{resumen}",
        ):
            return None

        self.paciente = paciente
        self.resultado = self.dss.predict_case(paciente)
        self._mostrar(resumen_analisis(paciente, self.resultado, self.obligatorios))
        self.boton_word.configure(state="normal")
        return self.resultado

    def generar_word(self, ruta: str | Path | None = None, avisar: bool = True) -> Path | None:
        """Guarda el informe .docx en la carpeta configurada (o donde elija el
        usuario si esa carpeta no existe en este equipo). Con `avisar=False`
        no muestra el cuadro final (se usa en las pruebas)."""
        if self.resultado is None:
            return None
        if ruta is None:
            carpeta = Path(self.cfg["informes"]["carpeta_word"])
            if carpeta.is_dir():
                ruta = carpeta / nombre_informe()
            else:
                messagebox.showwarning(
                    "Carpeta no encontrada",
                    f"No existe la carpeta:\n{carpeta}\n\nElige dónde guardar el informe.",
                    parent=self,
                )
                elegido = filedialog.asksaveasfilename(
                    parent=self,
                    defaultextension=".docx",
                    initialfile=nombre_informe(),
                    filetypes=[("Documento de Word", "*.docx")],
                )
                if not elegido:
                    return None
                ruta = Path(elegido)
        try:
            ruta = generar_informe_word(self.paciente, self.resultado, self.obligatorios, ruta)
        except OSError as exc:  # p. ej. el archivo está abierto en Word
            messagebox.showerror("No se pudo guardar", str(exc), parent=self)
            return None
        if not avisar:
            return ruta
        if sys.platform.startswith("win"):
            if messagebox.askyesno(
                "Informe generado",
                f"Informe guardado en:\n{ruta}\n\n¿Quieres abrirlo ahora?",
                parent=self,
            ):
                os.startfile(ruta)  # noqa: S606 (solo Windows)
        else:
            messagebox.showinfo("Informe generado", f"Informe guardado en:\n{ruta}", parent=self)
        return ruta

    # ------------------------------------------------------------------
    # Presentación del resultado
    # ------------------------------------------------------------------
    def _escribir(self, texto: str, *tags: str) -> None:
        self.texto.insert("end", texto, tags)

    def _mensaje_inicial(self) -> None:
        self.texto.configure(state="normal")
        self.texto.delete("1.0", "end")
        self._escribir("Aún no hay análisis.\n\n", "titulo")
        self._escribir(
            "1. Rellena al menos los campos marcados como ● Obligatorio.\n"
            "2. Pulsa «Analizar» y confirma el envío de los datos.\n"
            "3. El resultado aparecerá aquí y podrás generar el informe en Word.\n",
            "gris",
        )
        self.texto.configure(state="disabled")

    def _mostrar(self, s: dict) -> None:
        """Muestra solo información clínicamente relevante (sin detalles
        técnicos del procedimiento; el aviso legal está fijo en la cabecera)."""
        self.texto.configure(state="normal")
        self.texto.delete("1.0", "end")
        self._escribir(f"Resultado del análisis · {s['fecha']}\n", "titulo")

        self._escribir("Nivel de riesgo\n", "seccion")
        self._escribir(f"  {s['nivel']}  ", f"nivel_{s['nivel']}")
        self._escribir("\n")
        self._escribir(
            f"Probabilidad estimada de enfermedad: {s['probabilidad']:.1%}\n", "negrita"
        )

        self._escribir("Concordancia con los hallazgos clínicos\n", "seccion")
        self._escribir(s["texto_validacion"] + "\n")
        self._escribir("Recomendación\n", "seccion")
        self._escribir(s["texto_accion"] + "\n", "negrita")

        self._escribir("Hallazgos clínicos\n", "seccion")
        if s["hallazgos"]:
            for h in s["hallazgos"]:
                self._escribir(f"  • {h}\n")
        else:
            self._escribir("  No se identificaron hallazgos relevantes.\n", "gris")

        self._escribir("Calidad de los datos\n", "seccion")
        if s["faltantes"]:
            nombres = ", ".join(c.etiqueta for c in CAMPOS if c.nombre in s["faltantes"])
            self._escribir(
                f"No aportados: {nombres}. Sin ellos, la valoración es menos " "completa.\n"
            )
        else:
            self._escribir("Se aportaron todos los datos.\n")
        if s["dato_atipico"]:
            self._escribir(
                "⚠ Algún valor está fuera de un rango fisiológico plausible: "
                "comprueba que se registró correctamente.\n",
                "negrita",
            )
        self.texto.configure(state="disabled")


def _nitidez_windows() -> None:
    """Evita que el texto se vea borroso en pantallas con escalado (Windows)."""
    if sys.platform.startswith("win"):
        try:
            import ctypes

            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:  # noqa: BLE001 (versiones antiguas de Windows)
            pass


def main() -> int:
    """Punto de entrada de la interfaz gráfica."""
    _nitidez_windows()
    try:
        app = AplicacionSISTD()
    except FileNotFoundError as exc:
        raiz = tk.Tk()
        raiz.withdraw()
        messagebox.showerror(
            "Falta el modelo entrenado", f"{exc}\n\nEjecuta primero: python run_all.py"
        )
        return 1
    app.mainloop()
    return 0
