"""Presentación de resultados para personas: definición de los campos del
formulario (obligatorios u opcionales), validación de lo que escribe el
usuario, textos legibles del análisis y generación del informe en Word.

No depende de la interfaz gráfica, para poder probarse sin pantalla.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from src.preprocessing import VARIABLES
from src.utils import AVISO_LEGAL


# ---------------------------------------------------------------------------
# Definición de los campos del formulario
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Campo:
    """Un campo del formulario.

    Atributos:
        nombre: variable del dataset (age, sex...).
        etiqueta: texto que ve el usuario.
        unidad: unidad de medida de los campos numéricos (vacía en los demás).
        opciones: lista (código, texto) para campos de selección; vacía si es numérico.
        limites: (mínimo, máximo) aceptados para campos numéricos (rango físico amplio;
            los valores raros pero posibles los señala después el sistema experto).
        decimales: si el número admite decimales.
    """

    nombre: str
    etiqueta: str
    unidad: str
    opciones: tuple = field(default_factory=tuple)
    limites: tuple | None = None
    decimales: bool = False

    @property
    def es_numerico(self) -> bool:
        return not self.opciones


CAMPOS: tuple[Campo, ...] = (
    Campo("age", "Edad", "años", limites=(1, 120)),
    Campo("sex", "Sexo", "", opciones=((1, "Hombre"), (0, "Mujer"))),
    Campo(
        "cp",
        "Tipo de dolor torácico",
        "",
        opciones=(
            (1, "1 - Angina típica"),
            (2, "2 - Angina atípica"),
            (3, "3 - Dolor no anginoso"),
            (4, "4 - Asintomático"),
        ),
    ),
    Campo(
        "trestbps",
        "Presión arterial sistólica en reposo",
        "mm Hg",
        limites=(40, 300),
    ),
    Campo("chol", "Colesterol sérico total", "mg/dl", limites=(50, 1000)),
    Campo("fbs", "Glucemia en ayunas > 120 mg/dl", "", opciones=((1, "Sí"), (0, "No"))),
    Campo(
        "restecg",
        "ECG en reposo",
        "",
        opciones=(
            (0, "0 - Normal"),
            (1, "1 - Anomalía de la onda ST-T"),
            (2, "2 - Hipertrofia ventricular izquierda"),
        ),
    ),
    Campo(
        "thalach",
        "Frecuencia cardíaca máxima alcanzada",
        "lpm",
        limites=(30, 250),
    ),
    Campo("exang", "Angina inducida por el ejercicio", "", opciones=((1, "Sí"), (0, "No"))),
    Campo(
        "oldpeak",
        "Depresión del ST inducida por ejercicio",
        "mm",
        limites=(-3, 10),
        decimales=True,
    ),
    Campo(
        "slope",
        "Pendiente del ST en el pico del ejercicio",
        "",
        opciones=((1, "1 - Ascendente"), (2, "2 - Plana"), (3, "3 - Descendente")),
    ),
    Campo(
        "ca",
        "Vasos principales coloreados (fluoroscopia)",
        "",
        opciones=((0, "0 vasos"), (1, "1 vaso"), (2, "2 vasos"), (3, "3 vasos")),
    ),
    Campo(
        "thal",
        "Gammagrafía con talio",
        "",
        opciones=((3, "3 - Normal"), (6, "6 - Defecto fijo"), (7, "7 - Defecto reversible")),
    ),
)
CAMPOS_POR_NOMBRE = {c.nombre: c for c in CAMPOS}
assert [c.nombre for c in CAMPOS] == VARIABLES

# Además de las variables del modelo, la edad es imprescindible para las
# reglas (factor de riesgo por edad y frecuencia cardíaca esperada).
OBLIGATORIAS_EXTRA = ("age",)


def campos_obligatorios(variables_modelo) -> list[str]:
    """Campos obligatorios = variables que usa el modelo (las elegidas por el
    AG) + la edad. El resto es opcional: si se rellena, lo usan las reglas."""
    oblig = set(variables_modelo) | set(OBLIGATORIAS_EXTRA)
    return [v for v in VARIABLES if v in oblig]


# ---------------------------------------------------------------------------
# Validación del formulario
# ---------------------------------------------------------------------------
def _a_numero(texto: str) -> float:
    return float(texto.strip().replace(",", "."))


def validar_formulario(valores: dict[str, str], obligatorios) -> tuple[dict, list[str]]:
    """Convierte lo escrito por el usuario en un paciente para el sistema.

    Args:
        valores: {variable: texto}. En los campos de selección el texto es el
            de la opción elegida (p. ej. "Hombre") o "" si no se eligió.
        obligatorios: variables que no pueden quedar vacías.

    Returns:
        (paciente, errores). `paciente` tiene las 13 variables (None si un
        campo opcional quedó vacío). Si `errores` no está vacío, no se analiza.
    """
    paciente, errores = {}, []
    oblig = set(obligatorios)
    for campo in CAMPOS:
        texto = (valores.get(campo.nombre) or "").strip()
        if not texto:
            if campo.nombre in oblig:
                errores.append(f"«{campo.etiqueta}» es obligatorio.")
            paciente[campo.nombre] = None
            continue
        if campo.es_numerico:
            try:
                numero = _a_numero(texto)
            except ValueError:
                errores.append(f"«{campo.etiqueta}»: «{texto}» no es un número.")
                continue
            if not campo.decimales and numero != int(numero):
                errores.append(f"«{campo.etiqueta}» debe ser un número entero.")
                continue
            minimo, maximo = campo.limites
            if not minimo <= numero <= maximo:
                errores.append(f"«{campo.etiqueta}» debe estar entre {minimo} y {maximo}.")
                continue
            paciente[campo.nombre] = numero if campo.decimales else int(numero)
        else:
            codigos = {t: c for c, t in campo.opciones}
            if texto not in codigos:
                errores.append(f"«{campo.etiqueta}»: opción no válida.")
                continue
            paciente[campo.nombre] = codigos[texto]
    return paciente, errores


# ---------------------------------------------------------------------------
# Textos legibles
# ---------------------------------------------------------------------------
TEXTO_ACCION = {
    "ALTO_RIESGO_CONFIRMADO_EVALUACION_CARDIOLOGICA_RECOMENDADA": (
        "Riesgo alto, respaldado por los hallazgos clínicos: se recomienda evaluación "
        "cardiológica."
    ),
    "INCERTIDUMBRE_ALTA_REVISION_CLINICA_REQUERIDA": (
        "Resultado incierto: se recomienda revisión clínica."
    ),
    "DISCREPANCIA_ML_BAJO_CON_HALLAZGOS_CLINICOS_REVISAR": (
        "La estimación es de riesgo bajo, pero hay hallazgos en la prueba de esfuerzo o en "
        "las pruebas de imagen: se recomienda revisar el caso."
    ),
    "DISCREPANCIA_ML_BAJO_CON_MULTIPLES_FACTORES_DE_RIESGO_REVISAR": (
        "La estimación es de riesgo bajo, pero el paciente acumula varios factores de riesgo "
        "cardiovascular: se recomienda revisar el caso."
    ),
    "ALTO_RIESGO_SIN_RESPALDO_CLINICO_VERIFICAR_DATOS": (
        "La estimación es de riesgo alto, pero ningún hallazgo clínico la respalda: verificar "
        "los datos antes de actuar."
    ),
    "RIESGO_BAJO_CONCORDANTE_SEGUIMIENTO_RUTINARIO": (
        "Riesgo bajo, concordante con los hallazgos clínicos: seguimiento rutinario "
        "(no equivale a descartar enfermedad)."
    ),
    "SIN_CONCLUSION_REVISION_MANUAL": "Sin conclusión: se recomienda revisión manual.",
}
TEXTO_VALIDACION = {
    "CONFIRMADA": "Confirmada: los hallazgos clínicos respaldan la estimación de riesgo.",
    "CUESTIONADA": "Cuestionada: los hallazgos clínicos no concuerdan con la estimación de "
    "riesgo; conviene revisar el caso.",
    "NO_CONCLUYENTE": "No concluyente: los datos no permiten confirmar ni cuestionar la "
    "estimación de riesgo.",
}
TEXTO_NIVEL = {"bajo": "BAJO", "incierto": "INCIERTO", "alto": "ALTO"}
NOMBRE_FACTOR = {
    "D01": "presión arterial alta",
    "D05": "colesterol alto",
    "D08": "glucemia en ayunas elevada",
    "D15": "edad",
}


def _numero(valor) -> str:
    return f"{valor:g}" if isinstance(valor, float) else str(valor)


def valor_legible(variable: str, valor) -> str:
    """Valor de una variable tal como lo entiende una persona."""
    if valor is None:
        return "sin dato"
    campo = CAMPOS_POR_NOMBRE[variable]
    if campo.es_numerico:
        return f"{_numero(valor)} {campo.unidad}".strip()
    return dict(campo.opciones).get(int(valor), str(valor))


def hallazgos_clinicos(paciente: dict, resultado: dict) -> list[str]:
    """Hallazgos del sistema experto redactados con los valores del paciente,
    sin códigos de reglas ni detalles del procedimiento."""
    disparadas = {t["id"] for t in resultado["reglas_disparadas"]}
    p = paciente
    textos = {
        "D15": lambda: f"Edad de {_numero(p['age'])} años: factor de riesgo cardiovascular.",
        "D01": lambda: f"Presión arterial sistólica de {_numero(p['trestbps'])} mm Hg: "
        "hipertensión en estadio 2.",
        "D02": lambda: f"Presión arterial sistólica de {_numero(p['trestbps'])} mm Hg: "
        "hipertensión en estadio 1.",
        "D03": lambda: f"Presión arterial sistólica de {_numero(p['trestbps'])} mm Hg: elevada.",
        "D04": lambda: f"Presión arterial sistólica de {_numero(p['trestbps'])} mm Hg: normal.",
        "D05": lambda: f"Colesterol total de {_numero(p['chol'])} mg/dl: alto.",
        "D06": lambda: f"Colesterol total de {_numero(p['chol'])} mg/dl: en el límite alto.",
        "D07": lambda: f"Colesterol total de {_numero(p['chol'])} mg/dl: en rango deseable.",
        "D08": lambda: "Glucemia en ayunas superior a 120 mg/dl.",
        "D14": lambda: f"Frecuencia cardíaca máxima de {_numero(p['thalach'])} lpm: "
        f"{p['thalach'] / (220 - p['age']):.0%} de la esperada para su edad (respuesta "
        "reducida).",
        "D12": lambda: "Angina durante el ejercicio: prueba de esfuerzo positiva.",
        "D09": lambda: f"Depresión del ST de {_numero(p['oldpeak'])} mm con el esfuerzo: "
        "marcada (prueba de esfuerzo positiva).",
        "D10": lambda: f"Depresión del ST de {_numero(p['oldpeak'])} mm con el esfuerzo: "
        "significativa (prueba de esfuerzo positiva).",
        "D11": lambda: f"Depresión del ST de {_numero(p['oldpeak'])} mm con el esfuerzo: "
        "no significativa.",
        "D13": lambda: "Segmento ST descendente en el pico del esfuerzo: prueba de esfuerzo "
        "positiva.",
        "D16": lambda: (
            "1 vaso principal con lesión visible en la fluoroscopia."
            if int(p["ca"]) == 1
            else f"{int(p['ca'])} vasos principales con lesiones visibles en la fluoroscopia."
        ),
        "D17": lambda: "Gammagrafía con talio con "
        + ("defecto fijo." if int(p["thal"]) == 6 else "defecto reversible."),
    }
    # Orden clínico fijo (no el orden interno en que se dispararon las reglas)
    orden = [
        "D15",
        "D01",
        "D02",
        "D03",
        "D04",
        "D05",
        "D06",
        "D07",
        "D08",
        "D14",
        "D12",
        "D09",
        "D10",
        "D11",
        "D13",
        "D16",
        "D17",
    ]
    salida = [textos[i]() for i in orden if i in disparadas]
    factores = [NOMBRE_FACTOR[i] for i in ("D15", "D01", "D05", "D08") if i in disparadas]
    if factores:
        salida.append(
            f"Factores de riesgo cardiovascular presentes ({len(factores)}): "
            + ", ".join(factores)
            + "."
        )
    return salida


def resumen_analisis(paciente: dict, r: dict, obligatorios=None) -> dict:
    """Lo que se muestra en pantalla y en el informe: solo información
    clínicamente relevante (sin detalles técnicos del procedimiento)."""
    disparadas = {t["id"] for t in r["reglas_disparadas"]}
    return {
        "fecha": datetime.now().strftime("%d/%m/%Y %H:%M"),
        "probabilidad": r["probabilidad_ml"],
        "nivel": TEXTO_NIVEL[r["ml_level"]],
        "validacion": r["validacion_ml"],
        "texto_validacion": TEXTO_VALIDACION[r["validacion_ml"]],
        "accion": r["accion_final"],
        "texto_accion": TEXTO_ACCION.get(r["accion_final"], r["accion_final"]),
        "hallazgos": hallazgos_clinicos(paciente, r),
        "faltantes": r["calidad_datos"]["variables_faltantes"],
        "dato_atipico": "V01" in disparadas,
        "datos": [
            {
                "variable": v,
                "campo": CAMPOS_POR_NOMBRE[v].etiqueta,
                "valor": valor_legible(v, paciente.get(v)),
            }
            for v in VARIABLES
        ],
        "aviso": AVISO_LEGAL,
    }


# ---------------------------------------------------------------------------
# Informe en Word
# ---------------------------------------------------------------------------
def _anchos(tabla, centimetros) -> None:
    """Fija el ancho de cada columna (en la rejilla y en cada celda)."""
    from docx.shared import Cm

    tabla.autofit = False
    for columna, ancho in zip(tabla.columns, centimetros):
        columna.width = Cm(ancho)
    for fila in tabla.rows:
        for celda, ancho in zip(fila.cells, centimetros):
            celda.width = Cm(ancho)


def nombre_informe(momento: datetime | None = None) -> str:
    """Nombre de archivo único: Analisis_SISTD_AAAAMMDD_HHMMSS.docx."""
    return f"Analisis_SISTD_{(momento or datetime.now()):%Y%m%d_%H%M%S}.docx"


def generar_informe_word(paciente: dict, resultado: dict, obligatorios, ruta: str | Path) -> Path:
    """Crea el informe .docx: resultado, hallazgos clínicos, calidad de los
    datos y datos del paciente, con el aviso legal al inicio.

    Args:
        paciente: valores introducidos (None = sin dato).
        resultado: salida de DecisionSupportSystem.predict_case.
        obligatorios: campos obligatorios (se mantiene por compatibilidad).
        ruta: ruta completa del archivo .docx a crear.
    """
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Pt, RGBColor

    s = resumen_analisis(paciente, resultado, obligatorios)
    doc = Document()
    estilo = doc.styles["Normal"]
    estilo.font.name = "Calibri"
    estilo.font.size = Pt(11)

    titulo = doc.add_heading("Análisis de riesgo de enfermedad cardíaca", level=0)
    titulo.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p = doc.add_paragraph(f"Fecha del análisis: {s['fecha']}")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER

    aviso = doc.add_paragraph()
    run = aviso.add_run(s["aviso"])
    run.bold = True
    run.font.color.rgb = RGBColor(0x9C, 0x3D, 0x00)

    doc.add_heading("1. Resultado", level=1)
    tabla = doc.add_table(rows=0, cols=2)
    tabla.style = "Table Grid"
    for etiqueta, valor in [
        ("Nivel de riesgo", s["nivel"]),
        ("Probabilidad estimada de enfermedad", f"{s['probabilidad']:.1%}"),
        ("Concordancia con los hallazgos clínicos", s["texto_validacion"]),
        ("Recomendación", s["texto_accion"]),
    ]:
        celdas = tabla.add_row().cells
        celdas[0].text = etiqueta
        celdas[1].text = valor
        celdas[0].paragraphs[0].runs[0].bold = True
    _anchos(tabla, (6.0, 11.0))

    doc.add_heading("2. Hallazgos clínicos", level=1)
    if s["hallazgos"]:
        for h in s["hallazgos"]:
            doc.add_paragraph(h, style="List Bullet")
    else:
        doc.add_paragraph("No se identificaron hallazgos relevantes con los datos aportados.")

    doc.add_heading("3. Calidad de los datos", level=1)
    if s["faltantes"]:
        doc.add_paragraph(
            "Datos no aportados: "
            + ", ".join(CAMPOS_POR_NOMBRE[v].etiqueta for v in s["faltantes"])
            + ". Sin ellos, la valoración es menos completa."
        )
    else:
        doc.add_paragraph("Se aportaron todos los datos.")
    if s["dato_atipico"]:
        doc.add_paragraph(
            "Algún valor está fuera de un rango fisiológico plausible: "
            "conviene comprobar que se registró correctamente."
        )

    doc.add_heading("4. Datos del paciente", level=1)
    tabla = doc.add_table(rows=1, cols=2)
    tabla.style = "Table Grid"
    for celda, texto in zip(tabla.rows[0].cells, ("Dato", "Valor")):
        celda.text = texto
        celda.paragraphs[0].runs[0].bold = True
    for d in s["datos"]:
        celdas = tabla.add_row().cells
        celdas[0].text = d["campo"]
        celdas[1].text = d["valor"]
    _anchos(tabla, (9.0, 8.0))

    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    doc.save(ruta)
    return ruta
