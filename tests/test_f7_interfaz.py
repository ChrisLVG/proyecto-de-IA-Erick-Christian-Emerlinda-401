"""Pruebas de la interfaz gráfica y del informe en Word.

La lógica (campos, validación, textos y Word) se prueba sin pantalla. La
ventana Tkinter se prueba si hay pantalla disponible (en Windows siempre; en
Linux sin pantalla se omite o se ejecuta con xvfb-run).
"""

import json

import pytest

from src.expert_system import SistemaExperto
from src.informe import (
    CAMPOS,
    TEXTO_ACCION,
    campos_obligatorios,
    generar_informe_word,
    hallazgos_clinicos,
    nombre_informe,
    resumen_analisis,
    validar_formulario,
    valor_legible,
)
from src.pipeline import DecisionSupportSystem
from src.preprocessing import VARIABLES
from src.utils import AVISO_LEGAL, RAIZ_PROYECTO, cargar_config

MODELO = RAIZ_PROYECTO / "results" / "models" / "modelo_final.joblib"
VARIABLES_MODELO = ["sex", "cp", "chol", "thalach", "exang", "oldpeak", "slope", "ca", "thal"]
FORMULARIO_OK = {
    "age": "58",
    "sex": "Hombre",
    "cp": "4 - Asintomático",
    "trestbps": "",
    "chol": "270",
    "fbs": "",
    "restecg": "",
    "thalach": "128",
    "exang": "Sí",
    "oldpeak": "2,2",
    "slope": "2 - Plana",
    "ca": "1 vaso",
    "thal": "7 - Defecto reversible",
}


@pytest.fixture(scope="module")
def dss():
    if not MODELO.exists():
        pytest.skip("Falta results/models/modelo_final.joblib (ejecuta python run_all.py)")
    return DecisionSupportSystem.cargar()


# ---------------------------------------------------------------------------
# Campos y validación
# ---------------------------------------------------------------------------
def test_campos_y_obligatorios():
    assert [c.nombre for c in CAMPOS] == VARIABLES
    ob = campos_obligatorios(VARIABLES_MODELO)
    assert ob == ["age"] + VARIABLES_MODELO[:2] + [
        "chol",
        "thalach",
        "exang",
        "oldpeak",
        "slope",
        "ca",
        "thal",
    ]
    assert set(VARIABLES) - set(ob) == {"trestbps", "fbs", "restecg"}


def test_formulario_valido_con_opcionales_vacios_y_coma_decimal():
    p, errores = validar_formulario(FORMULARIO_OK, campos_obligatorios(VARIABLES_MODELO))
    assert errores == []
    assert p["oldpeak"] == pytest.approx(2.2) and p["age"] == 58 and p["sex"] == 1
    assert p["cp"] == 4 and p["ca"] == 1 and p["thal"] == 7
    assert p["trestbps"] is None and p["fbs"] is None and p["restecg"] is None


@pytest.mark.parametrize(
    "cambio, fragmento",
    [
        ({"age": ""}, "«Edad» es obligatorio"),
        ({"thal": ""}, "es obligatorio"),
        ({"chol": "abc"}, "no es un número"),
        ({"age": "58.5"}, "número entero"),
        ({"thalach": "400"}, "debe estar entre"),
        ({"sex": "Otro"}, "opción no válida"),
    ],
)
def test_formulario_detecta_errores(cambio, fragmento):
    _, errores = validar_formulario(
        {**FORMULARIO_OK, **cambio}, campos_obligatorios(VARIABLES_MODELO)
    )
    assert any(fragmento in e for e in errores), errores


def test_opcional_vacio_no_es_error():
    _, errores = validar_formulario(
        {**FORMULARIO_OK, "trestbps": "", "fbs": ""}, campos_obligatorios(VARIABLES_MODELO)
    )
    assert errores == []


def test_todas_las_acciones_tienen_texto_legible():
    acciones = {
        r["entonces"]["accion_final"]
        for r in SistemaExperto().reglas
        if "accion_final" in r["entonces"]
    }
    assert acciones <= set(TEXTO_ACCION)


def test_valores_legibles():
    assert valor_legible("sex", 1) == "Hombre"
    assert valor_legible("thal", 7) == "7 - Defecto reversible"
    assert valor_legible("chol", 270) == "270 mg/dl"
    assert valor_legible("trestbps", None) == "sin dato"
    assert nombre_informe().startswith("Analisis_SISTD_") and nombre_informe().endswith(".docx")


def test_carpeta_word_configurada():
    assert cargar_config()["informes"]["carpeta_word"] == r"C:\Users\Merly\OneDrive\Documentos"


# ---------------------------------------------------------------------------
# Informe en Word
# ---------------------------------------------------------------------------
def test_informe_word_solo_informacion_clinica(dss, tmp_path):
    import re

    from docx import Document

    ob = campos_obligatorios(dss.variables)
    paciente, _ = validar_formulario(FORMULARIO_OK, ob)
    resultado = dss.predict_case(paciente)
    ruta = generar_informe_word(paciente, resultado, ob, tmp_path / "sub" / "informe.docx")
    assert ruta.exists() and ruta.stat().st_size > 10_000
    doc = Document(ruta)
    parrafos = [p.text for p in doc.paragraphs]
    celdas = [c.text for t in doc.tables for fila in t.rows for c in fila.cells]
    todo = "\n".join(parrafos + celdas)
    s = resumen_analisis(paciente, resultado, ob)
    # Información clínica presente
    assert s["nivel"] in celdas and s["texto_accion"] in celdas
    assert all(c.etiqueta in celdas for c in CAMPOS)  # los 13 datos
    assert "Colesterol total de 270 mg/dl: alto." in parrafos
    assert any(p.startswith("Factores de riesgo cardiovascular presentes") for p in parrafos)
    # Sin detalles técnicos del procedimiento
    assert parrafos.count(AVISO_LEGAL) == 1  # solo al inicio
    for prohibido in (
        "Bandas",
        "incierto <",
        "Razonamiento",
        "traza",
        "Sobre este análisis",
        "etapa",
        "Obligatorio",
        "Opcional",
        "por_verificar",
        "decision_de_diseno",
    ):
        assert prohibido not in todo, prohibido
    assert not re.search(r"\b[VDC]\d{2}\b", todo)  # códigos de reglas


def test_hallazgos_con_valores_del_paciente(dss):
    ob = campos_obligatorios(dss.variables)
    paciente, _ = validar_formulario(FORMULARIO_OK, ob)
    h = hallazgos_clinicos(paciente, dss.predict_case(paciente))
    assert "Edad de 58 años: factor de riesgo cardiovascular." in h
    assert "Angina durante el ejercicio: prueba de esfuerzo positiva." in h
    assert any("Depresión del ST de 2.2 mm" in x for x in h)
    assert any("1 vaso principal con lesión visible" in x for x in h)
    assert not any("[" in x for x in h)  # sin códigos


# ---------------------------------------------------------------------------
# Ventana (requiere pantalla)
# ---------------------------------------------------------------------------
@pytest.fixture
def app(dss):
    tk = pytest.importorskip("tkinter")
    try:
        prueba = tk.Tk()
        prueba.destroy()
    except tk.TclError:
        pytest.skip("No hay pantalla disponible para Tkinter")
    from src.gui import AplicacionSISTD

    respuestas = {"confirmar": True}
    ventana = AplicacionSISTD(dss=dss, confirmar=lambda t, m: respuestas["confirmar"])
    ventana.withdraw()
    ventana.respuestas = respuestas
    yield ventana
    ventana.destroy()


def test_ventana_marca_obligatorios_y_opcionales(app):
    from tkinter import ttk

    marcas = [
        w.cget("text")
        for w in app.winfo_children()[1].winfo_children()[0].winfo_children()
        if isinstance(w, ttk.Label)
    ]
    assert marcas.count("● Obligatorio") == 10 and marcas.count("○ Opcional") == 3
    assert str(app.boton_word.cget("state")) == "disabled"
    textos = [e.cget("text") for e in app.etiquetas.values()]
    assert "Edad" in textos and "Colesterol sérico total" in textos
    unidades = [
        w.cget("text")
        for w in _todas_las_etiquetas(app)
        if str(w.cget("style")) == "Unidad.TLabel"
    ]
    assert unidades == ["años", "mm Hg", "mg/dl", "lpm", "mm"]  # junto a cada casilla
    assert not any("dataset" in str(w.cget("text")) for w in _todas_las_etiquetas(app))


def _todas_las_etiquetas(widget):
    from tkinter import ttk

    for hijo in widget.winfo_children():
        if isinstance(hijo, ttk.Label):
            yield hijo
        yield from _todas_las_etiquetas(hijo)


def test_ventana_analiza_tras_confirmar_y_genera_word(app, tmp_path):
    from src.gui import EJEMPLO

    app.establecer_valores(EJEMPLO)
    r = app.analizar()
    assert r is not None and r["ml_level"] == "alto"
    contenido = app.texto.get("1.0", "end")
    assert "ALTO" in contenido and "Recomendación" in contenido and "Hallazgos" in contenido
    for prohibido in ("Bandas", "Reglas aplicadas", "AVISO", "[D", "Las reglas usaron"):
        assert prohibido not in contenido, prohibido
    assert str(app.boton_word.cget("state")) == "normal"
    ruta = app.generar_word(tmp_path / "informe.docx", avisar=False)
    assert ruta.exists()


def test_ventana_no_analiza_si_no_se_confirma(app):
    from src.gui import EJEMPLO

    app.respuestas["confirmar"] = False
    app.establecer_valores(EJEMPLO)
    assert app.analizar() is None and app.resultado is None
    assert str(app.boton_word.cget("state")) == "disabled"


def test_ventana_marca_errores_sin_analizar(app, monkeypatch):
    import src.gui as gui

    mensajes = []
    monkeypatch.setattr(gui.messagebox, "showerror", lambda t, m, **k: mensajes.append(m))
    app.establecer_valores({"age": "52", "chol": "abc"})
    assert app.analizar() is None
    assert "obligatorio" in mensajes[0] and "no es un número" in mensajes[0]
    assert str(app.etiquetas["chol"].cget("style")) == "CampoError.TLabel"
    assert str(app.etiquetas["age"].cget("style")) == "Campo.TLabel"
