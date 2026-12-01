"""Pruebas de F5: integración de los tres módulos (DecisionSupportSystem),
predicciones de test congeladas, E7/E8 y main.py.

Se entrena un sistema en modo rápido escribiendo en un directorio temporal
(no toca los resultados finales).
"""

import copy
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from src import evaluation as ev
from src import experimentos as ex
from src.pipeline import DecisionSupportSystem, cargar_congeladas
from src.preprocessing import VARIABLES
from src.utils import AVISO_LEGAL, RAIZ_PROYECTO, cargar_config

PACIENTE = {
    "age": 58,
    "sex": 1,
    "cp": 4,
    "trestbps": 150,
    "chol": 270,
    "fbs": 0,
    "restecg": 2,
    "thalach": 128,
    "exang": 1,
    "oldpeak": 2.2,
    "slope": 2,
    "ca": 1,
    "thal": 7,
}
# En Windows, la salida redirigida de Python usa cp1252 si no se fuerza UTF-8
ENTORNO_UTF8 = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
CLAVES_SALIDA = {
    "probabilidad_ml",
    "ml_level",
    "etiqueta_ml",
    "umbrales",
    "modelo",
    "variables_usadas_por_modelo",
    "variables_descartadas_por_ag",
    "variables_descartadas_usadas_por_reglas",
    "calidad_datos",
    "reglas_disparadas",
    "regla_ganadora",
    "validacion_ml",
    "accion_final",
    "hallazgos_secundarios",
    "notas",
    "advertencias",
    "aviso_legal",
    "explicacion",
}


@pytest.fixture(scope="module")
def entorno(tmp_path_factory):
    base = tmp_path_factory.mktemp("resultados")
    cfg = copy.deepcopy(cargar_config(rapido=True))
    for clave in ("tablas", "figuras", "modelos"):
        cfg["rutas"][clave] = str(base / clave)
    datos = ex.preparar_datos(cfg)
    dss = DecisionSupportSystem(cfg).fit(datos["X_train"], datos["y_train"])
    ex.e5_comparacion_seleccion(datos, cfg, dss.eleccion, dss.solucion_ag)
    return cfg, datos, dss


# ---------------------------------------------------------------------------
# predict_case
# ---------------------------------------------------------------------------
def test_predict_case_salida_completa(entorno):
    _, _, dss = entorno
    r = dss.predict_case(PACIENTE)
    assert CLAVES_SALIDA <= set(r)
    assert 0 <= r["probabilidad_ml"] <= 1
    assert r["ml_level"] == ev.nivel_ml(r["probabilidad_ml"], dss.t_low, dss.t_high)
    assert r["etiqueta_ml"] == int(r["probabilidad_ml"] >= dss.t_low)
    assert r["validacion_ml"] in {"CONFIRMADA", "CUESTIONADA", "NO_CONCLUYENTE"}
    assert r["accion_final"] and r["regla_ganadora"]
    assert r["aviso_legal"] == AVISO_LEGAL and AVISO_LEGAL in r["explicacion"]
    assert r["variables_usadas_por_modelo"] == dss.variables
    assert set(r["variables_usadas_por_modelo"]) | set(r["variables_descartadas_por_ag"]) == set(
        VARIABLES
    )
    assert [t["orden"] for t in r["reglas_disparadas"]] == list(
        range(1, len(r["reglas_disparadas"]) + 1)
    )


def test_predict_case_determinista(entorno):
    _, _, dss = entorno
    assert dss.predict_case(PACIENTE) == dss.predict_case(dict(reversed(list(PACIENTE.items()))))


def test_predict_case_con_faltantes(entorno):
    _, _, dss = entorno
    incompleto = {k: v for k, v in PACIENTE.items() if k not in ("ca", "chol")}
    r = dss.predict_case(incompleto)
    assert r["calidad_datos"]["variables_faltantes"] == ["chol", "ca"]
    assert r["calidad_datos"]["imputed_count"] == 2
    assert "VERIFICAR_CALIDAD_DE_DATOS" in r["notas"]
    assert "V02" in [t["id"] for t in r["reglas_disparadas"]]
    vacio = dss.predict_case({})  # todo faltante: sigue respondiendo
    assert vacio["accion_final"] and vacio["calidad_datos"]["imputed_count"] == 13


def test_motor_recibe_valores_crudos_y_variables_descartadas(entorno):
    _, _, dss = entorno
    r = dss.predict_case(dict(PACIENTE, trestbps=260, fbs=1))
    ids = [t["id"] for t in r["reglas_disparadas"]]
    assert "V01" in ids and "D08" in ids  # 260 crudo (no recortado) y fbs crudo
    # Una variable que el AG descartó sigue llegando al motor de reglas
    descartada = next(
        v
        for v in ("age", "trestbps", "fbs", "chol")
        if v in dss.predict_case(PACIENTE)["variables_descartadas_por_ag"]
    )
    r2 = dss.predict_case(dict(PACIENTE, age=70, sex=1, trestbps=150, fbs=1, chol=260))
    assert descartada in r2["variables_descartadas_usadas_por_reglas"]


def test_claves_desconocidas_generan_advertencia(entorno):
    _, _, dss = entorno
    r = dss.predict_case(dict(PACIENTE, colesterol_hdl=40))
    assert any("colesterol_hdl" in a for a in r["advertencias"])


def test_guardar_y_cargar_da_la_misma_prediccion(entorno):
    cfg, _, dss = entorno
    cargado = DecisionSupportSystem.cargar(cfg)
    assert cargado.predict_case(PACIENTE) == dss.predict_case(PACIENTE)


# ---------------------------------------------------------------------------
# Test congelado, E7 y E8
# ---------------------------------------------------------------------------
def test_evaluate_congela_y_e7_e8_no_vuelven_a_predecir(entorno, monkeypatch):
    cfg, datos, dss = entorno
    cong = dss.evaluate(
        datos["X_train"], datos["y_train"], datos["X_test"], datos["y_test"], datos["crudo"]
    )
    assert len(cong) == len(datos["y_test"]) == 61
    assert set(cong["fila_csv"]) == set(datos["X_test"].index)

    # A partir de aquí, cualquier intento de predecir con el modelo falla:
    def prohibido(*a, **k):
        raise AssertionError("E7/E8 no deben volver a predecir el test")

    monkeypatch.setattr(DecisionSupportSystem, "probabilidad", prohibido)
    monkeypatch.setattr(DecisionSupportSystem, "predict_case", prohibido)

    r7 = ex.e7_sistema_integrado(datos, cfg)
    r8 = ex.e8_test_final(datos, cfg)
    leidas, _ = cargar_congeladas(cfg)
    # Las métricas de E8 coinciden con las recalculadas del archivo congelado
    m = r8["metricas"].set_index(["modelo", "metrica"])
    rec = ev.metricas_clasificacion(leidas["y_real"], leidas["etiqueta_final"], leidas["p_final"])
    for metrica, valor in rec.items():
        assert m.loc[("final_t_low", metrica), "valor"] == pytest.approx(valor)
    assert (m["ic_inf"] <= m["valor"] + 1e-12).all() and (m["valor"] <= m["ic_sup"] + 1e-12).all()
    # E7: los conteos cuadran con el test
    assert r7["test"]["carga"].iloc[0]["casos"] == 61
    assert r7["test"]["tabla"]["n"].sum() == 61
    fn = ((leidas["y_real"] == 1) & (leidas["etiqueta_final"] == 0)).sum()
    assert r7["test"]["errores"].iloc[0]["n"] == fn
    # Por sexo: los dos subgrupos suman el test
    n_sexo = r8["por_sexo"].drop_duplicates("sexo")["n"].sum()
    assert n_sexo == 61


# ---------------------------------------------------------------------------
# main.py
# ---------------------------------------------------------------------------
def test_main_demo_imprime_recomendacion_y_aviso():
    modelo = RAIZ_PROYECTO / "results" / "rapido" / "models" / "modelo_final.joblib"
    if not modelo.exists():
        pytest.skip("Ejecuta antes: python run_all.py --fast")
    salida = subprocess.run(
        [sys.executable, "main.py", "--demo", "--fast"],
        cwd=RAIZ_PROYECTO,
        capture_output=True,
        env=ENTORNO_UTF8,
        text=True,
        encoding="utf-8",
        timeout=120,
    )
    assert salida.returncode == 0, salida.stderr
    for texto in ("ACCIÓN FINAL", "VALIDACIÓN DEL ML", "Traza del sistema experto", "AVISO"):
        assert texto in salida.stdout


def test_main_patient_json(tmp_path):
    modelo = RAIZ_PROYECTO / "results" / "rapido" / "models" / "modelo_final.joblib"
    if not modelo.exists():
        pytest.skip("Ejecuta antes: python run_all.py --fast")
    archivo = tmp_path / "p.json"
    archivo.write_text(json.dumps([PACIENTE, dict(PACIENTE, ca=None)]), encoding="utf-8")
    salida = subprocess.run(
        [sys.executable, "main.py", "--patient", str(archivo), "--json", "--fast"],
        cwd=RAIZ_PROYECTO,
        capture_output=True,
        env=ENTORNO_UTF8,
        text=True,
        encoding="utf-8",
        timeout=120,
    )
    assert salida.returncode == 0, salida.stderr
    assert salida.stdout.count('"accion_final"') == 2
