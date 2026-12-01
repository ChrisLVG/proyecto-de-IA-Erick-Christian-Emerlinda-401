"""Pruebas de F4: sistema experto (motor de dos etapas + rules.json).

Pruebas obligatorias del enunciado:
 (1) cobertura total: ml_level x rf_any x rf_multiple x stress_positive x
     imaging_signal -> SIEMPRE hay accion_final y validacion_ml;
 (2) una conclusión con "= false" no se dispara antes de que termine la etapa 1;
 (3) traza determinista;
 (4) cada operador, incluidos anidamiento y count_true_gte;
 (5) el motor usa valores crudos y no los recortados por el IQR.
Además: validación del esquema de rules.json y monotonía de la etapa 1.
"""

import copy
import itertools
import json

import numpy as np
import pytest

from src.expert_system import NOTA_CALIDAD, ErrorBaseConocimiento, SistemaExperto, validar_base
from src.preprocessing import (
    CONTINUAS,
    VARIABLES,
    build_pipeline,
    cargar_dataset_crudo,
    dividir_train_test,
    tipar_dataset,
)
from src.utils import cargar_config, ruta_absoluta

NIVELES = ("bajo", "incierto", "alto")
PACIENTE_BASE = {  # valores "normales": no dispara factores ni hallazgos
    "age": 40,
    "sex": 0,
    "cp": 3,
    "trestbps": 115,
    "chol": 180,
    "fbs": 0,
    "restecg": 0,
    "thalach": 175,
    "exang": 0,
    "oldpeak": 0.0,
    "slope": 1,
    "ca": 0,
    "thal": 3,
}


@pytest.fixture(scope="module")
def se():
    return SistemaExperto()


@pytest.fixture(scope="module")
def base_json():
    with open(ruta_absoluta("knowledge/rules.json"), encoding="utf-8") as f:
        return json.load(f)


def _esperado(nivel, rf_any, rf_multiple, stress, imaging):
    """Tabla de verdad de las conclusiones (prioridades del enunciado)."""
    if nivel == "alto":
        return ("C01", "CONFIRMADA") if (rf_any or stress or imaging) else ("C05", "CUESTIONADA")
    if nivel == "incierto":
        return "C02", "NO_CONCLUYENTE"
    if stress or imaging:
        return "C03", "CUESTIONADA"
    if rf_multiple:
        return "C04", "CUESTIONADA"
    return "C06", "CONFIRMADA"


# ---------------------------------------------------------------------------
# (1) Cobertura total de combinaciones
# ---------------------------------------------------------------------------
def test_cobertura_total_de_combinaciones(se):
    combinaciones = list(itertools.product(NIVELES, *[(False, True)] * 4))
    assert len(combinaciones) == 48
    for nivel, rf_any, rf_multiple, stress, imaging in combinaciones:
        hechos = {v: None for v in VARIABLES}
        hechos.update(
            ml_level=nivel,
            imputed_count=0,
            rf_any=rf_any,
            rf_multiple=rf_multiple,
            stress_positive=stress,
            imaging_signal=imaging,
        )
        r = se.inferir(hechos)
        assert r["accion_final"] and r["validacion_ml"] in {
            "CONFIRMADA",
            "CUESTIONADA",
            "NO_CONCLUYENTE",
        }
        assert (r["regla_ganadora"], r["validacion_ml"]) == _esperado(
            nivel, rf_any, rf_multiple, stress, imaging
        ), (nivel, rf_any, rf_multiple, stress, imaging)
        assert "DESCART" not in r["accion_final"]  # nunca un descarte


def test_red_de_seguridad_c99(se):
    r = se.inferir({"ml_level": None, "imputed_count": 0})
    assert r["regla_ganadora"] == "C99" and r["validacion_ml"] == "NO_CONCLUYENTE"
    # Si otra conclusión gana, C99 no aparece ni como hallazgo secundario
    r2 = se.evaluar_paciente(PACIENTE_BASE, "incierto", 0)
    assert "C99" not in [h["id"] for h in r2["hallazgos_secundarios"]]


def test_ninguna_regla_emite_descarte(base_json):
    for r in base_json["reglas"]:
        if r["tipo"] == "conclusion":
            assert "DESCART" not in r["entonces"]["accion_final"]


# ---------------------------------------------------------------------------
# (2) Negación solo después del punto fijo
# ---------------------------------------------------------------------------
def test_c06_no_se_dispara_si_la_derivacion_aserta_stress(se):
    paciente = dict(PACIENTE_BASE, exang=1)  # D12 => stress_positive (en etapa 1)
    r = se.evaluar_paciente(paciente, "bajo", 0)
    ids = [t["id"] for t in r["traza"]]
    assert "D12" in ids and "C06" not in ids
    assert r["regla_ganadora"] == "C03" and r["validacion_ml"] == "CUESTIONADA"
    etapas = [t["etapa"] for t in r["traza"]]
    assert etapas == sorted(etapas)  # toda la etapa 1 antes que la 2


def test_negacion_tras_cadena_larga_de_derivaciones(base_json):
    """Cadena x -> f1 -> f2 -> f3 con prioridades bajas: la conclusión que exige
    f3 = false no debe dispararse aunque f3 se aserte en la última iteración."""
    base = copy.deepcopy(base_json)
    base["reglas"] = [
        {
            "id": "D91",
            "tipo": "derivacion",
            "prioridad": 1,
            "si": {"hecho": "x", "op": "gte", "valor": 1},
            "entonces": {"asertar": {"f1": True}},
            "fuente": "S6",
            "estado_verificacion": "decision_de_diseno",
            "explicacion": "x",
        },
        {
            "id": "D92",
            "tipo": "derivacion",
            "prioridad": 1,
            "si": {"hecho": "f1", "op": "eq", "valor": True},
            "entonces": {"asertar": {"f2": True}},
            "fuente": "S6",
            "estado_verificacion": "decision_de_diseno",
            "explicacion": "x",
        },
        {
            "id": "D93",
            "tipo": "derivacion",
            "prioridad": 1,
            "si": {"hecho": "f2", "op": "eq", "valor": True},
            "entonces": {"asertar": {"f3": True}},
            "fuente": "S6",
            "estado_verificacion": "decision_de_diseno",
            "explicacion": "x",
        },
        {
            "id": "C91",
            "tipo": "conclusion",
            "prioridad": 100,
            "si": {"hecho": "f3", "op": "eq", "valor": False},
            "entonces": {"accion_final": "NEGACION_PREMATURA", "validacion_ml": "CONFIRMADA"},
            "fuente": "S6",
            "estado_verificacion": "decision_de_diseno",
            "explicacion": "x",
        },
        {
            "id": "C92",
            "tipo": "conclusion",
            "prioridad": 50,
            "si": {"hecho": "f3", "op": "eq", "valor": True},
            "entonces": {"accion_final": "CORRECTA", "validacion_ml": "CONFIRMADA"},
            "fuente": "S6",
            "estado_verificacion": "decision_de_diseno",
            "explicacion": "x",
        },
    ]
    r = SistemaExperto(base=base).inferir({"x": 5})
    assert r["iteraciones_etapa_1"] == 3
    assert r["accion_final"] == "CORRECTA"
    assert "C91" not in [t["id"] for t in r["traza"]]


@pytest.mark.parametrize(
    "condicion",
    [
        {"hecho": "rf_bp", "op": "ne", "valor": True},
        {"hecho": "rf_bp", "op": "eq", "valor": False},
        {
            "any": [
                {"hecho": "age", "op": "gt", "valor": 1},
                {"hecho": "rf_bp", "op": "eq", "valor": False},
            ]
        },
    ],
)
def test_etapa_1_rechaza_negacion(base_json, condicion):
    base = copy.deepcopy(base_json)
    base["reglas"][2]["si"] = condicion  # D01
    with pytest.raises(ErrorBaseConocimiento, match="etapa 1"):
        validar_base(base)


def test_etapa_1_no_puede_asertar_false(base_json):
    base = copy.deepcopy(base_json)
    base["reglas"][2]["entonces"]["asertar"]["rf_bp"] = False
    with pytest.raises(ErrorBaseConocimiento, match="asertar false"):
        validar_base(base)


# ---------------------------------------------------------------------------
# (3) Traza determinista
# ---------------------------------------------------------------------------
def test_traza_determinista(se):
    paciente = {
        "age": 63,
        "sex": 1,
        "cp": 1,
        "trestbps": 145,
        "chol": 233,
        "fbs": 1,
        "restecg": 2,
        "thalach": 150,
        "exang": 0,
        "oldpeak": 2.3,
        "slope": 3,
        "ca": 0,
        "thal": 6,
    }
    r1 = se.evaluar_paciente(paciente, "bajo", 0)
    r2 = SistemaExperto().evaluar_paciente(dict(reversed(list(paciente.items()))), "bajo", 0)
    assert r1["traza"] == r2["traza"]
    assert [t["orden"] for t in r1["traza"]] == list(range(1, len(r1["traza"]) + 1))
    assert len({t["id"] for t in r1["traza"]}) == len(r1["traza"])  # refractariedad
    for t in r1["traza"]:
        assert t["fuente"].startswith("S") and t["explicacion"]


# ---------------------------------------------------------------------------
# (4) Operadores
# ---------------------------------------------------------------------------
MT = {"a": 3.0, "b": True, "c": "alto", "d": None, "e": 5, "t1": True, "t2": True, "t3": False}


@pytest.mark.parametrize(
    "cond, esperado",
    [
        ({"hecho": "a", "op": "eq", "valor": 3}, True),  # 3.0 == 3
        ({"hecho": "a", "op": "eq", "valor": 4}, False),
        ({"hecho": "b", "op": "eq", "valor": 1}, False),  # bool no es número
        ({"hecho": "b", "op": "eq", "valor": True}, True),
        ({"hecho": "c", "op": "eq", "valor": "alto"}, True),
        ({"hecho": "a", "op": "ne", "valor": 4}, True),
        ({"hecho": "a", "op": "ne", "valor": 3}, False),
        ({"hecho": "a", "op": "lt", "valor": 3}, False),
        ({"hecho": "a", "op": "lte", "valor": 3}, True),
        ({"hecho": "a", "op": "gt", "valor": 2.99}, True),
        ({"hecho": "a", "op": "gte", "valor": 3}, True),
        ({"hecho": "c", "op": "gt", "valor": 1}, False),  # texto no se ordena
        ({"hecho": "a", "op": "in", "valor": [6, 7, 3]}, True),
        ({"hecho": "a", "op": "in", "valor": [6, 7]}, False),
        ({"hecho": "d", "op": "eq", "valor": 1}, False),  # faltante => falso
        ({"hecho": "d", "op": "ne", "valor": 1}, False),
        ({"hecho": "no_existe", "op": "lt", "valor": 1}, False),
        ({"all": []}, True),
        (
            {
                "all": [
                    {"hecho": "a", "op": "eq", "valor": 3},
                    {"hecho": "e", "op": "gt", "valor": 4},
                ]
            },
            True,
        ),
        (
            {
                "all": [
                    {"hecho": "a", "op": "eq", "valor": 3},
                    {"hecho": "e", "op": "gt", "valor": 5},
                ]
            },
            False,
        ),
        (
            {
                "any": [
                    {"hecho": "a", "op": "eq", "valor": 9},
                    {"hecho": "e", "op": "lte", "valor": 5},
                ]
            },
            True,
        ),
        (
            {
                "any": [
                    {"all": [{"hecho": "a", "op": "eq", "valor": 9}]},
                    {
                        "all": [
                            {"hecho": "c", "op": "eq", "valor": "alto"},
                            {"any": [{"hecho": "e", "op": "eq", "valor": 5}]},
                        ]
                    },
                ]
            },
            True,
        ),
        ({"op": "count_true_gte", "hechos": ["t1", "t2", "t3"], "valor": 2}, True),
        (
            {"op": "count_true_gte", "hechos": ["t1", "t3", "a"], "valor": 2},
            False,
        ),  # 3.0 no es True
    ],
)
def test_operadores(se, cond, esperado):
    assert se.evaluar(cond, MT) is esperado


@pytest.mark.parametrize(
    "variable, valores, hecho",
    [
        ("trestbps", [119.9, 120, 129.99, 130, 139.9, 140, 200], "bp_cat"),
        ("chol", [199.9, 200, 239.99, 240, 564], "chol_cat"),
        ("oldpeak", [0.0, 0.99, 1.0, 1.99, 2.0, 6.2], "st_dep"),
    ],
)
def test_rangos_sin_huecos_ni_solapes(se, variable, valores, hecho):
    for v in valores:
        r = se.evaluar_paciente(dict(PACIENTE_BASE, **{variable: v}), "bajo", 0)
        reglas_hecho = [t for t in r["traza"] if hecho in t.get("asertados", {})]
        assert len(reglas_hecho) == 1, (variable, v)


def test_hechos_derivados_y_d15_anidado(se):
    h = se.construir_hechos(dict(PACIENTE_BASE, age=60, thalach=100), "bajo", 0)
    assert h["hr_pct_pred"] == pytest.approx(100 / 160)
    r = se.inferir(h)
    assert r["hechos_finales"]["hr_response"] == "reducida"
    for sexo, edad, esperado in [(1, 45, True), (1, 44, False), (0, 54, False), (0, 55, True)]:
        rr = se.evaluar_paciente(dict(PACIENTE_BASE, sex=sexo, age=edad), "bajo", 0)
        assert rr["hechos_finales"]["rf_age"] is esperado
    assert "hr_pct_pred" not in se.construir_hechos(dict(PACIENTE_BASE, age=None), "bajo", 0)


def test_nota_calidad_de_datos(se):
    assert se.evaluar_paciente(PACIENTE_BASE, "bajo", 0)["notas"] == []
    r = se.evaluar_paciente(dict(PACIENTE_BASE, ca=None), "bajo", 1)
    assert NOTA_CALIDAD in r["notas"] and r["accion_final"]  # no sustituye la acción
    r = se.evaluar_paciente(dict(PACIENTE_BASE, chol=650), "bajo", 0)
    assert r["hechos_finales"]["dato_atipico"] is True and NOTA_CALIDAD in r["notas"]


# ---------------------------------------------------------------------------
# (5) El motor usa valores CRUDOS (no recortados por IQR)
# ---------------------------------------------------------------------------
def test_motor_usa_valores_crudos_y_no_los_recortados():
    cfg = cargar_config(rapido=True)
    X, y = tipar_dataset(cargar_dataset_crudo())
    X_tr, _, y_tr, _ = dividir_train_test(X, y, cfg)
    from src.models import crear_modelo

    pipe = build_pipeline(crear_modelo("logreg", cfg), VARIABLES).fit(X_tr, y_tr)
    rec = pipe.named_steps["preproc"].named_transformers_["continuas"].named_steps["recortar_iqr"]
    lim_sup = dict(zip(CONTINUAS, rec.limite_superior_))

    paciente = dict(PACIENTE_BASE, trestbps=260, chol=564)
    original = dict(paciente)
    se = SistemaExperto()
    hechos = se.construir_hechos(paciente, "bajo", 0)
    assert paciente == original  # no muta la entrada
    assert hechos["trestbps"] == 260 and hechos["chol"] == 564  # crudos
    assert lim_sup["trestbps"] < 250 and lim_sup["chol"] < 564  # el IQR los recortaría
    r = se.inferir(hechos)
    # Con el valor recortado (< 250) V01 NO se dispararía; con el crudo sí
    assert "V01" in [t["id"] for t in r["traza"]]
    assert r["hechos_finales"]["chol_cat"] == "alto"
    # Y un faltante NO se imputa en el motor: queda como None
    h2 = se.construir_hechos(dict(PACIENTE_BASE, ca=np.nan), "bajo", 1)
    assert h2["ca"] is None


# ---------------------------------------------------------------------------
# Esquema de rules.json
# ---------------------------------------------------------------------------
def test_rules_json_valido_y_completo(base_json):
    validar_base(base_json)
    ids = [r["id"] for r in base_json["reglas"]]
    esperados = (
        ["V01", "V02"]
        + [f"D{i:02d}" for i in range(1, 20)]
        + [f"C{i:02d}" for i in range(1, 7)]
        + ["C99"]
    )
    assert ids == esperados
    prioridades = {r["id"]: r["prioridad"] for r in base_json["reglas"]}
    assert prioridades["C01"] == 100 and prioridades["C02"] == 95 and prioridades["C03"] == 90
    assert prioridades["C04"] == 85 and prioridades["C05"] == 80 and prioridades["C06"] == 50
    assert prioridades["C99"] == 1 and prioridades["V01"] == prioridades["V02"] == 90
    assert set(base_json["metadata"]["fuentes"]) == {f"S{i}" for i in range(1, 7)}


@pytest.mark.parametrize(
    "romper, mensaje",
    [
        (lambda b: b["reglas"][0].pop("explicacion"), "Esquema"),
        (lambda b: b["reglas"][0].update(tipo="heuristica"), "Esquema"),
        (lambda b: b["reglas"][2]["si"]["all"][0].update(op="like"), "Esquema"),
        (
            lambda b: b["reglas"][18]["si"]["all"][0].update(valor=6),
            "Esquema",
        ),  # D17: 'in' sin lista
        (lambda b: b["reglas"][21]["entonces"].update(validacion_ml="DESCARTADA"), "Esquema"),
        (lambda b: b["reglas"][1].update(id="V01"), "duplicado"),
        (lambda b: b["reglas"][1].update(fuente="S9"), "fuente"),
        (
            lambda b: b["reglas"].__setitem__(21, {**b["reglas"][21], "tipo": "derivacion"}),
            "conclusiones",
        ),
    ],
)
def test_esquema_rechaza_bases_invalidas(base_json, romper, mensaje):
    base = copy.deepcopy(base_json)
    romper(base)
    with pytest.raises(ErrorBaseConocimiento, match=mensaje):
        validar_base(base)
