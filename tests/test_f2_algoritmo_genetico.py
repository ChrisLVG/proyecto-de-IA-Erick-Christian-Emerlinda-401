"""Pruebas de F2: operadores del AG, reproducibilidad con semilla fija,
fitness determinista con folds fijos, caché y filtro univariado sin fuga.
"""

import numpy as np
import pandas as pd
import pytest

from src.genetic_algorithm import (
    N_GENES,
    AlgoritmoGenetico,
    FiltroInfoMutua,
    FitnessF1,
    cromosoma_a_texto,
    cromosoma_a_variables,
    variables_a_cromosoma,
)
from src.models import crear_modelo
from src.preprocessing import (
    VARIABLES,
    build_pipeline,
    cargar_dataset_crudo,
    dividir_train_test,
    tipar_dataset,
)
from src.utils import cargar_config

# Fitness "de juguete" determinista: premia parecerse a un objetivo conocido
OBJETIVO = np.array([1, 0, 1, 0, 0, 0, 0, 1, 1, 1, 0, 1, 1], dtype=np.int8)


class FitnessJuguete:
    def __init__(self):
        self.vistos = []

    def __call__(self, crom):
        self.vistos.append(np.array(crom).copy())
        return float((np.asarray(crom) == OBJETIVO).mean())


@pytest.fixture(scope="module")
def cfg():
    return cargar_config(rapido=True)


@pytest.fixture(scope="module")
def train(cfg):
    X, y = tipar_dataset(cargar_dataset_crudo())
    X_tr, _, y_tr, _ = dividir_train_test(X, y, cfg)
    return X_tr, y_tr


# ---------------------------------------------------------------------------
# Representación y operadores
# ---------------------------------------------------------------------------
def test_ida_y_vuelta_cromosoma_variables():
    vs = ["age", "cp", "thal"]
    crom = variables_a_cromosoma(vs)
    assert len(crom) == N_GENES == 13 and crom.sum() == 3
    assert cromosoma_a_variables(crom) == vs
    assert cromosoma_a_texto(crom) == "1010000000001"


def test_reparacion_garantiza_minimo_de_variables():
    ag = AlgoritmoGenetico(FitnessJuguete(), min_activas=3, semilla=0)
    for crom in [np.zeros(13, np.int8), np.eye(13, dtype=np.int8)[4]]:
        reparado = ag.reparar(crom)
        assert reparado.sum() == 3
        assert np.all(reparado >= crom)  # solo activa, nunca desactiva


def test_cruce_uniforme_hereda_genes_de_los_padres():
    ag = AlgoritmoGenetico(FitnessJuguete(), prob_cruce=1.0, semilla=1)
    p1, p2 = np.ones(13, np.int8), np.zeros(13, np.int8)
    h1, h2 = ag.cruce_uniforme(p1, p2)
    assert np.all(h1 + h2 == 1)  # cada gen viene de un padre distinto
    ag_sin = AlgoritmoGenetico(FitnessJuguete(), prob_cruce=0.0, semilla=1)
    h1, h2 = ag_sin.cruce_uniforme(p1, p2)
    assert np.array_equal(h1, p1) and np.array_equal(h2, p2)


def test_mutacion_extremos():
    crom = OBJETIVO.copy()
    assert np.array_equal(AlgoritmoGenetico(FitnessJuguete(), prob_mutacion=0.0).mutar(crom), crom)
    assert np.array_equal(
        AlgoritmoGenetico(FitnessJuguete(), prob_mutacion=1.0).mutar(crom), 1 - crom
    )
    assert AlgoritmoGenetico(FitnessJuguete()).prob_mutacion == pytest.approx(1 / 13)


def test_torneo_devuelve_el_mejor_de_los_elegidos():
    ag = AlgoritmoGenetico(FitnessJuguete(), torneo_k=5, semilla=0)
    pob = np.eye(5, 13, dtype=np.int8)
    apt = np.array([0.1, 0.9, 0.3, 0.2, 0.5])
    assert np.array_equal(ag.torneo(pob, apt), pob[1])  # k = tamaño => siempre el mejor


# ---------------------------------------------------------------------------
# Comportamiento global del AG
# ---------------------------------------------------------------------------
def test_ag_reproducible_con_semilla_fija():
    r1 = AlgoritmoGenetico(FitnessJuguete(), poblacion=12, generaciones=8, semilla=7).ejecutar()
    r2 = AlgoritmoGenetico(FitnessJuguete(), poblacion=12, generaciones=8, semilla=7).ejecutar()
    assert np.array_equal(r1.mejor_cromosoma, r2.mejor_cromosoma)
    pd.testing.assert_frame_equal(r1.historial, r2.historial)


def test_ag_elitismo_y_restriccion_en_toda_la_ejecucion():
    fit = FitnessJuguete()
    r = AlgoritmoGenetico(fit, poblacion=20, generaciones=25, elitismo=2, semilla=3).ejecutar()
    h = r.historial
    assert (np.diff(h["mejor_fitness_global"]) >= 0).all()
    # Con elitismo, el mejor de cada generación nunca empeora
    assert (np.diff(h["mejor_fitness_gen"]) >= -1e-12).all()
    assert all(c.sum() >= 3 for c in fit.vistos)
    assert len(h) == 26  # generación 0 + 25


def test_ag_encuentra_el_optimo_de_un_problema_sencillo():
    r = AlgoritmoGenetico(FitnessJuguete(), poblacion=30, generaciones=40, semilla=0).ejecutar()
    assert r.mejor_fitness == pytest.approx(1.0)
    assert np.array_equal(r.mejor_cromosoma, OBJETIVO)


# ---------------------------------------------------------------------------
# Fitness real: determinista, con folds fijos y caché
# ---------------------------------------------------------------------------
def test_fitness_determinista_folds_fijos_y_cache(train, cfg):
    X, y = train
    modelo = crear_modelo("svm", cfg, C=1.0, gamma=0.01)
    f1 = FitnessF1(X, y, modelo, lambda_pen=0.01, semilla_folds=42)
    f2 = FitnessF1(X, y, modelo, lambda_pen=0.01, semilla_folds=42)
    crom = variables_a_cromosoma(["age", "cp", "thal", "ca", "oldpeak"])
    a, b = f1.evaluar(crom), f2.evaluar(crom)
    assert a == b  # instancias distintas, mismo valor
    for (tr1, va1), (tr2, va2) in zip(f1.splits, f2.splits):
        assert np.array_equal(tr1, tr2) and np.array_equal(va1, va2)
    assert a["fitness"] == pytest.approx(a["f1"] - 0.01 * 5 / 13)
    f1.evaluar(crom)
    assert f1.n_evaluaciones == 1 and f1.n_consultas == 2  # la 2.ª vino de la caché


def test_ag_real_reproducible(train, cfg):
    X, y = train
    modelo = crear_modelo("svm", cfg, C=1.0, gamma=0.01)
    res = []
    for _ in range(2):
        fit = FitnessF1(X, y, modelo, semilla_folds=42)
        res.append(AlgoritmoGenetico(fit, poblacion=6, generaciones=2, semilla=5).ejecutar())
    assert np.array_equal(res[0].mejor_cromosoma, res[1].mejor_cromosoma)
    assert res[0].mejor_fitness == res[1].mejor_fitness


# ---------------------------------------------------------------------------
# Filtro univariado
# ---------------------------------------------------------------------------
def test_filtro_info_mutua_en_pipeline(train, cfg):
    X, y = train
    pipe = build_pipeline(
        crear_modelo("svm", cfg), VARIABLES, paso_previo=FiltroInfoMutua(k=4, semilla=42)
    ).fit(X, y)
    elegidas = pipe.named_steps["filtro"].variables_
    assert len(elegidas) == 4 and set(elegidas) <= set(VARIABLES)
    # El preprocesador solo recibe las 4 variables filtradas
    entrada = pipe.named_steps["preproc"].feature_names_in_
    assert sorted(entrada) == sorted(elegidas)
    assert set(pipe.predict(X.head(10))) <= {0, 1}


def test_filtro_se_ajusta_solo_con_los_datos_de_fit(train):
    """Ajustado sobre dos mitades distintas del train, puede elegir variables
    distintas: depende solo de lo que ve en fit (no hay estado global)."""
    X, y = train
    f_a = FiltroInfoMutua(k=13, semilla=42).fit(X.iloc[:120], y.iloc[:120])
    f_b = FiltroInfoMutua(k=13, semilla=42).fit(X.iloc[120:], y.iloc[120:])
    assert not np.allclose(f_a.puntuaciones_.sort_index(), f_b.puntuaciones_.sort_index())


def test_modo_rapido_no_pisa_resultados_finales():
    normal, rapido = cargar_config(), cargar_config(rapido=True)
    assert rapido["rutas"]["tablas"] == "results/rapido/tables"
    assert normal["rutas"]["tablas"] == "results/tables"
