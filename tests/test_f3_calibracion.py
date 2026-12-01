"""Pruebas de F3: ECE, umbrales t_low / t_high (incluida la activación del
respaldo), niveles de ml_level y modelo calibrado sin fuga.
"""

import inspect

import numpy as np
import pytest
from sklearn.calibration import CalibratedClassifierCV

from src import evaluation as ev
from src.models import construir_calibrado, probabilidades_oof
from src.preprocessing import cargar_dataset_crudo, dividir_train_test, tipar_dataset
from src.utils import cargar_config


@pytest.fixture(scope="module")
def cfg():
    return cargar_config(rapido=True)


@pytest.fixture(scope="module")
def train(cfg):
    X, y = tipar_dataset(cargar_dataset_crudo())
    X_tr, _, y_tr, _ = dividir_train_test(X, y, cfg)
    return X_tr, y_tr


# ---------------------------------------------------------------------------
# ECE
# ---------------------------------------------------------------------------
def test_ece_caso_calculado_a_mano():
    # Bin [0.2,0.3): p=0.25 (x2), y=(0,1) -> |0.5-0.25|=0.25, peso 2/4
    # Bin [0.8,0.9): p=0.85 (x2), y=(1,1) -> |1-0.85|=0.15, peso 2/4
    y = [0, 1, 1, 1]
    p = [0.25, 0.25, 0.85, 0.85]
    assert ev.ece(y, p, 10) == pytest.approx(0.5 * 0.25 + 0.5 * 0.15)


def test_ece_pequeno_si_esta_bien_calibrado():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 20000)
    y = (rng.uniform(0, 1, 20000) < p).astype(int)
    assert ev.ece(y, p) < 0.02
    assert ev.ece(y, np.clip(p * 0.3, 0, 1)) > 0.2  # muy descalibrado


# ---------------------------------------------------------------------------
# Umbrales y bandas
# ---------------------------------------------------------------------------
def _datos_solapados(n=600, semilla=0):
    """Clases con solapamiento moderado (como un modelo real): existe una
    banda incierta entre t_low y t_high."""
    rng = np.random.default_rng(semilla)
    y = rng.integers(0, 2, n)
    p = np.clip(np.where(y == 1, rng.normal(0.62, 0.18, n), rng.normal(0.38, 0.18, n)), 0, 1)
    return y, p


def test_umbrales_cumplen_objetivos_y_son_extremos():
    y, p = _datos_solapados()
    u = ev.calcular_umbrales(y, p, 0.90, 0.85, min_positivos=10)
    assert not u["usa_respaldo"]
    assert u["t_low"] < u["t_high"]
    assert u["recall_en_t_low"] >= 0.90
    assert u["precision_en_t_high"] >= 0.85
    # t_low es el MAYOR umbral con recall >= 0.90: el siguiente valor ya no cumple
    siguiente = np.unique(p)[np.unique(p) > u["t_low"]][0]
    assert ((p >= siguiente) & (y == 1)).sum() / (y == 1).sum() < 0.90
    # t_high es el MENOR umbral con precisión >= 0.85 (y soporte >= 10)
    for t in np.unique(p)[np.unique(p) < u["t_high"]]:
        pred = p >= t
        assert (pred & (y == 1)).sum() / pred.sum() < 0.85
    assert u["n_positivos_en_t_high"] >= 10


def test_respaldo_si_precision_inalcanzable():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 300)
    p = rng.uniform(0, 1, 300)  # sin señal: precisión ~ 0.5
    u = ev.calcular_umbrales(y, p, 0.90, 0.85, min_positivos=10)
    assert u["usa_respaldo"] and "Precisión" in u["motivo_respaldo"]
    assert (u["t_low"], u["t_high"]) == (0.35, 0.65)


def test_soporte_minimo_evita_umbral_decidido_por_un_caso():
    # Sin señal salvo el caso con p máxima, que es positivo
    y = np.array([0, 1] * 50 + [1])
    p = np.concatenate([np.linspace(0.1, 0.8, 100), [0.99]])
    sin_soporte = ev.calcular_umbrales(y, p, 0.90, 0.85, min_positivos=1)
    con_soporte = ev.calcular_umbrales(y, p, 0.90, 0.85, min_positivos=10)
    # Sin soporte mínimo, 2 casos bastan para fijar t_high y "crear" una banda alta
    assert not sin_soporte["usa_respaldo"] and sin_soporte["n_positivos_en_t_high"] <= 2
    # Con soporte mínimo de 10 casos, la precisión 0.85 no es alcanzable -> respaldo
    assert con_soporte["usa_respaldo"] and "Precisión" in con_soporte["motivo_respaldo"]


def test_respaldo_si_no_hay_banda_incierta():
    # Clases perfectamente separadas: la precisión 0.85 se alcanza ya en t_low
    y = np.array([0] * 50 + [1] * 50)
    p = np.array([0.1] * 50 + [0.9] * 50)
    u = ev.calcular_umbrales(y, p, 0.90, 0.85)
    assert u["usa_respaldo"] and "t_low" in u["motivo_respaldo"]
    assert u["t_low"] < u["t_high"]


def test_niveles_ml_en_los_bordes():
    t_low, t_high = 0.3, 0.6
    assert ev.nivel_ml(0.2999, t_low, t_high) == "bajo"
    assert ev.nivel_ml(0.3, t_low, t_high) == "incierto"  # t_low <= p
    assert ev.nivel_ml(0.5999, t_low, t_high) == "incierto"
    assert ev.nivel_ml(0.6, t_low, t_high) == "alto"  # p >= t_high
    assert list(ev.nivel_ml(np.array([0.1, 0.4, 0.9]), t_low, t_high)) == [
        "bajo",
        "incierto",
        "alto",
    ]
    assert list(ev.etiqueta_binaria([0.29, 0.3, 0.7], t_low)) == [0, 1, 1]


# ---------------------------------------------------------------------------
# Modelo calibrado
# ---------------------------------------------------------------------------
def test_firma_de_calibratedclassifiercv_sin_prefit(cfg):
    firma = inspect.signature(CalibratedClassifierCV.__init__)
    assert "estimator" in firma.parameters and "base_estimator" not in firma.parameters
    cal = construir_calibrado("svm", {"C": 1.0, "gamma": 0.01}, ["age", "cp", "thal"], cfg)
    assert cal.method == "sigmoid" and cal.cv.n_splits == 5 and cal.cv != "prefit"


def test_probabilidades_oof_validas_y_reproducibles(train, cfg):
    X, y = train
    cal = construir_calibrado(
        "svm", {"C": 1.0, "gamma": 0.01}, ["cp", "thal", "ca", "oldpeak"], cfg
    )
    p1 = probabilidades_oof(cal, X, y, cfg)
    p2 = probabilidades_oof(cal, X, y, cfg)
    assert p1.shape == (len(y),) and np.all((p1 >= 0) & (p1 <= 1))
    np.testing.assert_array_equal(p1, p2)
    # Las OOF no son las del modelo ajustado sobre todo el train (no han visto el caso)
    p_in = cal.fit(X, y).predict_proba(X)[:, 1]
    assert not np.allclose(p1, p_in)
