"""Pruebas de F1: tipado, build_pipeline con cualquier subconjunto,
transformadores SIN fuga de datos y utilidades de comparación de modelos.
"""

import itertools

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import StratifiedKFold, cross_validate

from src.models import comparar_wilcoxon, crear_modelo, elegir_modelo
from src.preprocessing import (
    CONTINUAS,
    VARIABLES,
    RecortadorIQR,
    build_pipeline,
    cargar_dataset_crudo,
    dividir_train_test,
    indicadores_calidad,
    recortes_iqr,
    tipar_dataset,
)
from src.utils import cargar_config


@pytest.fixture(scope="module")
def cfg():
    return cargar_config(rapido=True)


@pytest.fixture(scope="module")
def train(cfg):
    """SOLO la partición de train (las pruebas tampoco miran el test)."""
    X, y = tipar_dataset(cargar_dataset_crudo())
    X_tr, _, y_tr, _ = dividir_train_test(X, y, cfg)
    return X_tr, y_tr


def _params_continuas(pipe):
    """Medianas, límites IQR y medias del escalador aprendidos en `fit`."""
    ct = pipe.named_steps["preproc"]
    sub = ct.named_transformers_["continuas"]
    return (
        sub.named_steps["imputar"].statistics_,
        sub.named_steps["recortar_iqr"].limite_inferior_,
        sub.named_steps["recortar_iqr"].limite_superior_,
        sub.named_steps["escalar"].mean_,
    )


# ---------------------------------------------------------------------------
# Tipado
# ---------------------------------------------------------------------------
def test_tipado_y_binarizacion():
    X, y = tipar_dataset(cargar_dataset_crudo())
    assert list(X.columns) == VARIABLES
    assert all(str(X[v].dtype) == "category" for v in ["cp", "restecg", "slope", "thal"])
    assert X["oldpeak"].dtype == float and X["ca"].isna().sum() == 4
    assert y.value_counts().to_dict() == {0: 164, 1: 139}


def test_tipado_de_paciente_con_faltantes_y_valor_invalido():
    X, y = tipar_dataset({"age": 63, "cp": 1.0, "thal": 5.0})  # thal=5 no existe
    assert y is None and X.shape == (1, 13)
    assert X.loc[0, "cp"] == 1.0 and pd.isna(X.loc[0, "thal"])
    ind = indicadores_calidad(
        {"age": 63, "cp": 1.0, "thal": 5.0}, variables_modelo=["age", "thal"]
    )
    assert ind["imputed_count"] == 11
    assert ind["imputadas_por_modelo"] == ["thal"]


# ---------------------------------------------------------------------------
# Ausencia de fuga de datos
# ---------------------------------------------------------------------------
def test_recortador_iqr_aprende_solo_de_fit():
    rng = np.random.default_rng(1)
    entrenamiento = rng.normal(100, 10, size=(200, 2))
    rec = RecortadorIQR(1.5).fit(entrenamiento)
    q1, q3 = np.percentile(entrenamiento, [25, 75], axis=0)
    np.testing.assert_allclose(rec.limite_inferior_, q1 - 1.5 * (q3 - q1))
    np.testing.assert_allclose(rec.limite_superior_, q3 + 1.5 * (q3 - q1))
    limites = rec.limite_superior_.copy()
    # Transformar datos extremos NO cambia los límites y los recorta
    extremos = np.array([[1e6, -1e6]])
    salida = rec.transform(extremos)
    np.testing.assert_allclose(rec.limite_superior_, limites)
    assert salida[0, 0] == pytest.approx(limites[0])
    assert salida[0, 1] == pytest.approx(rec.limite_inferior_[1])


def test_pipeline_aprende_solo_del_train(train, cfg):
    """Los parámetros aprendidos coinciden con los calculados a mano sobre
    train y NO cambian al predecir sobre datos nuevos con valores extremos."""
    X_tr, y_tr = train
    pipe = build_pipeline(crear_modelo("svm", cfg), VARIABLES).fit(X_tr, y_tr)
    medianas, lim_inf, lim_sup, medias = _params_continuas(pipe)

    crudo = X_tr[CONTINUAS].astype(float)
    np.testing.assert_allclose(medianas, crudo.median().values)
    imputado = crudo.fillna(crudo.median())
    q1, q3 = imputado.quantile(0.25).values, imputado.quantile(0.75).values
    np.testing.assert_allclose(lim_sup, q3 + 1.5 * (q3 - q1))
    np.testing.assert_allclose(medias, imputado.clip(lim_inf, lim_sup, axis=1).mean().values)

    nuevos = X_tr.head(5).copy()
    nuevos["chol"] = 5000.0
    pipe.predict(nuevos)
    for antes, despues in zip((medianas, lim_inf, lim_sup, medias), _params_continuas(pipe)):
        np.testing.assert_array_equal(antes, despues)


def test_en_cv_cada_fold_se_ajusta_solo_con_su_train(train, cfg):
    """Dentro de cross_validate, la mediana y los límites IQR de cada fold
    son los del train DE ESE FOLD (no los del conjunto completo)."""
    X_tr, y_tr = train
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    res = cross_validate(
        build_pipeline(crear_modelo("svm", cfg), VARIABLES),
        X_tr,
        y_tr,
        cv=cv,
        return_estimator=True,
    )
    medianas_global = X_tr[CONTINUAS].astype(float).median().values
    hubo_diferencia = False
    for (idx_fit, _), est in zip(cv.split(X_tr, y_tr), res["estimator"]):
        sub = X_tr.iloc[idx_fit][CONTINUAS].astype(float)
        medianas, _, lim_sup, _ = _params_continuas(est)
        np.testing.assert_allclose(medianas, sub.median().values)
        imp = sub.fillna(sub.median())
        q1, q3 = imp.quantile(0.25).values, imp.quantile(0.75).values
        np.testing.assert_allclose(lim_sup, q3 + 1.5 * (q3 - q1))
        hubo_diferencia |= not np.allclose(medianas, medianas_global)
    assert hubo_diferencia, "Las medianas por fold deberían diferir de las globales"


def test_recortes_iqr_reporta_conteos(train, cfg):
    X_tr, y_tr = train
    pipe = build_pipeline(crear_modelo("logreg", cfg), VARIABLES).fit(X_tr, y_tr)
    conteos = recortes_iqr(pipe)
    assert set(conteos) == set(CONTINUAS)
    assert conteos["chol"] >= 1  # el máximo de 564 mg/dl queda recortado


# ---------------------------------------------------------------------------
# build_pipeline con cualquier subconjunto y con faltantes
# ---------------------------------------------------------------------------
def _subconjuntos(n=40, semilla=0):
    rng = np.random.default_rng(semilla)
    subs = [[v] for v in VARIABLES] + [VARIABLES]
    while len(subs) < n:
        k = rng.integers(1, 13)
        subs.append(sorted(rng.choice(VARIABLES, size=k, replace=False).tolist()))
    return subs


@pytest.mark.parametrize("modelo", ["random_forest", "svm"])
def test_build_pipeline_cualquier_subconjunto_y_faltantes(train, cfg, modelo):
    X_tr, y_tr = train
    sin_datos = pd.DataFrame([{v: np.nan for v in VARIABLES}] * 3)
    X_nan, _ = tipar_dataset(sin_datos)
    for variables in _subconjuntos():
        pipe = build_pipeline(crear_modelo(modelo, cfg), variables).fit(X_tr, y_tr)
        assert pipe.named_steps["selector"].variables_ == [v for v in VARIABLES if v in variables]
        pred = pipe.predict(X_nan)  # todo faltante -> se imputa
        assert set(pred) <= {0, 1} and len(pred) == 3


def test_build_pipeline_rechaza_variables_invalidas(cfg):
    with pytest.raises(ValueError):
        build_pipeline(crear_modelo("svm", cfg), ["edad_inventada"])
    with pytest.raises(ValueError):
        build_pipeline(crear_modelo("svm", cfg), [])


def test_pipeline_es_serializable(train, cfg, tmp_path):
    import joblib

    X_tr, y_tr = train
    pipe = build_pipeline(crear_modelo("random_forest", cfg), ["age", "cp", "thal"]).fit(
        X_tr, y_tr
    )
    joblib.dump(pipe, tmp_path / "p.joblib")
    cargado = joblib.load(tmp_path / "p.joblib")
    np.testing.assert_array_equal(cargado.predict(X_tr), pipe.predict(X_tr))


# ---------------------------------------------------------------------------
# Comparación de modelos
# ---------------------------------------------------------------------------
def test_wilcoxon_y_eleccion_de_modelo():
    a = pd.Series([0.8] * 5)
    assert comparar_wilcoxon(a, a)["p_valor"] == 1.0
    resumen = pd.DataFrame(
        {"f1_media": [0.80, 0.80], "recall_media": [0.70, 0.75]}, index=["random_forest", "svm"]
    )
    assert elegir_modelo(resumen) == "svm"  # desempate por recall
    resumen.loc["random_forest", "f1_media"] = 0.81
    assert elegir_modelo(resumen) == "random_forest"  # gana el F1


def test_semillas_dan_resultados_reproducibles(train, cfg):
    X_tr, y_tr = train
    p1 = build_pipeline(crear_modelo("random_forest", cfg), VARIABLES).fit(X_tr, y_tr)
    p2 = build_pipeline(crear_modelo("random_forest", cfg), VARIABLES).fit(X_tr, y_tr)
    np.testing.assert_array_equal(p1.predict_proba(X_tr), p2.predict_proba(X_tr))
