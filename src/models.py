"""Módulo 1 (parte 2): modelos, validación cruzada, comparación estadística
y ajuste de hiperparámetros.

Protocolo (ver README):
- Las métricas de comparación (E2–E5) usan `predict()` estándar (umbral 0.5,
  sin calibrar). El ROC-AUC usa `predict_proba` (RF, LogReg, Dummy) o
  `decision_function` (SVC), que sklearn elige automáticamente.
- CV estratificada REPETIDA 5 x 3 con semilla fija: todos los modelos se
  evalúan sobre los MISMOS 15 folds => comparaciones pareadas.
- Ajuste de hiperparámetros con GridSearchCV (CV interna 5-fold, solo train).
  Para estimar el rendimiento del modelo AJUSTADO sin sesgo de selección se
  usa CV anidada: GridSearchCV dentro de cada fold externo.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.base import BaseEstimator
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    GridSearchCV,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_validate,
)
from sklearn.svm import SVC

from src.preprocessing import VARIABLES, build_pipeline

# Métricas de la asignatura (nombres de scoring de sklearn)
METRICAS = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
}
NOMBRES_MODELOS = {
    "random_forest": "Random Forest",
    "svm": "SVM (RBF)",
    "logreg": "Regresión logística (referencia)",
    "dummy": "Dummy estratificado (referencia)",
}
CANDIDATOS = ("random_forest", "svm")  # entre estos se elige el modelo


def crear_modelo(nombre: str, cfg: dict, **params) -> BaseEstimator:
    """Instancia un clasificador con semilla fija.

    - random_forest: n_estimators desde config (300; 50 en --fast).
      `n_jobs=1` porque se paraleliza a nivel de folds (evita saturar CPU).
    - svm: SVC RBF SIN `probability` (la probabilidad se calibra en F3).
    - logreg / dummy: referencias de cordura ("sanity").
    """
    semilla = cfg["semilla_global"]
    if nombre == "random_forest":
        base = dict(
            n_estimators=cfg["modelos"]["random_forest"]["n_estimators"],
            random_state=semilla,
            n_jobs=1,
        )
        return RandomForestClassifier(**{**base, **params})
    if nombre == "svm":
        return SVC(**{**dict(kernel="rbf", random_state=semilla), **params})
    if nombre == "logreg":
        return LogisticRegression(**{**dict(max_iter=2000, random_state=semilla), **params})
    if nombre == "dummy":
        return DummyClassifier(**{**dict(strategy="stratified", random_state=semilla), **params})
    raise ValueError(f"Modelo desconocido: {nombre}")


def cv_repetida(cfg: dict) -> RepeatedStratifiedKFold:
    """CV estratificada repetida (5 folds x 3 repeticiones) con semilla fija."""
    v = cfg["validacion_cruzada"]
    return RepeatedStratifiedKFold(
        n_splits=v["n_folds"], n_repeats=v["n_repeticiones"], random_state=cfg["semilla_global"]
    )


def cv_interna(cfg: dict) -> StratifiedKFold:
    """CV interna de GridSearchCV (5 folds, barajada con semilla fija)."""
    return StratifiedKFold(
        n_splits=cfg["validacion_cruzada"]["cv_interna_gridsearch"],
        shuffle=True,
        random_state=cfg["semilla_global"],
    )


def evaluar_cv(
    estimador: BaseEstimator,
    X: pd.DataFrame,
    y: pd.Series,
    cv,
    n_jobs: int = -1,
    devolver_estimadores: bool = False,
):
    """Evalúa `estimador` (pipeline o GridSearchCV) con la CV dada.

    Returns:
        DataFrame con una fila por fold y una columna por métrica
        (+ tiempo de ajuste). Si `devolver_estimadores`, también la lista de
        estimadores ajustados por fold.
    """
    res = cross_validate(
        estimador,
        X,
        y,
        cv=cv,
        scoring=METRICAS,
        n_jobs=n_jobs,
        return_estimator=devolver_estimadores,
        error_score="raise",
    )
    folds = pd.DataFrame({m: res[f"test_{m}"] for m in METRICAS})
    folds["fit_time_s"] = res["fit_time"]
    folds.index.name = "fold"
    if devolver_estimadores:
        return folds, res["estimator"]
    return folds


def resumir_folds(folds_por_modelo: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Tabla media ± desviación por modelo y métrica."""
    filas = []
    for nombre, folds in folds_por_modelo.items():
        fila = {"modelo": nombre, "nombre": NOMBRES_MODELOS.get(nombre, nombre)}
        for m in METRICAS:
            fila[f"{m}_media"] = folds[m].mean()
            fila[f"{m}_std"] = folds[m].std(ddof=1)
        filas.append(fila)
    return pd.DataFrame(filas).set_index("modelo")


def comparar_wilcoxon(a: pd.Series, b: pd.Series, metrica: str = "f1") -> dict:
    """Prueba de Wilcoxon de rangos con signo, pareada por fold.

    ORIENTATIVA: los 15 folds de la CV repetida no son independientes
    (comparten observaciones), así que el p-valor tiende a ser optimista.
    """
    dif = np.asarray(a) - np.asarray(b)
    if np.allclose(dif, 0):
        return {
            "metrica": metrica,
            "estadistico": np.nan,
            "p_valor": 1.0,
            "diferencia_media": 0.0,
            "n_folds": len(dif),
        }
    r = wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
    return {
        "metrica": metrica,
        "estadistico": float(r.statistic),
        "p_valor": float(r.pvalue),
        "diferencia_media": float(dif.mean()),
        "n_folds": len(dif),
    }


def construir_grid(nombre: str, cfg: dict, variables=VARIABLES, n_jobs: int = -1) -> GridSearchCV:
    """GridSearchCV pequeño (rejilla en config.yaml) que optimiza F1."""
    rejilla = cfg["modelos"][nombre]["grid"]
    pipe = build_pipeline(crear_modelo(nombre, cfg), variables, cfg["atipicos"]["factor_iqr"])
    return GridSearchCV(
        pipe,
        rejilla,
        scoring="f1",
        cv=cv_interna(cfg),
        n_jobs=n_jobs,
        refit=True,
        error_score="raise",
    )


def ajustar_hiperparametros(
    nombre: str, X: pd.DataFrame, y: pd.Series, cfg: dict, variables=VARIABLES
) -> tuple[dict, pd.DataFrame, GridSearchCV]:
    """Ajusta la rejilla sobre TODO el train y devuelve los mejores
    hiperparámetros (sin prefijo 'clf__'), la tabla de resultados y el GS."""
    gs = construir_grid(nombre, cfg, variables).fit(X, y)
    mejores = {k.replace("clf__", ""): v for k, v in gs.best_params_.items()}
    tabla = pd.DataFrame(gs.cv_results_)[
        ["params", "mean_test_score", "std_test_score", "rank_test_score"]
    ].sort_values("rank_test_score")
    tabla["params"] = tabla["params"].astype(str)
    return mejores, tabla, gs


def cv_anidada(
    nombre: str, X: pd.DataFrame, y: pd.Series, cfg: dict, variables=VARIABLES
) -> tuple[pd.DataFrame, list[dict]]:
    """CV anidada: GridSearchCV (CV interna) dentro de cada fold de la CV
    repetida externa (los mismos 15 folds que E2 => comparación pareada).

    Paralelismo solo en el bucle externo (la rejilla interna corre en serie).
    """
    gs = construir_grid(nombre, cfg, variables, n_jobs=1)
    folds, estimadores = evaluar_cv(
        gs, X, y, cv_repetida(cfg), n_jobs=-1, devolver_estimadores=True
    )
    elegidos = [
        {k.replace("clf__", ""): v for k, v in e.best_params_.items()} for e in estimadores
    ]
    folds["hiperparametros"] = [str(p) for p in elegidos]
    return folds, elegidos


def elegir_modelo(resumen: pd.DataFrame) -> str:
    """Elige entre RF y SVM por F1 medio en CV; desempate por Recall medio
    (en salud los falsos negativos son los más costosos) y después por
    orden alfabético (determinista)."""
    cand = resumen.loc[list(CANDIDATOS)].copy()
    cand["_orden"] = cand.index
    cand = cand.sort_values(["f1_media", "recall_media", "_orden"], ascending=[False, False, True])
    return str(cand.index[0])


class Cronometro:
    """Pequeño cronómetro de contexto para reportar tiempos reales."""

    def __enter__(self):
        self.inicio = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.segundos = time.perf_counter() - self.inicio
        return False


# ---------------------------------------------------------------------------
# Etapa C: calibración de probabilidades
# ---------------------------------------------------------------------------
def cv_calibracion(cfg: dict) -> StratifiedKFold:
    """CV estratificada de 5 folds (semilla fija) para calibrar y para OOF."""
    return StratifiedKFold(
        n_splits=cfg["calibracion"]["cv"], shuffle=True, random_state=cfg["semilla_global"]
    )


def construir_calibrado(
    nombre: str, hiperparametros: dict, variables, cfg: dict, metodo: str | None = None
):
    """CalibratedClassifierCV(estimator=pipeline, method='sigmoid', cv=5).

    - Sin cv='prefit' (obsoleto): cada uno de los 5 folds entrena el pipeline
      completo en 4/5 del train y ajusta la sigmoide (Platt) en el 1/5
      restante; con ensemble=True la predicción promedia los 5 pares.
    - Sigmoide y no isotónica: con ~48 casos por fold de calibración la
      isotónica (no paramétrica, escalonada) sobreajusta.
    Firma verificada en scikit-learn 1.9.1:
    CalibratedClassifierCV(estimator=None, *, method='sigmoid', cv=None,
    n_jobs=None, ensemble='auto').
    """
    from sklearn.calibration import CalibratedClassifierCV

    pipe = build_pipeline(
        crear_modelo(nombre, cfg, **hiperparametros), variables, cfg["atipicos"]["factor_iqr"]
    )
    return CalibratedClassifierCV(
        estimator=pipe,
        method=metodo or cfg["calibracion"]["metodo"],
        cv=cv_calibracion(cfg),
        ensemble=True,
    )


def probabilidades_oof(calibrado, X: pd.DataFrame, y: pd.Series, cfg: dict) -> np.ndarray:
    """Probabilidades calibradas FUERA DE MUESTRA para cada caso de train.

    CV anidada: `cross_val_predict` entrena el CalibratedClassifierCV completo
    (pipeline + calibración interna) en 4/5 del train y predice el 1/5 que no
    vio. Ninguna probabilidad OOF procede de un modelo que haya visto ese caso.
    """
    from sklearn.base import clone
    from sklearn.model_selection import cross_val_predict

    return cross_val_predict(
        clone(calibrado), X, y, cv=cv_calibracion(cfg), method="predict_proba", n_jobs=-1
    )[:, 1]
