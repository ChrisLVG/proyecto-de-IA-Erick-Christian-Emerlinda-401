"""Módulo 1: carga, validación y preprocesamiento del dataset UCI Heart
Disease (base Cleveland).

Contiene:
- Carga y validación estricta del CSV local (`cargar_dataset_crudo`).
- Tipado de variables y binarización del objetivo (`tipar_dataset`).
- División estratificada train/test (`dividir_train_test`).
- Transformadores propios compatibles con sklearn (`SelectorColumnas`,
  `RecortadorIQR`).
- `build_pipeline(modelo, variables)`: construye el pipeline completo para
  CUALQUIER subconjunto de las 13 variables originales.
- `indicadores_calidad`: variables que se imputarán en un caso (solo para
  el sistema experto; NO son características del modelo).

Principio clave: todo lo que "aprende" de los datos (medianas, modas,
límites IQR, medias/desviaciones, categorías one-hot) se ajusta dentro del
Pipeline, por lo que en validación cruzada se reajusta en cada fold usando
solo el train de ese fold => sin fuga de datos.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

from src.utils import cargar_config, ruta_absoluta

# Orden canónico de las 13 variables originales + objetivo
VARIABLES = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
]
OBJETIVO = "num"
COLUMNAS = VARIABLES + [OBJETIVO]

# Grupos de preprocesamiento (deben coincidir con config.yaml)
CONTINUAS = ["age", "trestbps", "chol", "thalach", "oldpeak"]
ORDINALES = ["ca"]
NOMINALES = ["cp", "restecg", "slope", "thal"]
BINARIAS = ["sex", "fbs", "exang"]

# Categorías válidas según la documentación de UCI (codificación original)
CATEGORIAS_NOMINALES = {
    "cp": [1, 2, 3, 4],
    "restecg": [0, 1, 2],
    "slope": [1, 2, 3],
    "thal": [3, 6, 7],
}


class ErrorDataset(ValueError):
    """Se lanza cuando el CSV no coincide con la base Cleveland esperada."""


def validar_dataset(df: pd.DataFrame, cfg: dict | None = None) -> dict:
    """Comprueba que `df` es exactamente la base Cleveland esperada.

    Verifica: dimensiones (303 x 14), nombres de columnas, distribución de
    `num` (164/55/36/35/13), que los faltantes estén solo en `ca` y `thal`
    (6 filas incompletas, 297 completas) y la binarización 164 / 139.

    Args:
        df: DataFrame crudo con las 14 columnas.
        cfg: configuración (si es None se carga config.yaml).

    Returns:
        Resumen con conteos (útil para registrar en el log).

    Raises:
        ErrorDataset: con un mensaje claro si alguna comprobación falla.
    """
    cfg = cfg or cargar_config()
    dcfg = cfg["dataset"]

    n_filas, n_cols = dcfg["n_filas_esperadas"], dcfg["n_columnas_esperadas"]
    if df.shape != (n_filas, n_cols):
        raise ErrorDataset(
            f"Dimensiones inesperadas: {df.shape}; se esperaba ({n_filas}, {n_cols})."
        )
    if list(df.columns) != COLUMNAS:
        raise ErrorDataset(f"Columnas inesperadas: {list(df.columns)}; se esperaba {COLUMNAS}.")

    esperada = {int(k): int(v) for k, v in dcfg["distribucion_num_esperada"].items()}
    observada = {int(k): int(v) for k, v in df[OBJETIVO].value_counts().sort_index().items()}
    if observada != esperada:
        raise ErrorDataset(
            f"Distribución de '{OBJETIVO}' inesperada: {observada}; se esperaba {esperada}. "
            "¿Es una versión distinta de Cleveland (p. ej. de Kaggle)?"
        )

    columnas_con_nan = sorted(df.columns[df.isna().any()].tolist())
    if not set(columnas_con_nan) <= {"ca", "thal"}:
        raise ErrorDataset(f"Hay faltantes fuera de ca/thal: {columnas_con_nan}.")
    filas_incompletas = int(df.isna().any(axis=1).sum())
    if filas_incompletas != 6:
        raise ErrorDataset(
            f"Se esperaban 6 filas con faltantes (297 completas); hay {filas_incompletas}."
        )

    n_sanos = esperada[0]
    n_enfermos = sum(v for k, v in esperada.items() if k > 0)
    return {
        "filas": n_filas,
        "columnas": n_cols,
        "distribucion_num": observada,
        "binario": {"ausencia (0)": n_sanos, "presencia (1)": n_enfermos},
        "faltantes_por_columna": {c: int(df[c].isna().sum()) for c in columnas_con_nan},
        "filas_incompletas": filas_incompletas,
    }


def cargar_dataset_crudo(ruta: str | Path | None = None, validar: bool = True) -> pd.DataFrame:
    """Lee el CSV local (sin conexión a internet) y, opcionalmente, lo valida.

    Los valores se devuelven tal cual están en el CSV (floats/NaN); el
    tipado de categóricas se hace en `tipar_dataset` (F1).
    """
    cfg = cargar_config()
    ruta = ruta_absoluta(ruta or cfg["rutas"]["datos_crudos"])
    if not ruta.exists():
        raise FileNotFoundError(
            f"No existe {ruta}. Ejecuta primero: python scripts/download_data.py"
        )
    df = pd.read_csv(ruta)
    if validar:
        validar_dataset(df, cfg)
    return df


# ---------------------------------------------------------------------------
# Tipado y división
# ---------------------------------------------------------------------------
def tipar_dataset(
    datos: pd.DataFrame | dict | Sequence[dict],
) -> tuple[pd.DataFrame, pd.Series | None]:
    """Convierte datos crudos (DataFrame, dict de un paciente o lista de
    dicts) a la representación tipada que espera el pipeline.

    - Continuas, `ca` y binarias: float (NaN si falta).
    - Nominales (cp, restecg, slope, thal): `category` con las categorías
      oficiales de UCI (guardadas como float, p. ej. 3.0, como en el CSV);
      un valor fuera del catálogo se trata como faltante (NaN) y lo
      detecta `indicadores_calidad`.
    - Objetivo: `num` (0-4) se binariza en 0 = ausencia, 1 = presencia.

    Returns:
        (X con las 13 variables en orden canónico, y binario o None si no hay `num`).
    """
    if isinstance(datos, dict):
        datos = [datos]
    df = pd.DataFrame(datos).copy()
    for v in VARIABLES:  # se admiten variables ausentes en el dict
        if v not in df.columns:
            df[v] = np.nan

    X = pd.DataFrame(index=df.index)
    for v in VARIABLES:
        valores = pd.to_numeric(df[v], errors="coerce").astype(float)
        if v in NOMINALES:
            # Categorías como float (3.0, 6.0, 7.0), igual que en el CSV
            # original: evita conversiones float->int con NaN.
            categorias = [float(c) for c in CATEGORIAS_NOMINALES[v]]
            redondeados = valores.round()
            validos = redondeados.where(redondeados.isin(categorias))  # fuera de catálogo -> NaN
            X[v] = pd.Categorical(validos, categories=categorias)
        else:
            X[v] = valores

    y = None
    if OBJETIVO in df.columns and df[OBJETIVO].notna().all():
        y = (pd.to_numeric(df[OBJETIVO]) > 0).astype(int).rename("objetivo")
    return X, y


def dividir_train_test(X: pd.DataFrame, y: pd.Series, cfg: dict | None = None):
    """División estratificada 80/20 con semilla fija (config.yaml)."""
    cfg = cfg or cargar_config()
    d = cfg["division"]
    return train_test_split(
        X, y, test_size=d["test_size"], random_state=d["random_state"], stratify=y
    )


# ---------------------------------------------------------------------------
# Transformadores propios
# ---------------------------------------------------------------------------
class SelectorColumnas(BaseEstimator, TransformerMixin):
    """Primer paso del pipeline: conserva solo `variables` (en orden canónico).

    Permite que el MISMO DataFrame de 13 variables alimente pipelines con
    subconjuntos distintos (lo que necesita el algoritmo genético).
    """

    def __init__(self, variables: Sequence[str] = tuple(VARIABLES)):
        self.variables = variables

    def fit(self, X: pd.DataFrame, y=None):
        faltan = [v for v in self.variables if v not in X.columns]
        if faltan:
            raise ValueError(f"Faltan columnas en X: {faltan}")
        self.variables_ = [v for v in VARIABLES if v in set(self.variables)]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "variables_")
        return X[self.variables_]

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.variables_, dtype=object)


class RecortadorIQR(BaseEstimator, TransformerMixin):
    """Recorte de atípicos (winsorización) por el método IQR.

    En `fit` calcula, SOLO con los datos recibidos (el train del fold),
    los límites [Q1 - k·IQR, Q3 + k·IQR] por columna; en `transform` recorta
    a esos límites. Nunca elimina filas (con 303 casos cada fila cuenta).

    Atributos tras `fit`:
        limite_inferior_, limite_superior_: arrays por columna.
        n_recortados_fit_: nº de valores del train que quedaron recortados.
    """

    def __init__(self, factor: float = 1.5):
        self.factor = factor

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        q1 = np.nanpercentile(X, 25, axis=0)
        q3 = np.nanpercentile(X, 75, axis=0)
        iqr = q3 - q1
        self.limite_inferior_ = q1 - self.factor * iqr
        self.limite_superior_ = q3 + self.factor * iqr
        self.n_recortados_fit_ = ((X < self.limite_inferior_) | (X > self.limite_superior_)).sum(
            axis=0
        )
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        check_is_fitted(self, "limite_inferior_")
        X = np.asarray(X, dtype=float)
        return np.clip(X, self.limite_inferior_, self.limite_superior_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


class _ColumnasPresentes:
    """Selector de columnas para ColumnTransformer: devuelve las columnas de
    `grupo` que existan en X. Es una clase (no una lambda) para que el
    pipeline se pueda guardar con joblib. Permite que pasos previos (como el
    filtro univariado de F2) reduzcan columnas sin romper el pipeline."""

    def __init__(self, grupo: Sequence[str]):
        self.grupo = list(grupo)

    def __call__(self, X: pd.DataFrame) -> list[str]:
        return [c for c in self.grupo if c in X.columns]

    def __repr__(self) -> str:
        return f"ColumnasPresentes({self.grupo})"


# ---------------------------------------------------------------------------
# Constructor del pipeline
# ---------------------------------------------------------------------------
def construir_preprocesador(
    variables: Iterable[str], factor_iqr: float = 1.5
) -> ColumnTransformer:
    """ColumnTransformer que incluye SOLO los grupos con alguna variable en
    `variables`:

    1. continuas: mediana -> recorte IQR -> StandardScaler
    2. ca (ordinal): moda -> StandardScaler
    3. nominales: moda -> OneHotEncoder(handle_unknown='ignore')
    4. binarias: moda (sin escalar; ya están en {0, 1})
    """
    vs = set(variables)
    grupos = []
    if vs & set(CONTINUAS):
        grupos.append(
            (
                "continuas",
                Pipeline(
                    [
                        ("imputar", SimpleImputer(strategy="median")),
                        ("recortar_iqr", RecortadorIQR(factor=factor_iqr)),
                        ("escalar", StandardScaler()),
                    ]
                ),
                [c for c in CONTINUAS if c in vs],
            )
        )
    if vs & set(ORDINALES):
        grupos.append(
            (
                "ordinal",
                Pipeline(
                    [
                        ("imputar", SimpleImputer(strategy="most_frequent")),
                        ("escalar", StandardScaler()),
                    ]
                ),
                [c for c in ORDINALES if c in vs],
            )
        )
    if vs & set(NOMINALES):
        grupos.append(
            (
                "nominales",
                Pipeline(
                    [
                        ("imputar", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                [c for c in NOMINALES if c in vs],
            )
        )
    if vs & set(BINARIAS):
        grupos.append(
            (
                "binarias",
                Pipeline(
                    [
                        ("imputar", SimpleImputer(strategy="most_frequent")),
                    ]
                ),
                [c for c in BINARIAS if c in vs],
            )
        )
    # Las listas fijas se sustituyen por selectores dinámicos para tolerar
    # pasos previos que eliminen columnas (p. ej. el filtro univariado).
    grupos = [(n, t, _ColumnasPresentes(cols)) for n, t, cols in grupos]
    return ColumnTransformer(grupos, remainder="drop", verbose_feature_names_out=False)


def build_pipeline(
    modelo: BaseEstimator,
    variables: Iterable[str] = VARIABLES,
    factor_iqr: float = 1.5,
    paso_previo: BaseEstimator | None = None,
) -> Pipeline:
    """Construye el pipeline completo para cualquier subconjunto de las 13
    variables originales.

    Pasos: selector -> [paso_previo opcional] -> preprocesador -> clf.

    Args:
        modelo: clasificador sklearn (se clona para no compartir estado).
        variables: subconjunto de VARIABLES (al menos 1).
        factor_iqr: k del recorte IQR.
        paso_previo: transformador opcional entre el selector y el
            preprocesador (en F2: filtro univariado por información mutua).
    """
    variables = [v for v in VARIABLES if v in set(variables)]
    desconocidas = set(variables) - set(VARIABLES)
    if desconocidas or not variables:
        raise ValueError(f"Subconjunto de variables no válido: {variables}")
    pasos = [("selector", SelectorColumnas(variables))]
    if paso_previo is not None:
        pasos.append(("filtro", clone(paso_previo)))
    pasos += [
        ("preproc", construir_preprocesador(variables, factor_iqr)),
        ("clf", clone(modelo)),
    ]
    return Pipeline(pasos)


def recortes_iqr(pipeline: Pipeline) -> dict[str, int]:
    """Nº de valores recortados por variable continua en el ajuste (train)."""
    ct = pipeline.named_steps["preproc"]
    if "continuas" not in ct.named_transformers_:
        return {}
    rec = ct.named_transformers_["continuas"].named_steps["recortar_iqr"]
    columnas = [c for n, _, c in ct.transformers_ if n == "continuas"][0]
    return {c: int(n) for c, n in zip(columnas, rec.n_recortados_fit_)}


# ---------------------------------------------------------------------------
# Indicadores de calidad (solo para el sistema experto)
# ---------------------------------------------------------------------------
def indicadores_calidad(paciente: dict, variables_modelo: Iterable[str] | None = None) -> dict:
    """Detecta, a partir del dato CRUDO, qué variables faltan o son
    inválidas (y por tanto se imputarán).

    No son características del modelo ni forman parte del cromosoma del AG:
    se usan únicamente como hechos del sistema experto.

    Returns:
        dict con `variables_faltantes` (de las 13), `imputadas_por_modelo`
        (las faltantes que además usa el modelo) e `imputed_count`.
    """
    X, _ = tipar_dataset(paciente)
    fila = X.iloc[0]
    faltantes = [v for v in VARIABLES if pd.isna(fila[v])]
    usadas = set(variables_modelo) if variables_modelo is not None else set(VARIABLES)
    return {
        "variables_faltantes": faltantes,
        "imputadas_por_modelo": [v for v in faltantes if v in usadas],
        "imputed_count": len(faltantes),
    }
