"""Pruebas de F0: configuración y validación del dataset.

Se usa un DataFrame SINTÉTICO con la misma estructura que Cleveland
(303 x 14, distribución 164/55/36/35/13 y 6 filas con faltantes en
ca/thal) para probar la lógica de validación sin depender del CSV real.
"""

import numpy as np
import pandas as pd
import pytest

from src.preprocessing import COLUMNAS, ErrorDataset, cargar_dataset_crudo, validar_dataset
from src.utils import RAIZ_PROYECTO, cargar_config, ruta_absoluta


def _df_sintetico() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    num = np.repeat([0, 1, 2, 3, 4], [164, 55, 36, 35, 13])
    df = pd.DataFrame({c: rng.integers(0, 3, size=303).astype(float) for c in COLUMNAS[:-1]})
    df["num"] = num
    df.loc[[0, 1, 2, 3], "ca"] = np.nan  # 4 faltantes en ca
    df.loc[[10, 11], "thal"] = np.nan  # 2 faltantes en thal
    return df[COLUMNAS]


def test_config_carga_y_modo_rapido():
    cfg = cargar_config()
    rapido = cargar_config(rapido=True)
    assert cfg["algoritmo_genetico"]["poblacion"] == 30
    assert rapido["algoritmo_genetico"]["poblacion"] < 30
    assert (
        rapido["modelos"]["random_forest"]["n_estimators"]
        < cfg["modelos"]["random_forest"]["n_estimators"]
    )
    # La versión normal no se ve afectada por la rápida
    assert cargar_config()["algoritmo_genetico"]["generaciones"] == 30


def test_validacion_acepta_estructura_cleveland():
    resumen = validar_dataset(_df_sintetico())
    assert resumen["binario"] == {"ausencia (0)": 164, "presencia (1)": 139}
    assert resumen["filas_incompletas"] == 6
    assert resumen["faltantes_por_columna"] == {"ca": 4, "thal": 2}


@pytest.mark.parametrize(
    "alterar, mensaje",
    [
        (lambda d: d.iloc[:-1], "Dimensiones"),
        (lambda d: d.rename(columns={"thal": "thalassemia"}), "Columnas"),
        (lambda d: d.assign(num=d["num"].replace({4: 3})), "Distribución"),
        (lambda d: d.assign(chol=d["chol"].where(d.index != 50)), "fuera de ca/thal"),
    ],
)
def test_validacion_rechaza_datos_incorrectos(alterar, mensaje):
    with pytest.raises(ErrorDataset, match=mensaje):
        validar_dataset(alterar(_df_sintetico()))


def test_csv_real_si_existe():
    """Si el CSV ya se descargó, debe tener 303 filas x 14 columnas y validar."""
    ruta = ruta_absoluta(cargar_config()["rutas"]["datos_crudos"])
    if not ruta.exists():
        pytest.skip("CSV aún no descargado (ejecuta scripts/download_data.py)")
    df = cargar_dataset_crudo()
    assert df.shape == (303, 14)


def test_rutas_dentro_del_proyecto():
    assert ruta_absoluta("data/raw").is_relative_to(RAIZ_PROYECTO)
