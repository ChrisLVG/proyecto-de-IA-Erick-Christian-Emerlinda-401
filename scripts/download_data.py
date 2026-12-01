"""Descarga ÚNICA del dataset UCI Heart Disease (id=45), base Cleveland.

Uso (desde la raíz del proyecto, con el entorno virtual activado):
    python scripts/download_data.py           # descarga si no existe el CSV
    python scripts/download_data.py --force   # vuelve a descargar

Guarda data/raw/heart_cleveland.csv (303 filas x 14 columnas) y lo valida.
Después de esto el sistema funciona 100 % offline.

Fuente: Janosi, Steinbrunn, Pfisterer & Detrano (1989). Heart Disease.
UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X (CC BY 4.0).
"""

from __future__ import annotations

import argparse
import io
import sys
import zipfile
from pathlib import Path

import pandas as pd

# Permite ejecutar el script desde la raíz sin instalar el paquete
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.preprocessing import COLUMNAS, OBJETIVO, VARIABLES, validar_dataset  # noqa: E402
from src.utils import cargar_config, obtener_logger, ruta_absoluta  # noqa: E402

LOG = obtener_logger("download_data")

# Respaldo 1: archivo oficial del MISMO repositorio UCI (no Kaggle).
URL_ZIP_UCI = "https://archive.ics.uci.edu/static/public/45/heart+disease.zip"

# Respaldo 2: copias en GitHub del archivo original 'processed.cleveland.data'
# (sin cabecera, faltantes como '?'). Se aceptan SOLO si su SHA-256 coincide
# con esta huella, verificada como idéntica en 5 repositorios independientes.
SHA256_CLEVELAND = "a74b7efa387bc9d108d7d0115d831fe9b414b29ae7124f331b622b4efa0427c8"
URLS_ESPEJO = [
    "https://raw.githubusercontent.com/nyuvis/datasets/HEAD/heart/processed.cleveland.data",
    (
        "https://raw.githubusercontent.com/duvenaud/additive-gps/HEAD/"
        "data/classification/heart/processed.cleveland.data"
    ),
    "https://raw.githubusercontent.com/lanpa/tensorboardX/HEAD/examples/processed.cleveland.data",
]


def descargar_con_ucimlrepo(uci_id: int) -> pd.DataFrame:
    """Vía principal: librería oficial ucimlrepo (fetch_ucirepo)."""
    from ucimlrepo import fetch_ucirepo

    repo = fetch_ucirepo(id=uci_id)
    X = repo.data.features
    y = repo.data.targets
    df = pd.concat([X[VARIABLES], y[[OBJETIVO]]], axis=1)
    return df.reset_index(drop=True)


def _descargar_bytes(url: str) -> bytes:
    """Descarga `url` con verificación TLS (certifi si está disponible)."""
    import ssl
    import urllib.request

    try:
        import certifi

        contexto = ssl.create_default_context(cafile=certifi.where())
    except ImportError:  # pragma: no cover
        contexto = ssl.create_default_context()
    with urllib.request.urlopen(url, timeout=60, context=contexto) as resp:
        return resp.read()


def leer_cleveland_original(contenido: bytes) -> pd.DataFrame:
    """Parsea el formato original 'processed.cleveland.data' (sin cabecera,
    14 columnas separadas por comas, faltantes como '?')."""
    return pd.read_csv(io.BytesIO(contenido), header=None, names=COLUMNAS, na_values="?")


def descargar_zip_uci() -> pd.DataFrame:
    """Respaldo 1: 'processed.cleveland.data' del zip oficial de UCI.

    Es el mismo archivo que sirve ucimlrepo; los faltantes vienen como '?'.
    """
    with zipfile.ZipFile(io.BytesIO(_descargar_bytes(URL_ZIP_UCI))) as zf:
        return leer_cleveland_original(zf.read("processed.cleveland.data"))


def descargar_espejo_verificado() -> pd.DataFrame:
    """Respaldo 2: copia del archivo original en GitHub, aceptada solo si su
    huella SHA-256 coincide exactamente con la del archivo de UCI."""
    import hashlib

    errores = []
    for url in URLS_ESPEJO:
        try:
            contenido = _descargar_bytes(url)
        except Exception as exc:
            errores.append(f"{url}: {exc}")
            continue
        huella = hashlib.sha256(contenido).hexdigest()
        if huella != SHA256_CLEVELAND:
            errores.append(f"{url}: SHA-256 distinto ({huella[:16]}...), se descarta")
            continue
        LOG.info("Copia verificada por SHA-256: %s", url)
        return leer_cleveland_original(contenido)
    raise RuntimeError("Ningún espejo válido:\n  " + "\n  ".join(errores))


def normalizar(df: pd.DataFrame) -> pd.DataFrame:
    """Asegura el orden de columnas y tipos numéricos (float, con NaN)."""
    df = df[COLUMNAS].copy()
    for c in COLUMNAS:
        df[c] = pd.to_numeric(df[c], errors="raise")
    df[OBJETIVO] = df[OBJETIVO].astype(int)
    return df


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--force", action="store_true", help="volver a descargar")
    args = parser.parse_args()

    cfg = cargar_config()
    destino = ruta_absoluta(cfg["rutas"]["datos_crudos"])
    destino.parent.mkdir(parents=True, exist_ok=True)

    if destino.exists() and not args.force:
        LOG.info("Ya existe %s; no se descarga de nuevo (usa --force).", destino)
        df = pd.read_csv(destino)
    else:
        # Se prueban las fuentes en orden; la primera que funcione se usa.
        fuentes = [
            ("ucimlrepo", lambda: descargar_con_ucimlrepo(cfg["dataset"]["uci_id"])),
            ("zip oficial de UCI", descargar_zip_uci),
            ("copia en GitHub verificada por SHA-256", descargar_espejo_verificado),
        ]
        df = None
        for nombre, funcion in fuentes:
            try:
                LOG.info("Descargando con: %s...", nombre)
                df = funcion()
                LOG.info("Descarga correcta con: %s", nombre)
                break
            except Exception as exc:  # red, API caída, bloqueo regional...
                LOG.warning("Falló '%s': %s", nombre, exc)
        if df is None:
            LOG.error(
                "No se pudo descargar el dataset desde ninguna fuente. "
                "Comprueba la conexión a internet y vuelve a intentarlo."
            )
            return 2
        df = normalizar(df)
        df.to_csv(destino, index=False)
        LOG.info("CSV guardado en %s", destino)

    try:
        resumen = validar_dataset(df, cfg)
    except Exception as exc:
        LOG.error("El dataset NO supera la validación: %s", exc)
        return 1

    LOG.info("Validación correcta: %s filas x %s columnas", resumen["filas"], resumen["columnas"])
    LOG.info("Distribución de num (0..4): %s", resumen["distribucion_num"])
    LOG.info("Objetivo binario: %s", resumen["binario"])
    LOG.info(
        "Faltantes: %s (filas incompletas: %s)",
        resumen["faltantes_por_columna"],
        resumen["filas_incompletas"],
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
