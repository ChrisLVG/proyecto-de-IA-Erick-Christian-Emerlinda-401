"""Utilidades comunes: rutas del proyecto, carga de configuración,
semillas y registro (logging).

Se centraliza aquí para que todos los módulos lean la MISMA configuración
y usen las mismas semillas (requisito de reproducibilidad).
"""

from __future__ import annotations

import copy
import logging
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml

# Raíz del proyecto: la carpeta que contiene src/, config/, data/...
RAIZ_PROYECTO = Path(__file__).resolve().parent.parent
RUTA_CONFIG = RAIZ_PROYECTO / "config" / "config.yaml"

AVISO_LEGAL = (
    "AVISO: sistema académico y educativo de apoyo a la decisión. "
    "No es una herramienta diagnóstica y no sustituye la valoración "
    "de un profesional de la salud."
)


def _asignar_clave_punteada(cfg: dict, clave: str, valor: Any) -> None:
    """Asigna `valor` en `cfg` siguiendo una clave del tipo 'a.b.c'."""
    partes = clave.split(".")
    nodo = cfg
    for parte in partes[:-1]:
        if parte not in nodo or not isinstance(nodo[parte], dict):
            raise KeyError(f"Clave de configuración inexistente: {clave}")
        nodo = nodo[parte]
    if partes[-1] not in nodo:
        raise KeyError(f"Clave de configuración inexistente: {clave}")
    nodo[partes[-1]] = valor


def cargar_config(ruta: Path | str | None = None, rapido: bool = False) -> dict:
    """Lee config.yaml y, si `rapido` es True, aplica las sobrescrituras
    de la sección `modo_rapido` (claves con notación punteada).

    Args:
        ruta: ruta alternativa al YAML (por defecto config/config.yaml).
        rapido: activa el modo --fast (menos árboles, generaciones, etc.).

    Returns:
        Diccionario de configuración (copia independiente).
    """
    ruta = Path(ruta) if ruta else RUTA_CONFIG
    with open(ruta, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg = copy.deepcopy(cfg)
    if rapido:
        for clave, valor in (cfg.get("modo_rapido") or {}).items():
            _asignar_clave_punteada(cfg, clave, valor)
        # Los resultados de prueba van a results/rapido/ para no
        # sobrescribir nunca los resultados finales del modo completo.
        for clave in ("tablas", "figuras", "modelos"):
            cfg["rutas"][clave] = cfg["rutas"][clave].replace("results/", "results/rapido/", 1)
    cfg["_modo_rapido"] = rapido
    return cfg


def ruta_absoluta(relativa: str | Path) -> Path:
    """Convierte una ruta relativa a la raíz del proyecto en absoluta."""
    p = Path(relativa)
    return p if p.is_absolute() else RAIZ_PROYECTO / p


def fijar_semillas(semilla: int) -> None:
    """Fija las semillas de `random` y `numpy` (sklearn recibe la suya
    explícitamente mediante `random_state` en cada objeto)."""
    random.seed(semilla)
    np.random.seed(semilla)


def forzar_salida_utf8() -> None:
    """Hace que la consola y las redirecciones (`> archivo.txt`, tuberías)
    usen UTF-8. En Windows, cuando la salida no es la consola, Python usa
    por defecto cp1252 y los acentos llegan mal a otros programas."""
    import sys

    for flujo in (sys.stdout, sys.stderr):
        if hasattr(flujo, "reconfigure"):
            flujo.reconfigure(encoding="utf-8")


def obtener_logger(nombre: str = "sistd") -> logging.Logger:
    """Devuelve un logger con formato homogéneo hacia la consola."""
    logger = logging.getLogger(nombre)
    if not logger.handlers:
        manejador = logging.StreamHandler()
        manejador.setFormatter(
            logging.Formatter(
                "%(asctime)s [%(levelname)s] %(name)s: %(message)s", datefmt="%H:%M:%S"
            )
        )
        logger.addHandler(manejador)
        logger.setLevel(logging.INFO)
    return logger
