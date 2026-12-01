"""Abre la interfaz gráfica del SISTD.

Uso (con el entorno virtual activado, desde la carpeta del proyecto):
    python interfaz.py

AVISO: sistema académico y educativo; no sustituye la valoración de un
profesional de la salud.
"""

import sys

from src.gui import main

if __name__ == "__main__":
    sys.exit(main())
