"""Pruebas del lanzador SISTD.exe (comprobación estática del ejecutable:
no requiere Windows)."""

import struct

import pytest

from src.utils import RAIZ_PROYECTO

EXE = RAIZ_PROYECTO / "SISTD.exe"


@pytest.fixture(scope="module")
def binario():
    if not EXE.exists():
        pytest.skip("Falta SISTD.exe (ejecuta launcher/construir_launcher.sh)")
    return EXE.read_bytes()


def test_es_aplicacion_grafica_de_windows_64_bits(binario):
    assert binario[:2] == b"MZ"
    pe = struct.unpack_from("<I", binario, 0x3C)[0]
    assert struct.unpack_from("<4s", binario, pe)[0] == b"PE" + bytes(2)
    opcional = pe + 24
    assert struct.unpack_from("<H", binario, opcional)[0] == 0x20B  # PE32+ (64 bits)
    assert struct.unpack_from("<H", binario, opcional + 68)[0] == 2  # subsistema GUI


def test_lanza_la_interfaz_con_el_entorno_virtual(binario):
    for texto in (
        r"\.venv\Scripts\pythonw.exe",
        r"\interfaz.py",
        "-X utf8",
        "error_interfaz.log",
        "pip install -r requirements.txt",
    ):
        assert texto.encode("utf-16-le") in binario, texto


def test_codigo_fuente_incluido():
    fuentes = RAIZ_PROYECTO / "launcher"
    for nombre in ("sistd_launcher.c", "recursos.rc", "sistd.ico", "construir_launcher.sh"):
        assert (fuentes / nombre).exists(), nombre
