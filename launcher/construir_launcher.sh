#!/usr/bin/env bash
# Compila SISTD.exe (lanzador de la interfaz) con MinGW-w64.
# Requisitos (Linux): gcc-mingw-w64-x86-64 y binutils-mingw-w64-x86-64.
# En Windows con MSYS2/MinGW se usan los mismos comandos sin el prefijo.
set -euo pipefail
cd "$(dirname "$0")"
x86_64-w64-mingw32-windres recursos.rc -O coff -o recursos.o
x86_64-w64-mingw32-gcc -O2 -Wall -Wextra -municode -mwindows -static \
    sistd_launcher.c recursos.o -o ../SISTD.exe
x86_64-w64-mingw32-strip ../SISTD.exe
rm -f recursos.o
echo "Creado: $(cd .. && pwd)/SISTD.exe"
