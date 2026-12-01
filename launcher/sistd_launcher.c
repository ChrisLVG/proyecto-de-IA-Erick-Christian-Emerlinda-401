/*
 * SISTD.exe - Lanzador de la interfaz gráfica del SISTD (Windows).
 *
 * Qué hace:
 *   1. Localiza la carpeta donde está SISTD.exe (debe ser la carpeta del proyecto).
 *   2. Ejecuta  .venv\Scripts\pythonw.exe interfaz.py  con esa carpeta como
 *      directorio de trabajo. pythonw no abre la ventana negra de consola.
 *   3. Si falta el entorno virtual o interfaz.py, muestra un mensaje claro.
 *   4. Si la interfaz termina con un error de Python, guarda el detalle en
 *      results\logs\error_interfaz.log y avisa al usuario.
 *
 * Compilación (desde Linux, ver launcher/construir_launcher.sh):
 *   x86_64-w64-mingw32-windres recursos.rc -O coff -o recursos.o
 *   x86_64-w64-mingw32-gcc -O2 -municode -mwindows sistd_launcher.c recursos.o -o SISTD.exe
 *
 * AVISO: sistema académico y educativo; no sustituye la valoración de un
 * profesional de la salud.
 */

#ifndef UNICODE
#define UNICODE
#endif
#ifndef _UNICODE
#define _UNICODE
#endif
#include <windows.h>
#include <wchar.h>

#define TITULO L"SISTD - Riesgo de enfermedad cardíaca"

static int existe(const wchar_t *ruta)
{
    DWORD atributos = GetFileAttributesW(ruta);
    return atributos != INVALID_FILE_ATTRIBUTES && !(atributos & FILE_ATTRIBUTE_DIRECTORY);
}

static void error(const wchar_t *mensaje)
{
    MessageBoxW(NULL, mensaje, TITULO, MB_OK | MB_ICONERROR);
}

int WINAPI wWinMain(HINSTANCE hInst, HINSTANCE hPrev, LPWSTR cmd, int show)
{
    wchar_t carpeta[MAX_PATH], pythonw[MAX_PATH], script[MAX_PATH], logs[MAX_PATH];
    wchar_t log[MAX_PATH], linea[4 * MAX_PATH], mensaje[4 * MAX_PATH];
    (void)hInst; (void)hPrev; (void)cmd; (void)show;

    /* 1. Carpeta del ejecutable */
    DWORD n = GetModuleFileNameW(NULL, carpeta, MAX_PATH);
    if (n == 0 || n >= MAX_PATH) {
        error(L"No se pudo determinar la carpeta del programa.");
        return 1;
    }
    wchar_t *barra = wcsrchr(carpeta, L'\\');
    if (barra) *barra = L'\0';

    swprintf(pythonw, MAX_PATH, L"%ls\\.venv\\Scripts\\pythonw.exe", carpeta);
    swprintf(script, MAX_PATH, L"%ls\\interfaz.py", carpeta);

    /* 2. Comprobaciones previas con mensajes comprensibles */
    if (!existe(script)) {
        swprintf(mensaje, 4 * MAX_PATH,
                 L"No se encontró interfaz.py en:\n%ls\n\n"
                 L"SISTD.exe debe estar dentro de la carpeta del proyecto "
                 L"(junto a interfaz.py y main.py).", carpeta);
        error(mensaje);
        return 1;
    }
    if (!existe(pythonw)) {
        swprintf(mensaje, 4 * MAX_PATH,
                 L"No se encontró el entorno virtual de Python:\n%ls\n\n"
                 L"Prepáralo una sola vez abriendo PowerShell en la carpeta del proyecto:\n\n"
                 L"   python -m venv .venv\n"
                 L"   .\\.venv\\Scripts\\Activate.ps1\n"
                 L"   pip install -r requirements.txt", pythonw);
        error(mensaje);
        return 1;
    }

    /* 3. Registro de errores de Python (pythonw no tiene consola) */
    wchar_t resultados[MAX_PATH];
    swprintf(resultados, MAX_PATH, L"%ls\\results", carpeta);
    swprintf(logs, MAX_PATH, L"%ls\\results\\logs", carpeta);
    CreateDirectoryW(resultados, NULL);   /* no falla si ya existe */
    CreateDirectoryW(logs, NULL);
    swprintf(log, MAX_PATH, L"%ls\\error_interfaz.log", logs);

    SECURITY_ATTRIBUTES sa = {sizeof(sa), NULL, TRUE};   /* heredable por el proceso hijo */
    HANDLE hLog = CreateFileW(log, GENERIC_WRITE, FILE_SHARE_READ, &sa, CREATE_ALWAYS,
                              FILE_ATTRIBUTE_NORMAL, NULL);

    STARTUPINFOW si;
    PROCESS_INFORMATION pi;
    ZeroMemory(&si, sizeof(si));
    ZeroMemory(&pi, sizeof(pi));
    si.cb = sizeof(si);
    if (hLog != INVALID_HANDLE_VALUE) {
        si.dwFlags = STARTF_USESTDHANDLES;
        si.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
        si.hStdOutput = hLog;
        si.hStdError = hLog;
    }

    /* -X utf8: acentos correctos en los mensajes de error */
    swprintf(linea, 4 * MAX_PATH, L"\"%ls\" -X utf8 \"%ls\"", pythonw, script);
    if (!CreateProcessW(pythonw, linea, NULL, NULL, TRUE, CREATE_NO_WINDOW, NULL, carpeta,
                        &si, &pi)) {
        swprintf(mensaje, 4 * MAX_PATH, L"No se pudo iniciar Python (código %lu):\n%ls",
                 GetLastError(), pythonw);
        error(mensaje);
        if (hLog != INVALID_HANDLE_VALUE) CloseHandle(hLog);
        return 1;
    }

    /* 4. Esperar a que se cierre la interfaz y comprobar si hubo errores */
    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD codigo = 0;
    GetExitCodeProcess(pi.hProcess, &codigo);
    CloseHandle(pi.hProcess);
    CloseHandle(pi.hThread);

    LARGE_INTEGER tam;
    tam.QuadPart = 0;
    if (hLog != INVALID_HANDLE_VALUE) {
        GetFileSizeEx(hLog, &tam);
        CloseHandle(hLog);
    }
    if (codigo != 0 && tam.QuadPart > 0) {
        swprintf(mensaje, 4 * MAX_PATH,
                 L"La interfaz se cerró por un error de Python.\n\n"
                 L"El detalle se guardó en:\n%ls\n\n"
                 L"Si dice \"No module named ...\", instala las dependencias en PowerShell:\n"
                 L"   .\\.venv\\Scripts\\Activate.ps1\n"
                 L"   pip install -r requirements.txt", log);
        error(mensaje);
    } else if (tam.QuadPart == 0) {
        DeleteFileW(log);   /* sin errores: no se deja un registro vacío */
    }
    return (int)codigo;
}
