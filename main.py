"""Interfaz de línea de comandos del SISTD (100 % offline).

Uso:
    python main.py --demo                       # paciente de ejemplo
    python main.py --patient examples/paciente_ejemplo.json
    python main.py --demo --json                # salida completa en JSON
    python main.py --gui                        # interfaz gráfica (igual que interfaz.py)

El archivo del paciente es un objeto JSON con las 13 variables (en la
codificación original de UCI); se admiten valores faltantes (null o
ausentes). También se acepta una lista de pacientes.

AVISO: sistema académico y educativo; no sustituye la valoración de un
profesional de la salud.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.pipeline import DecisionSupportSystem
from src.preprocessing import VARIABLES
from src.utils import AVISO_LEGAL, forzar_salida_utf8

# Paciente FICTICIO de demostración (no pertenece al dataset)
PACIENTE_DEMO = {
    "age": 58,
    "sex": 1,
    "cp": 4,
    "trestbps": 150,
    "chol": 270,
    "fbs": 0,
    "restecg": 2,
    "thalach": 128,
    "exang": 1,
    "oldpeak": 2.2,
    "slope": 2,
    "ca": 1,
    "thal": 7,
}


def imprimir_informe(paciente: dict, r: dict) -> None:
    """Muestra la recomendación de forma legible en la consola."""
    linea = "=" * 78
    print(linea)
    print("SISTD · Apoyo a la decisión: riesgo de enfermedad cardíaca")
    print(linea)
    print("Paciente (valores crudos):")
    print("  " + ", ".join(f"{k}={paciente.get(k)}" for k in VARIABLES))
    print(
        f"\nProbabilidad ML calibrada: {r['probabilidad_ml']:.3f}"
        f"   ml_level: {r['ml_level'].upper()}"
        f"   (t_low={r['umbrales']['t_low']}, t_high={r['umbrales']['t_high']})"
    )
    print(f"Etiqueta binaria del ML (p >= t_low): {r['etiqueta_ml']}")
    print(f"Variables del modelo (AG): {', '.join(r['variables_usadas_por_modelo'])}")
    print(f"Descartadas por el AG:     {', '.join(r['variables_descartadas_por_ag'])}")
    cal = r["calidad_datos"]
    print(
        f"Datos faltantes: {cal['variables_faltantes'] or 'ninguno'}"
        f"  (imputed_count = {cal['imputed_count']})"
    )
    print("\nTraza del sistema experto (reglas disparadas, en orden):")
    for t in r["reglas_disparadas"]:
        print(
            f"  {t['orden']:2d}. [etapa {t['etapa']}] {t['id']} ({t['fuente']}, "
            f"{t['estado_verificacion']}): {t['explicacion']}"
        )
    print(f"\nVALIDACIÓN DEL ML: {r['validacion_ml']}")
    print(f"ACCIÓN FINAL:      {r['accion_final']}   (regla {r['regla_ganadora']})")
    if r["hallazgos_secundarios"]:
        print(
            "Hallazgos secundarios: "
            + ", ".join(
                f"{h['id']} {h['accion_final']} ({h['validacion_ml']})"
                for h in r["hallazgos_secundarios"]
            )
        )
    if r["notas"]:
        print("Notas: " + ", ".join(r["notas"]))
    for a in r["advertencias"]:
        print(f"Advertencia: {a}")
    # La explicación completa está en r["explicacion"]; en consola se omiten
    # las líneas de reglas porque la traza ya se mostró arriba.
    resumen = [
        ln
        for ln in r["explicacion"].splitlines()
        if not ln.startswith("  - [") and not ln.startswith("Hechos clínicos inferidos")
    ]
    print("\nExplicación:\n" + "\n".join(resumen))
    print(linea)


def main() -> int:
    forzar_salida_utf8()  # acentos correctos también al redirigir en Windows
    parser = argparse.ArgumentParser(description="SISTD de riesgo cardíaco (académico).")
    grupo = parser.add_mutually_exclusive_group(required=True)
    grupo.add_argument("--demo", action="store_true", help="evaluar el paciente de demostración")
    grupo.add_argument("--patient", type=Path, help="archivo JSON con uno o varios pacientes")
    grupo.add_argument("--gui", action="store_true", help="abrir la interfaz gráfica")
    parser.add_argument("--json", action="store_true", help="imprimir la salida completa en JSON")
    parser.add_argument(
        "--fast", action="store_true", help="usar el modelo del modo rápido (results/rapido/)"
    )
    args = parser.parse_args()

    if args.gui:
        from src.gui import main as abrir_interfaz

        return abrir_interfaz()

    try:
        dss = DecisionSupportSystem.cargar(rapido=args.fast)
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if args.demo:
        pacientes = [PACIENTE_DEMO]
    else:
        try:
            contenido = json.loads(args.patient.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"ERROR: no se pudo leer {args.patient}: {exc}", file=sys.stderr)
            return 1
        pacientes = contenido if isinstance(contenido, list) else [contenido]

    for paciente in pacientes:
        if not isinstance(paciente, dict):
            print(
                "ERROR: cada paciente debe ser un objeto JSON {variable: valor}.", file=sys.stderr
            )
            return 1
        resultado = dss.predict_case(paciente)
        if args.json:
            print(json.dumps(resultado, indent=2, ensure_ascii=False))
        else:
            imprimir_informe(paciente, resultado)
    if args.json:
        print(AVISO_LEGAL, file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
