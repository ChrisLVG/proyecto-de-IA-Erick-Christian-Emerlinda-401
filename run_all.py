"""Regenera TODOS los resultados del proyecto (tablas y figuras) sin
intervención, de principio a fin.

Uso:
    python run_all.py            # modo completo (resultados finales)
    python run_all.py --fast     # modo rápido (pruebas; escribe en results/rapido/)

Orden:
    E1 EDA (train) -> E2 modelos base
    -> DecisionSupportSystem.fit: Etapa A (E3), Etapa B (E4), Etapa C (E6), Etapa D
    -> E5 comparación de selección (CV en train)
    -> DecisionSupportSystem.evaluate: el test se predice UNA sola vez
    -> E7 sistema integrado y E8 test final (desde las predicciones congeladas)
"""

from __future__ import annotations

import argparse
import sys
import time

from src import experimentos as ex
from src.pipeline import DecisionSupportSystem
from src.utils import AVISO_LEGAL, cargar_config, forzar_salida_utf8, obtener_logger

LOG = obtener_logger("run_all")


def main() -> int:
    forzar_salida_utf8()  # acentos correctos también al redirigir en Windows
    parser = argparse.ArgumentParser(description="Ejecuta los experimentos E1–E8.")
    parser.add_argument(
        "--fast",
        action="store_true",
        help="modo rápido (pocas repeticiones/árboles); no para resultados finales",
    )
    args = parser.parse_args()

    cfg = cargar_config(rapido=args.fast)
    LOG.info(AVISO_LEGAL)
    LOG.info("Modo: %s", "RÁPIDO (--fast)" if args.fast else "COMPLETO")
    inicio = time.perf_counter()

    datos = ex.preparar_datos(cfg)
    ex.e1_eda(datos, cfg)
    res_e2 = ex.e2_comparacion_modelos(datos, cfg)

    dss = DecisionSupportSystem(cfg).fit(datos["X_train"], datos["y_train"], res_e2)
    ex.e5_comparacion_seleccion(datos, cfg, dss.eleccion, dss.solucion_ag)

    # ---- Único punto del proyecto que usa el conjunto de test ----
    dss.evaluate(
        datos["X_train"], datos["y_train"], datos["X_test"], datos["y_test"], datos["crudo"]
    )
    ex.e7_sistema_integrado(datos, cfg)
    ex.e8_test_final(datos, cfg)

    LOG.info("Tiempo total: %.1f s", time.perf_counter() - inicio)
    return 0


if __name__ == "__main__":
    sys.exit(main())
