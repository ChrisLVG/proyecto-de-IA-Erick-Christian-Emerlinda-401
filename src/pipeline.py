"""Clase integradora del SISTD: une los tres módulos.

Entrenamiento (`fit`, en este orden y SOLO con datos de train):
  Etapa A (Módulo 1): comparación RF vs SVM con las 13 variables, elección
          por F1 medio en CV (anidada) y GridSearchCV pequeño.
  Etapa B (Módulo 3): el AG usa el modelo e hiperparámetros elegidos para
          seleccionar el subconjunto de variables.
  Etapa C (Módulo 1): re-ajuste del GridSearch sobre el subconjunto,
          calibración (sigmoide, cv=5) y umbrales t_low / t_high a partir de
          probabilidades OOF.
  Etapa D (Módulo 2): el sistema experto no se entrena; carga rules.json.

Inferencia (`predict_case`):
  paciente (dict, admite faltantes)
   -> (a) se conservan los valores CRUDOS y se calculan los indicadores de
          calidad (qué variables se imputarán)
   -> (b) pipeline ML con las variables del AG -> probabilidad calibrada
          -> ml_level
   -> (c) motor de reglas con los valores CRUDOS de las 13 variables
          (incluidas las descartadas por el AG) + ml_level
   -> salida (acción final, validación del ML, traza, explicación, aviso).

Evaluación (`evaluate`): el test se predice UNA sola vez y las predicciones
se guardan "congeladas"; E7 y E8 se calculan solo a partir de ese archivo.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src import evaluation as ev
from src.expert_system import SistemaExperto, hechos_referenciados
from src.preprocessing import VARIABLES, build_pipeline, indicadores_calidad, tipar_dataset
from src.utils import AVISO_LEGAL, cargar_config, obtener_logger, ruta_absoluta

LOG = obtener_logger("pipeline")

ARCHIVO_CONGELADAS = "predicciones_test_congeladas"
ARCHIVO_CONGELADAS_ALEATORIOS = "predicciones_test_aleatorios_e5"

TEXTO_VALIDACION = {
    "CONFIRMADA": "La evidencia clínica RESPALDA la predicción del modelo.",
    "CUESTIONADA": "La evidencia clínica DISCREPA de la predicción del modelo: "
    "la predicción queda filtrada para revisión.",
    "NO_CONCLUYENTE": "La evidencia no permite confirmar ni cuestionar la predicción del modelo.",
}


class DecisionSupportSystem:
    """Sistema de soporte a la decisión: ML + AG + sistema experto.

    Args:
        cfg: configuración (por defecto config/config.yaml).
        rapido: usa el modo --fast si `cfg` es None.
    """

    def __init__(self, cfg: dict | None = None, rapido: bool = False):
        self.cfg = cfg or cargar_config(rapido=rapido)
        self.sistema_experto = SistemaExperto(self.cfg["rutas"]["reglas"])
        self.ajustado = False

    # ------------------------------------------------------------------
    # Entrenamiento
    # ------------------------------------------------------------------
    def fit(
        self, X_train: pd.DataFrame, y_train: pd.Series, resultados_e2: dict | None = None
    ) -> "DecisionSupportSystem":
        """Ejecuta las etapas A-D usando SOLO train (ver docstring del módulo).

        Cada etapa reutiliza el código de los experimentos E3, E4 y E6, que
        además dejan sus tablas y figuras en results/. `resultados_e2`
        (opcional) solo sirve para dibujar la figura comparativa de E3.
        """
        from src import experimentos as ex

        datos = {"X_train": X_train, "y_train": y_train}
        LOG.info("Etapa A (Módulo 1): comparación y ajuste de modelos con las 13 variables")
        res_a = ex.e3_hiperparametros(datos, self.cfg, resultados_e2)
        self.eleccion = res_a["eleccion"]
        LOG.info(
            "Etapa B (Módulo 3): AG para seleccionar variables con %s",
            self.eleccion["modelo_elegido"],
        )
        res_b = ex.e4_algoritmo_genetico(datos, self.cfg, self.eleccion)
        self.solucion_ag = res_b["solucion"]
        LOG.info(
            "Etapa C (Módulo 1): re-ajuste, calibración y umbrales con %d variables",
            len(self.solucion_ag["variables"]),
        )
        res_c = ex.e6_calibracion(datos, self.cfg, self.eleccion, self.solucion_ag)
        LOG.info(
            "Etapa D (Módulo 2): base de conocimiento cargada (%d reglas, sin entrenamiento)",
            len(self.sistema_experto.reglas),
        )
        self._desde_paquete(res_c["paquete"])
        self.resultados_fit = {"etapa_a": res_a, "etapa_b": res_b, "etapa_c": res_c}
        return self

    def _desde_paquete(self, paquete: dict) -> None:
        self.modelo = paquete["modelo_calibrado"]
        self.variables = list(paquete["variables"])
        self.nombre_modelo = paquete["modelo"]
        self.hiperparametros = paquete["hiperparametros"]
        self.t_low = float(paquete["umbrales"]["t_low"])
        self.t_high = float(paquete["umbrales"]["t_high"])
        self.ajustado = True

    @classmethod
    def cargar(cls, cfg: dict | None = None, rapido: bool = False) -> "DecisionSupportSystem":
        """Carga el modelo final guardado (inferencia 100 % offline)."""
        dss = cls(cfg, rapido)
        ruta = ruta_absoluta(dss.cfg["rutas"]["modelos"]) / "modelo_final.joblib"
        if not ruta.exists():
            raise FileNotFoundError(f"No existe {ruta}. Ejecuta primero: python run_all.py")
        dss._desde_paquete(joblib.load(ruta))
        return dss

    # ------------------------------------------------------------------
    # Inferencia
    # ------------------------------------------------------------------
    def probabilidad(self, X: pd.DataFrame) -> np.ndarray:
        """Probabilidad calibrada de enfermedad para X tipado (13 columnas)."""
        self._comprobar()
        return self.modelo.predict_proba(X)[:, 1]

    def predict_case(self, patient: dict) -> dict:
        """Recomendación completa para UN paciente (dict con las 13 variables;
        se admiten faltantes, que el modelo imputa y el motor trata como
        desconocidos)."""
        self._comprobar()
        desconocidas = sorted(set(patient) - set(VARIABLES))
        crudo = {v: patient.get(v) for v in VARIABLES}  # (a) valores crudos

        calidad = indicadores_calidad(crudo, self.variables)
        X, _ = tipar_dataset(crudo)  # (b) ML
        p = float(self.probabilidad(X)[0])
        nivel = ev.nivel_ml(p, self.t_low, self.t_high)
        res = self.sistema_experto.evaluar_paciente(  # (c) reglas
            crudo, nivel, calidad["imputed_count"]
        )

        descartadas = [v for v in VARIABLES if v not in self.variables]
        usadas_por_reglas = self._variables_usadas_por_reglas(res["traza"])
        salida = {
            "probabilidad_ml": round(p, 4),
            "ml_level": nivel,
            "etiqueta_ml": int(p >= self.t_low),
            "umbrales": {"t_low": round(self.t_low, 4), "t_high": round(self.t_high, 4)},
            "modelo": self.nombre_modelo,
            "variables_usadas_por_modelo": list(self.variables),
            "variables_descartadas_por_ag": descartadas,
            "variables_descartadas_usadas_por_reglas": [
                v for v in descartadas if v in usadas_por_reglas
            ],
            "calidad_datos": calidad,
            "reglas_disparadas": [
                {
                    k: t[k]
                    for k in (
                        "orden",
                        "etapa",
                        "id",
                        "tipo",
                        "fuente",
                        "estado_verificacion",
                        "explicacion",
                    )
                }
                for t in res["traza"]
            ],
            "regla_ganadora": res["regla_ganadora"],
            "validacion_ml": res["validacion_ml"],
            "accion_final": res["accion_final"],
            "hallazgos_secundarios": res["hallazgos_secundarios"],
            "notas": res["notas"],
            "advertencias": res["advertencias"]
            + ([f"Variables desconocidas ignoradas: {desconocidas}"] if desconocidas else []),
            "aviso_legal": AVISO_LEGAL,
        }
        salida["explicacion"] = self._explicar(salida, res)
        return salida

    def _variables_usadas_por_reglas(self, traza: list[dict]) -> set[str]:
        por_id = {r["id"]: r for r in self.sistema_experto.reglas}
        usadas = set()
        for t in traza:
            if t["etapa"] == 1:
                usadas |= hechos_referenciados(por_id[t["id"]]["si"]) & set(VARIABLES)
        return usadas

    def _explicar(self, s: dict, res: dict) -> str:
        """Explicación en español, legible por una persona."""
        lineas = [
            f"Probabilidad calibrada de enfermedad cardíaca: {s['probabilidad_ml']:.2f} "
            f"(nivel {s['ml_level'].upper()}; bajo < {self.t_low:.2f} <= incierto < "
            f"{self.t_high:.2f} <= alto).",
            f"El modelo ({self.nombre_modelo.upper()}) usa las {len(self.variables)} variables "
            f"elegidas por el algoritmo genético: {', '.join(self.variables)}.",
        ]
        cal = s["calidad_datos"]
        if cal["variables_faltantes"]:
            lineas.append(
                f"Faltan datos de: {', '.join(cal['variables_faltantes'])}"
                + (
                    f" (el modelo imputa: {', '.join(cal['imputadas_por_modelo'])})"
                    if cal["imputadas_por_modelo"]
                    else " (el modelo no usa esas variables)"
                )
                + "."
            )
        hallazgos = [t for t in res["traza"] if t["etapa"] == 1]
        if hallazgos:
            lineas.append("Hechos clínicos inferidos por el sistema experto:")
            lineas += [f"  - [{t['id']}] {t['explicacion']}" for t in hallazgos]
        if s["variables_descartadas_usadas_por_reglas"]:
            lineas.append(
                "Conocimiento complementario: las reglas usaron variables que el AG "
                f"descartó del modelo ({', '.join(s['variables_descartadas_usadas_por_reglas'])})."
            )
        ganadora = next((t for t in res["traza"] if t["id"] == res["regla_ganadora"]), None)
        lineas.append(
            f"Validación de la predicción: {s['validacion_ml']}. "
            f"{TEXTO_VALIDACION[s['validacion_ml']]}"
        )
        if ganadora:
            lineas.append(f"Regla decisiva [{ganadora['id']}]: {ganadora['explicacion']}")
        lineas.append(f"Acción recomendada: {s['accion_final']}.")
        if s["notas"]:
            lineas.append(
                "Nota: "
                + ", ".join(s["notas"])
                + " (dato atípico o imputado; revisar la captura de datos)."
            )
        lineas.append(AVISO_LEGAL)
        return "\n".join(lineas)

    # ------------------------------------------------------------------
    # Evaluación única del test
    # ------------------------------------------------------------------
    def evaluate(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        crudo: pd.DataFrame,
    ) -> pd.DataFrame:
        """Predice el test UNA sola vez y guarda las predicciones congeladas.

        Incluye, en el mismo paso: el sistema final (probabilidad calibrada,
        ml_level, acción y validación del sistema experto), los dos modelos
        base de E2/E3 (RF y SVM con las 13 variables e hiperparámetros de E3,
        umbral 0.5) y las variantes de E5 (AG, filtro, aleatorios). Todos se
        ajustan con train; ninguna decisión usa el test.
        """
        from src.experimentos import cargar_solucion_ag
        from src.genetic_algorithm import FiltroInfoMutua
        from src.models import crear_modelo

        self._comprobar()
        cfg = self.cfg
        fiqr = cfg["atipicos"]["factor_iqr"]
        eleccion = json.loads(
            (ruta_absoluta(cfg["rutas"]["tablas"]) / "e3_modelo_elegido.json").read_text(
                encoding="utf-8"
            )
        )
        solucion = cargar_solucion_ag(cfg)

        def _ajustar_predecir(nombre, hp, variables, paso_previo=None):
            pipe = build_pipeline(crear_modelo(nombre, cfg, **hp), variables, fiqr, paso_previo)
            pipe.fit(X_train, y_train)
            pred = pipe.predict(X_test)
            score = (
                pipe.predict_proba(X_test)[:, 1]
                if hasattr(pipe, "predict_proba") and nombre != "svm"
                else pipe.decision_function(X_test)
            )
            return pred, score

        # 1) Sistema final (ML calibrado + sistema experto)
        p = self.probabilidad(X_test)
        filas = []
        for i, (idx, pi) in enumerate(zip(X_test.index, p)):
            caso = {
                v: (None if pd.isna(crudo.loc[idx, v]) else float(crudo.loc[idx, v]))
                for v in VARIABLES
            }
            cal = indicadores_calidad(caso, self.variables)
            nivel = ev.nivel_ml(pi, self.t_low, self.t_high)
            r = self.sistema_experto.evaluar_paciente(caso, nivel, cal["imputed_count"])
            filas.append(
                {
                    "fila_csv": idx,
                    "y_real": int(y_test.loc[idx]),
                    "sex": caso["sex"],
                    "p_final": pi,
                    "ml_level": nivel,
                    "etiqueta_final": int(pi >= self.t_low),
                    "etiqueta_final_05": int(pi >= 0.5),
                    "regla_ganadora": r["regla_ganadora"],
                    "accion_final": r["accion_final"],
                    "validacion_ml": r["validacion_ml"],
                    "nota_calidad": ";".join(r["notas"]),
                    "imputed_count": cal["imputed_count"],
                }
            )
        cong = pd.DataFrame(filas)

        # 2) Modelos base (13 variables, hiperparámetros de E3, umbral 0.5)
        for nombre in ("random_forest", "svm"):
            pred, score = _ajustar_predecir(
                nombre, eleccion["hiperparametros_todos"][nombre], VARIABLES
            )
            cong[f"{nombre}_pred"], cong[f"{nombre}_score"] = pred, score

        # 3) Variantes de E5 con el modelo elegido (umbral 0.5)
        nombre, hp = eleccion["modelo_elegido"], eleccion["hiperparametros"]
        for clave, variables, previo in [
            ("e5_ag", solucion["variables"], None),
            (
                "e5_filtro_mi",
                VARIABLES,
                FiltroInfoMutua(k=solucion["n_variables"], semilla=cfg["semilla_global"]),
            ),
        ]:
            cong[f"{clave}_pred"], cong[f"{clave}_score"] = _ajustar_predecir(
                nombre, hp, variables, previo
            )
        aleatorios = pd.read_csv(
            ruta_absoluta(cfg["rutas"]["tablas"]) / "e5_subconjuntos_aleatorios.csv"
        )
        cong_alea = pd.DataFrame({"fila_csv": cong["fila_csv"], "y_real": cong["y_real"]})
        for _, fila in aleatorios.iterrows():
            pred, _ = _ajustar_predecir(nombre, hp, fila["variables"].split())
            cong_alea[f"subconjunto_{int(fila['subconjunto'])}"] = pred

        ev.guardar_tabla(cong.round(6), ARCHIVO_CONGELADAS, cfg, index=False)
        ev.guardar_tabla(cong_alea, ARCHIVO_CONGELADAS_ALEATORIOS, cfg, index=False)
        LOG.info("Test evaluado UNA vez: %d casos; predicciones congeladas guardadas", len(cong))
        return cong

    def _comprobar(self):
        if not self.ajustado:
            raise RuntimeError(
                "El sistema no está ajustado: usa fit() o DecisionSupportSystem.cargar()."
            )


def cargar_congeladas(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Lee las predicciones de test congeladas (única fuente de E7 y E8)."""
    base = ruta_absoluta(cfg["rutas"]["tablas"])
    ruta = base / f"{ARCHIVO_CONGELADAS}.csv"
    if not ruta.exists():
        raise FileNotFoundError(
            "No hay predicciones congeladas: ejecuta DecisionSupportSystem.evaluate()."
        )
    return pd.read_csv(ruta), pd.read_csv(base / f"{ARCHIVO_CONGELADAS_ALEATORIOS}.csv")
