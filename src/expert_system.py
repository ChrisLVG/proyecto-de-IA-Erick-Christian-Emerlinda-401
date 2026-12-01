"""Módulo 2: sistema experto con motor de inferencia de reglas de producción
(encadenamiento hacia adelante), implementado desde cero.

Base de conocimiento: knowledge/rules.json (validada con jsonschema al cargar).

Inferencia en DOS ETAPAS (evita evaluar una negación antes de tiempo):
  Etapa 1: reglas "validacion" y "derivacion" en ciclo reconocer-actuar
           hasta punto fijo (tope de iteraciones). Son MONÓTONAS: solo
           asertan hechos y no pueden usar negación ("ne") ni comparar un
           hecho con `false`. El cargador lo verifica y rechaza el archivo
           si alguna regla de etapa 1 lo incumple.
  Etapa 2: con la memoria de trabajo ya estable, se evalúan las reglas
           "conclusion" (que sí pueden comprobar hecho = false bajo la
           hipótesis de mundo cerrado). Gana la de mayor prioridad; las demás
           que se disparan quedan como hallazgos secundarios.

Resolución de conflictos: mayor prioridad -> mayor especificidad (nº de
condiciones simples) -> orden en el archivo. Refractariedad: cada regla se
dispara como máximo una vez por caso.

El sistema experto NO cambia la etiqueta binaria del ML: produce una acción
final y una validación explícita de la predicción (validacion_ml):
CONFIRMADA / CUESTIONADA / NO_CONCLUYENTE. Nunca emite un "descarte".
"""

from __future__ import annotations

import copy
import json
import math
from numbers import Number
from pathlib import Path
from typing import Any

import jsonschema

from src.preprocessing import VARIABLES
from src.utils import ruta_absoluta

OPERADORES = ("eq", "ne", "lt", "lte", "gt", "gte", "in")
TIPOS_ETAPA_1 = ("validacion", "derivacion")
NOTA_CALIDAD = "VERIFICAR_CALIDAD_DE_DATOS"

# ---------------------------------------------------------------------------
# Esquema JSON de la base de conocimiento
# ---------------------------------------------------------------------------
ESQUEMA_REGLAS: dict = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "required": ["metadata", "reglas"],
    "additionalProperties": False,
    "properties": {
        "metadata": {
            "type": "object",
            "required": ["dominio", "version", "aviso_legal", "fuentes"],
            "properties": {
                "dominio": {"type": "string", "minLength": 1},
                "version": {"type": "string", "minLength": 1},
                "aviso_legal": {"type": "string", "minLength": 1},
                "fuentes": {
                    "type": "object",
                    "minProperties": 1,
                    "patternProperties": {"^S[0-9]+$": {"type": "string"}},
                    "additionalProperties": False,
                },
            },
        },
        "reglas": {"type": "array", "minItems": 1, "items": {"$ref": "#/$defs/regla"}},
    },
    "$defs": {
        "condicion": {
            "oneOf": [
                {
                    "type": "object",
                    "required": ["all"],
                    "additionalProperties": False,
                    "properties": {
                        "all": {"type": "array", "items": {"$ref": "#/$defs/condicion"}}
                    },
                },
                {
                    "type": "object",
                    "required": ["any"],
                    "additionalProperties": False,
                    "properties": {
                        "any": {
                            "type": "array",
                            "minItems": 1,
                            "items": {"$ref": "#/$defs/condicion"},
                        }
                    },
                },
                {
                    "type": "object",
                    "required": ["hecho", "op", "valor"],
                    "additionalProperties": False,
                    "properties": {
                        "hecho": {"type": "string", "minLength": 1},
                        "op": {"enum": list(OPERADORES)},
                        "valor": {},
                    },
                    "if": {"properties": {"op": {"const": "in"}}},
                    "then": {"properties": {"valor": {"type": "array", "minItems": 1}}},
                    "else": {"properties": {"valor": {"type": ["number", "string", "boolean"]}}},
                },
                {
                    "type": "object",
                    "required": ["op", "hechos", "valor"],
                    "additionalProperties": False,
                    "properties": {
                        "op": {"const": "count_true_gte"},
                        "hechos": {"type": "array", "minItems": 1, "items": {"type": "string"}},
                        "valor": {"type": "integer", "minimum": 0},
                    },
                },
            ]
        },
        "regla": {
            "type": "object",
            "required": [
                "id",
                "tipo",
                "prioridad",
                "si",
                "entonces",
                "fuente",
                "estado_verificacion",
                "explicacion",
            ],
            "additionalProperties": False,
            "properties": {
                "id": {"type": "string", "pattern": "^[A-Z][0-9]{2}$"},
                "tipo": {"enum": ["validacion", "derivacion", "conclusion"]},
                "prioridad": {"type": "integer"},
                "si": {"$ref": "#/$defs/condicion"},
                "entonces": {
                    "oneOf": [
                        {
                            "type": "object",
                            "required": ["asertar"],
                            "additionalProperties": False,
                            "properties": {"asertar": {"type": "object", "minProperties": 1}},
                        },
                        {
                            "type": "object",
                            "required": ["accion_final", "validacion_ml"],
                            "additionalProperties": False,
                            "properties": {
                                "accion_final": {"type": "string", "minLength": 1},
                                "validacion_ml": {
                                    "enum": ["CONFIRMADA", "CUESTIONADA", "NO_CONCLUYENTE"]
                                },
                            },
                        },
                    ]
                },
                "fuente": {"type": "string", "pattern": "^S[0-9]+$"},
                "estado_verificacion": {
                    "enum": ["verificada", "por_verificar", "decision_de_diseno"]
                },
                "explicacion": {"type": "string", "minLength": 1},
            },
        },
    },
}


class ErrorBaseConocimiento(ValueError):
    """La base de conocimiento no es válida (esquema o semántica)."""


# ---------------------------------------------------------------------------
# Utilidades sobre condiciones
# ---------------------------------------------------------------------------
def _hojas(cond: dict):
    """Itera las condiciones simples y de conteo (las 'hojas')."""
    if "all" in cond:
        for c in cond["all"]:
            yield from _hojas(c)
    elif "any" in cond:
        for c in cond["any"]:
            yield from _hojas(c)
    else:
        yield cond


def especificidad(regla: dict) -> int:
    """Nº de condiciones simples de la regla (criterio de desempate)."""
    return sum(1 for _ in _hojas(regla["si"]))


def hechos_referenciados(cond: dict) -> set[str]:
    """Nombres de hechos que aparecen en una condición."""
    nombres = set()
    for h in _hojas(cond):
        nombres.update(h["hechos"] if h.get("op") == "count_true_gte" else [h["hecho"]])
    return nombres


def validar_base(datos: dict) -> None:
    """Valida esquema (jsonschema) + reglas semánticas:

    - ids únicos; las fuentes citadas existen en metadata.fuentes;
    - 'conclusion' <-> entonces con accion_final; etapa 1 <-> entonces con asertar;
    - MONOTONÍA de la etapa 1: sin 'ne', sin comparar con `false` y sin
      asertar `false`.
    """
    try:
        jsonschema.validate(datos, ESQUEMA_REGLAS)
    except jsonschema.ValidationError as exc:
        ruta = "/".join(str(p) for p in exc.absolute_path)
        raise ErrorBaseConocimiento(f"Esquema inválido en '{ruta}': {exc.message}") from exc

    fuentes = set(datos["metadata"]["fuentes"])
    vistos = set()
    for r in datos["reglas"]:
        if r["id"] in vistos:
            raise ErrorBaseConocimiento(f"Id de regla duplicado: {r['id']}")
        vistos.add(r["id"])
        if r["fuente"] not in fuentes:
            raise ErrorBaseConocimiento(f"{r['id']}: fuente {r['fuente']} no está en metadata")
        es_conclusion = r["tipo"] == "conclusion"
        if es_conclusion != ("accion_final" in r["entonces"]):
            raise ErrorBaseConocimiento(
                f"{r['id']}: las conclusiones (y solo ellas) deben tener accion_final"
            )
        if not es_conclusion:
            for h in _hojas(r["si"]):
                if h.get("op") == "ne":
                    raise ErrorBaseConocimiento(f"{r['id']}: la etapa 1 no admite negación ('ne')")
                if h.get("valor") is False:
                    raise ErrorBaseConocimiento(
                        f"{r['id']}: la etapa 1 no puede comparar un hecho con false"
                    )
            if any(v is False for v in r["entonces"]["asertar"].values()):
                raise ErrorBaseConocimiento(f"{r['id']}: la etapa 1 no puede asertar false")


# ---------------------------------------------------------------------------
# Motor de inferencia
# ---------------------------------------------------------------------------
def _es_numero(x) -> bool:
    return isinstance(x, Number) and not isinstance(x, bool)


def _faltante(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


def _iguales(a, b) -> bool:
    """Igualdad con comparación numérica (3.0 == 3) y sin mezclar bool con
    números (True no es igual a 1 para el motor)."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if _es_numero(a) and _es_numero(b):
        return float(a) == float(b)
    return a == b


class SistemaExperto:
    """Motor de encadenamiento hacia adelante en dos etapas.

    Args:
        ruta_reglas: ruta al JSON (por defecto knowledge/rules.json).
        max_iteraciones: tope de ciclos de la etapa 1.
        base: diccionario de reglas ya cargado (alternativa a la ruta;
            útil en pruebas).
    """

    def __init__(
        self,
        ruta_reglas: str | Path | None = None,
        max_iteraciones: int = 100,
        base: dict | None = None,
    ):
        if base is None:
            ruta = ruta_absoluta(ruta_reglas or "knowledge/rules.json")
            with open(ruta, encoding="utf-8") as f:
                base = json.load(f)
        validar_base(base)
        self.base = base
        self.metadata = base["metadata"]
        self.reglas = base["reglas"]
        self.max_iteraciones = max_iteraciones
        # Hechos booleanos que alguna regla puede asertar: inician en false
        self.hechos_booleanos = sorted(
            {
                k
                for r in self.reglas
                if "asertar" in r["entonces"]
                for k, v in r["entonces"]["asertar"].items()
                if isinstance(v, bool)
            }
        )

    # --- construcción de hechos -------------------------------------------
    @staticmethod
    def construir_hechos(paciente: dict, ml_level: str, imputed_count: int) -> dict:
        """Hechos de entrada con los valores CRUDOS de las 13 variables (sin
        imputar ni recortar), imputed_count, ml_level y el derivado
        hr_pct_pred = thalach / (220 - age) si age < 220.
        """
        hechos: dict[str, Any] = {}
        for v in VARIABLES:
            valor = paciente.get(v)
            if isinstance(valor, str):
                try:
                    valor = float(valor)
                except ValueError:
                    valor = None
            hechos[v] = None if _faltante(valor) else valor
        hechos["imputed_count"] = int(imputed_count)
        hechos["ml_level"] = ml_level
        age, thalach = hechos.get("age"), hechos.get("thalach")
        if _es_numero(age) and _es_numero(thalach) and age < 220:
            hechos["hr_pct_pred"] = float(thalach) / (220.0 - float(age))
        return hechos

    # --- evaluación de condiciones ----------------------------------------
    def evaluar(self, cond: dict, mt: dict) -> bool:
        """Evalúa recursivamente una condición sobre la memoria de trabajo.
        Un hecho ausente o faltante hace FALSA cualquier comparación simple."""
        if "all" in cond:
            return all(self.evaluar(c, mt) for c in cond["all"])
        if "any" in cond:
            return any(self.evaluar(c, mt) for c in cond["any"])
        op = cond["op"]
        if op == "count_true_gte":
            return sum(1 for h in cond["hechos"] if mt.get(h) is True) >= cond["valor"]
        valor_mt, objetivo = mt.get(cond["hecho"]), cond["valor"]
        if _faltante(valor_mt):
            return False
        if op == "eq":
            return _iguales(valor_mt, objetivo)
        if op == "ne":
            return not _iguales(valor_mt, objetivo)
        if op == "in":
            return any(_iguales(valor_mt, o) for o in objetivo)
        if not (_es_numero(valor_mt) and _es_numero(objetivo)):
            return False  # orden solo entre números
        a, b = float(valor_mt), float(objetivo)
        return {"lt": a < b, "lte": a <= b, "gt": a > b, "gte": a >= b}[op]

    # --- resolución de conflictos -----------------------------------------
    def _ordenar(self, candidatas: list[tuple[int, dict]]) -> list[tuple[int, dict]]:
        """Prioridad desc -> especificidad desc -> orden en el archivo."""
        return sorted(candidatas, key=lambda t: (-t[1]["prioridad"], -especificidad(t[1]), t[0]))

    @staticmethod
    def _entrada_traza(orden: int, etapa: int, regla: dict, extra: dict) -> dict:
        return {
            "orden": orden,
            "etapa": etapa,
            "id": regla["id"],
            "tipo": regla["tipo"],
            "prioridad": regla["prioridad"],
            "fuente": regla["fuente"],
            "estado_verificacion": regla["estado_verificacion"],
            "explicacion": regla["explicacion"],
            **extra,
        }

    # --- inferencia ---------------------------------------------------------
    def inferir(self, hechos: dict) -> dict:
        """Ejecuta las dos etapas sobre una COPIA de `hechos`.

        Returns:
            dict con accion_final, validacion_ml, regla_ganadora,
            hallazgos_secundarios, notas, traza, hechos_finales, iteraciones
            y advertencias.
        """
        mt = {h: False for h in self.hechos_booleanos}
        mt.update(copy.deepcopy(hechos))
        traza, advertencias, disparadas = [], [], set()

        # ---- Etapa 1: validación + derivación hasta punto fijo ------------
        etapa1 = [(i, r) for i, r in enumerate(self.reglas) if r["tipo"] in TIPOS_ETAPA_1]
        iteraciones = 0
        while iteraciones < self.max_iteraciones:
            conflicto = [
                (i, r)
                for i, r in etapa1
                if r["id"] not in disparadas and self.evaluar(r["si"], mt)
            ]
            if not conflicto:
                break  # punto fijo alcanzado
            iteraciones += 1
            _, regla = self._ordenar(conflicto)[0]  # una regla por ciclo
            disparadas.add(regla["id"])
            asertados = {}
            for hecho, valor in regla["entonces"]["asertar"].items():
                previo = mt.get(hecho)
                if not _faltante(previo) and previo is not False and not _iguales(previo, valor):
                    advertencias.append(
                        f"{regla['id']} cambia '{hecho}' de {previo!r} a {valor!r}"
                    )
                mt[hecho] = valor
                asertados[hecho] = valor
            traza.append(self._entrada_traza(len(traza) + 1, 1, regla, {"asertados": asertados}))
        else:
            advertencias.append(
                f"Etapa 1 detenida por el tope de {self.max_iteraciones} iteraciones"
            )

        # ---- Etapa 2: conclusiones sobre la memoria estable ---------------
        etapa2 = [(i, r) for i, r in enumerate(self.reglas) if r["tipo"] == "conclusion"]
        # Las conclusiones SIN condiciones (red de seguridad, C99) solo se
        # consideran si ninguna otra conclusión se dispara: así no aparecen
        # como "hallazgo secundario" vacío en todos los casos.
        con_cond = [(i, r) for i, r in etapa2 if especificidad(r) > 0]
        red = [(i, r) for i, r in etapa2 if especificidad(r) == 0]
        concl = self._ordenar([(i, r) for i, r in con_cond if self.evaluar(r["si"], mt)])
        if not concl:
            concl = self._ordenar([(i, r) for i, r in red if self.evaluar(r["si"], mt)])
        for _, regla in concl:
            traza.append(
                self._entrada_traza(
                    len(traza) + 1,
                    2,
                    regla,
                    {
                        "accion_final": regla["entonces"]["accion_final"],
                        "validacion_ml": regla["entonces"]["validacion_ml"],
                    },
                )
            )
        if concl:
            ganadora = concl[0][1]
            accion = ganadora["entonces"]["accion_final"]
            validacion = ganadora["entonces"]["validacion_ml"]
        else:  # imposible si existe C99 (sin condiciones), pero se cubre
            ganadora, accion, validacion = None, "SIN_CONCLUSION_REVISION_MANUAL", "NO_CONCLUYENTE"

        notas = (
            [NOTA_CALIDAD]
            if (mt.get("dato_atipico") is True or mt.get("dato_imputado") is True)
            else []
        )
        return {
            "accion_final": accion,
            "validacion_ml": validacion,
            "regla_ganadora": ganadora["id"] if ganadora else None,
            "hallazgos_secundarios": [
                {
                    "id": r["id"],
                    "accion_final": r["entonces"]["accion_final"],
                    "validacion_ml": r["entonces"]["validacion_ml"],
                    "prioridad": r["prioridad"],
                    "explicacion": r["explicacion"],
                }
                for _, r in concl[1:]
            ],
            "notas": notas,
            "traza": traza,
            "hechos_finales": mt,
            "iteraciones_etapa_1": iteraciones,
            "advertencias": advertencias,
        }

    def evaluar_paciente(self, paciente: dict, ml_level: str, imputed_count: int) -> dict:
        """Atajo: construye los hechos crudos e infiere."""
        return self.inferir(self.construir_hechos(paciente, ml_level, imputed_count))

    def fuente(self, codigo: str) -> str:
        """Texto de una fuente de metadata (S1..S6)."""
        return self.metadata["fuentes"].get(codigo, "")
