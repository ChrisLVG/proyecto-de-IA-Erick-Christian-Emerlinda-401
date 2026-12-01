"""Módulo 3: algoritmo genético (AG) DESDE CERO con numpy para la
selección de características.

Representación
    Cromosoma binario de longitud 13: un gen por variable ORIGINAL (no por
    columna one-hot). gen = 1 => la variable entra al modelo.
    Restricción: al menos `min_activas` (3) genes activos; los cromosomas
    que no la cumplen se REPARAN activando genes al azar.

Aptitud (fitness)
    fitness = F1 medio en CV estratificada 5-fold sobre train
              - lambda * (n_activas / 13)
    con los MISMOS splits fijos para todos los cromosomas y generaciones
    (fitness determinista y comparable) y caché para cromosomas repetidos.
    El pipeline evaluado es build_pipeline(modelo_elegido, variables_activas).

Operadores
    Selección por torneo (k=3), cruce uniforme (p=0.8), mutación bit a bit
    (p=1/13), elitismo (2) y reparación tras cada operador.

Limitación (documentada en el README): el fitness medido en CV sobre train
es optimista para el subconjunto elegido; la medida honesta es el test final.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

from src.preprocessing import BINARIAS, NOMINALES, ORDINALES, VARIABLES, build_pipeline

N_GENES = len(VARIABLES)


def cromosoma_a_variables(cromosoma) -> list[str]:
    """Traduce el vector binario a la lista de variables activas."""
    return [v for v, g in zip(VARIABLES, cromosoma) if g]


def variables_a_cromosoma(variables) -> np.ndarray:
    """Traduce una lista de variables al vector binario de 13 genes."""
    s = set(variables)
    return np.array([1 if v in s else 0 for v in VARIABLES], dtype=np.int8)


def cromosoma_a_texto(cromosoma) -> str:
    """Representación compacta '1011...' (clave de la caché y de las tablas)."""
    return "".join(str(int(g)) for g in cromosoma)


# ---------------------------------------------------------------------------
# Función de aptitud
# ---------------------------------------------------------------------------
class FitnessF1:
    """Evalúa cromosomas con F1 en CV de folds FIJOS y penalización por tamaño.

    Los splits se calculan una sola vez en el constructor; así el fitness de
    un cromosoma es siempre el mismo (determinista) sin importar la semilla
    del AG ni la generación. La caché es compartida entre ejecuciones del AG
    con distintas semillas (mismo modelo, mismos datos, mismos folds).
    """

    def __init__(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        modelo: BaseEstimator,
        n_folds: int = 5,
        lambda_pen: float = 0.01,
        semilla_folds: int = 42,
        factor_iqr: float = 1.5,
    ):
        self.X, self.y = X, np.asarray(y)
        self.modelo = modelo
        self.lambda_pen = lambda_pen
        self.factor_iqr = factor_iqr
        cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=semilla_folds)
        self.splits = list(cv.split(X, self.y))
        self.cache: dict[str, dict] = {}
        self.n_evaluaciones = 0  # evaluaciones reales (entrenamientos de CV)
        self.n_consultas = 0  # llamadas totales (incluye aciertos de caché)

    def f1_cv(self, variables: list[str]) -> np.ndarray:
        """F1 de cada fold para el subconjunto `variables` (sin caché)."""
        puntuaciones = []
        for idx_tr, idx_va in self.splits:
            pipe = build_pipeline(self.modelo, variables, self.factor_iqr)
            pipe.fit(self.X.iloc[idx_tr], self.y[idx_tr])
            pred = pipe.predict(self.X.iloc[idx_va])
            puntuaciones.append(f1_score(self.y[idx_va], pred, zero_division=0))
        return np.asarray(puntuaciones)

    def evaluar(self, cromosoma) -> dict:
        """Devuelve {'fitness', 'f1', 'n_activas'} usando la caché."""
        self.n_consultas += 1
        clave = cromosoma_a_texto(cromosoma)
        if clave not in self.cache:
            variables = cromosoma_a_variables(cromosoma)
            f1s = self.f1_cv(variables)
            n = len(variables)
            self.cache[clave] = {
                "fitness": float(f1s.mean() - self.lambda_pen * n / N_GENES),
                "f1": float(f1s.mean()),
                "f1_std": float(f1s.std(ddof=1)),
                "n_activas": n,
            }
            self.n_evaluaciones += 1
        return self.cache[clave]

    def __call__(self, cromosoma) -> float:
        return self.evaluar(cromosoma)["fitness"]


# ---------------------------------------------------------------------------
# Algoritmo genético
# ---------------------------------------------------------------------------
@dataclass
class ResultadoAG:
    """Resultado de una ejecución del AG."""

    semilla: int
    mejor_cromosoma: np.ndarray
    mejor_fitness: float
    historial: pd.DataFrame
    segundos: float
    evaluaciones_nuevas: int
    consultas: int
    variables: list[str] = field(default_factory=list)


class AlgoritmoGenetico:
    """AG generacional con elitismo para vectores binarios de 13 genes.

    Args:
        fitness: callable cromosoma -> float (se MAXIMIZA).
        poblacion, generaciones, torneo_k, prob_cruce, elitismo, min_activas:
            parámetros clásicos (ver config.yaml).
        prob_mutacion: probabilidad de invertir cada bit (None => 1/13).
        semilla: semilla del generador propio (np.random.default_rng).
    """

    def __init__(
        self,
        fitness,
        poblacion: int = 30,
        generaciones: int = 30,
        torneo_k: int = 3,
        prob_cruce: float = 0.8,
        prob_mutacion: float | None = None,
        elitismo: int = 2,
        min_activas: int = 3,
        semilla: int = 0,
        n_genes: int = N_GENES,
    ):
        if elitismo >= poblacion:
            raise ValueError("El elitismo debe ser menor que la población")
        self.fitness = fitness
        self.poblacion = poblacion
        self.generaciones = generaciones
        self.torneo_k = torneo_k
        self.prob_cruce = prob_cruce
        self.prob_mutacion = prob_mutacion if prob_mutacion is not None else 1.0 / n_genes
        self.elitismo = elitismo
        self.min_activas = min_activas
        self.semilla = semilla
        self.n_genes = n_genes
        self.rng = np.random.default_rng(semilla)

    # --- operadores -------------------------------------------------------
    def reparar(self, crom: np.ndarray) -> np.ndarray:
        """Activa genes al azar hasta cumplir el mínimo de variables activas."""
        crom = crom.copy()
        faltan = self.min_activas - int(crom.sum())
        if faltan > 0:
            apagados = np.flatnonzero(crom == 0)
            crom[self.rng.choice(apagados, size=faltan, replace=False)] = 1
        return crom

    def poblacion_inicial(self) -> np.ndarray:
        """Bits aleatorios (p = 0.5) reparados."""
        pob = self.rng.integers(0, 2, size=(self.poblacion, self.n_genes), dtype=np.int8)
        return np.array([self.reparar(c) for c in pob])

    def torneo(self, pob: np.ndarray, apt: np.ndarray) -> np.ndarray:
        """Elige k individuos al azar y devuelve el de mayor aptitud."""
        idx = self.rng.choice(len(pob), size=self.torneo_k, replace=False)
        return pob[idx[np.argmax(apt[idx])]]

    def cruce_uniforme(self, p1: np.ndarray, p2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Con prob. `prob_cruce`, cada gen se toma de uno u otro padre (50 %)."""
        if self.rng.random() >= self.prob_cruce:
            return p1.copy(), p2.copy()
        mascara = self.rng.random(self.n_genes) < 0.5
        h1 = np.where(mascara, p1, p2).astype(np.int8)
        h2 = np.where(mascara, p2, p1).astype(np.int8)
        return h1, h2

    def mutar(self, crom: np.ndarray) -> np.ndarray:
        """Invierte cada bit con probabilidad `prob_mutacion`."""
        voltear = self.rng.random(self.n_genes) < self.prob_mutacion
        return np.where(voltear, 1 - crom, crom).astype(np.int8)

    # --- bucle principal --------------------------------------------------
    def ejecutar(self, verbose: bool = False) -> ResultadoAG:
        inicio = time.perf_counter()
        evals_antes = getattr(self.fitness, "n_evaluaciones", 0)
        consultas_antes = getattr(self.fitness, "n_consultas", 0)

        pob = self.poblacion_inicial()
        apt = np.array([self.fitness(c) for c in pob])
        mejor_c, mejor_f = pob[np.argmax(apt)].copy(), float(apt.max())
        historial = [self._registro(0, pob, apt, mejor_c, mejor_f)]

        for gen in range(1, self.generaciones + 1):
            orden = np.argsort(-apt, kind="stable")
            nueva = [pob[i].copy() for i in orden[: self.elitismo]]  # elitismo
            while len(nueva) < self.poblacion:
                p1, p2 = self.torneo(pob, apt), self.torneo(pob, apt)
                h1, h2 = self.cruce_uniforme(p1, p2)
                nueva.append(self.reparar(self.mutar(h1)))
                if len(nueva) < self.poblacion:
                    nueva.append(self.reparar(self.mutar(h2)))
            pob = np.array(nueva)
            apt = np.array([self.fitness(c) for c in pob])
            if apt.max() > mejor_f:
                mejor_c, mejor_f = pob[np.argmax(apt)].copy(), float(apt.max())
            historial.append(self._registro(gen, pob, apt, mejor_c, mejor_f))
            if verbose:
                print(f"gen {gen:3d}  mejor={mejor_f:.4f}  media={apt.mean():.4f}")

        return ResultadoAG(
            semilla=self.semilla,
            mejor_cromosoma=mejor_c,
            mejor_fitness=mejor_f,
            historial=pd.DataFrame(historial),
            segundos=time.perf_counter() - inicio,
            evaluaciones_nuevas=getattr(self.fitness, "n_evaluaciones", 0) - evals_antes,
            consultas=getattr(self.fitness, "n_consultas", 0) - consultas_antes,
            variables=cromosoma_a_variables(mejor_c),
        )

    @staticmethod
    def _registro(gen, pob, apt, mejor_c, mejor_f) -> dict:
        return {
            "generacion": gen,
            "mejor_fitness_gen": float(apt.max()),
            "media_fitness": float(apt.mean()),
            "peor_fitness": float(apt.min()),
            "mejor_fitness_global": mejor_f,
            "n_vars_mejor": int(mejor_c.sum()),
            "n_vars_media": float(pob.sum(axis=1).mean()),
            "diversidad": len({cromosoma_a_texto(c) for c in pob}) / len(pob),
            "mejor_cromosoma": cromosoma_a_texto(mejor_c),
        }


# ---------------------------------------------------------------------------
# Filtro univariado (para la comparación de E5)
# ---------------------------------------------------------------------------
class FiltroInfoMutua(BaseEstimator, TransformerMixin):
    """Selecciona las k variables ORIGINALES con mayor información mutua con
    el objetivo. Se ajusta DENTRO de cada fold (es un paso del pipeline), así
    que nunca ve los datos de validación.

    Para puntuar se imputa temporalmente (mediana / moda del propio train);
    las nominales, binarias y `ca` se tratan como discretas.
    """

    def __init__(self, k: int = 5, semilla: int = 42):
        self.k = k
        self.semilla = semilla

    def fit(self, X: pd.DataFrame, y):
        X = X.copy()
        discretas = []
        for c in X.columns:
            s = X[c].astype(float)
            es_discreta = c in NOMINALES or c in BINARIAS or c in ORDINALES
            relleno = s.mode().iloc[0] if es_discreta else s.median()
            X[c] = s.fillna(relleno)
            discretas.append(es_discreta)
        mi = mutual_info_classif(
            X.values,
            np.asarray(y),
            discrete_features=np.array(discretas),
            random_state=self.semilla,
        )
        self.puntuaciones_ = pd.Series(mi, index=X.columns).sort_values(ascending=False)
        k = min(self.k, X.shape[1])
        elegidas = set(self.puntuaciones_.index[:k])
        self.variables_ = [c for c in X.columns if c in elegidas]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[self.variables_]

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.variables_, dtype=object)
