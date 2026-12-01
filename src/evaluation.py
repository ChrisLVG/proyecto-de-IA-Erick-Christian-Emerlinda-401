"""Evaluación y visualización.

F1: estilo común de las figuras y utilidades de guardado.
(F3/F5 añadirán métricas de calibración, bootstrap y la evaluación del
sistema integrado sobre las predicciones de test congeladas.)

Estilo de las figuras: paleta categórica validada para daltonismo
(azul / naranja / aguamarina en ese orden fijo), marcas finas, cuadrícula
tenue, un solo eje Y por gráfica y texto en tintas neutras.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # sin ventana: funciona offline y en servidores
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from src.utils import ruta_absoluta  # noqa: E402

# Paleta categórica (orden fijo, nunca cíclico)
COLOR_SERIE = ["#257de0", "#f47230", "#00b894"]
COLOR_SANO = COLOR_SERIE[0]  # clase 0: sin enfermedad
COLOR_ENFERMO = COLOR_SERIE[1]  # clase 1: con enfermedad
COLOR_NEUTRO = "#8a8a8a"
TEXTO_PRIMARIO = "#191919"
TEXTO_SECUNDARIO = "#666666"
REJILLA = "#e6e6e6"
ETIQUETAS_CLASE = {0: "Sin enfermedad (0)", 1: "Con enfermedad (1)"}


def aplicar_estilo() -> None:
    """Configura matplotlib con el estilo común del proyecto."""
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlecolor": TEXTO_PRIMARIO,
            "axes.labelcolor": TEXTO_SECUNDARIO,
            "axes.edgecolor": "#bdbdbd",
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": REJILLA,
            "grid.linewidth": 0.8,
            "xtick.color": TEXTO_SECUNDARIO,
            "ytick.color": TEXTO_SECUNDARIO,
            "legend.frameon": False,
            "lines.linewidth": 2,
            "axes.prop_cycle": matplotlib.cycler(color=COLOR_SERIE),
        }
    )


def guardar_figura(fig: plt.Figure, nombre: str, cfg: dict) -> Path:
    """Guarda la figura en results/figures/<nombre>.png y la cierra."""
    ruta = ruta_absoluta(cfg["rutas"]["figuras"]) / f"{nombre}.png"
    ruta.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta)
    plt.close(fig)
    return ruta


def guardar_tabla(df: pd.DataFrame, nombre: str, cfg: dict, index: bool = True) -> Path:
    """Guarda la tabla en results/tables/<nombre>.csv (UTF-8, separador ',')."""
    ruta = ruta_absoluta(cfg["rutas"]["tablas"]) / f"{nombre}.csv"
    ruta.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(ruta, index=index, encoding="utf-8")
    return ruta


def formatear_media_std(resumen: pd.DataFrame, metricas) -> pd.DataFrame:
    """Convierte columnas <m>_media / <m>_std en texto 'media ± std'."""
    out = pd.DataFrame(index=resumen.index)
    if "nombre" in resumen:
        out["nombre"] = resumen["nombre"]
    for m in metricas:
        out[m] = [f"{a:.3f} ± {b:.3f}" for a, b in zip(resumen[f"{m}_media"], resumen[f"{m}_std"])]
    return out


# ---------------------------------------------------------------------------
# Calibración y umbrales (Etapa C / E6)
# ---------------------------------------------------------------------------
import numpy as np  # noqa: E402
from sklearn.metrics import brier_score_loss  # noqa: E402

NIVELES_ML = ("bajo", "incierto", "alto")


def ece(y, p, n_bins: int = 10) -> float:
    """Expected Calibration Error con bins de igual ancho en [0, 1]:
    ECE = sum_b (n_b / N) * |frecuencia_observada_b - probabilidad_media_b|."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    bordes = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, bordes[1:-1], right=False), 0, n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(total)


def tabla_calibracion(y, p, n_bins: int = 10) -> pd.DataFrame:
    """Datos del diagrama de fiabilidad por bin (igual ancho)."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    bordes = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, bordes[1:-1], right=False), 0, n_bins - 1)
    filas = []
    for b in range(n_bins):
        m = idx == b
        filas.append(
            {
                "bin": f"[{bordes[b]:.1f}, {bordes[b + 1]:.1f})",
                "n": int(m.sum()),
                "prob_media": p[m].mean() if m.any() else np.nan,
                "frecuencia_observada": y[m].mean() if m.any() else np.nan,
            }
        )
    return pd.DataFrame(filas)


def metricas_probabilidad(y, p, n_bins: int = 10) -> dict:
    """Brier, ECE, log-loss y ROC-AUC de probabilidades."""
    from sklearn.metrics import log_loss, roc_auc_score

    return {
        "brier": float(brier_score_loss(y, p)),
        "ece": ece(y, p, n_bins),
        "log_loss": float(log_loss(y, np.clip(p, 1e-12, 1 - 1e-12))),
        "roc_auc": float(roc_auc_score(y, p)),
    }


def _recall_precision(y, p, t):
    y, p = np.asarray(y), np.asarray(p)
    pred = p >= t
    tp = int((pred & (y == 1)).sum())
    recall = tp / max(int((y == 1).sum()), 1)
    precision = tp / int(pred.sum()) if pred.any() else np.nan
    return recall, precision, int(pred.sum())


def calcular_umbrales(
    y,
    p,
    recall_objetivo: float = 0.90,
    precision_objetivo: float = 0.85,
    respaldo: tuple[float, float] = (0.35, 0.65),
    min_positivos: int = 10,
) -> dict:
    """Bandas de ml_level a partir de probabilidades OOF de train.

    - t_low  = el MAYOR umbral con Recall >= recall_objetivo.
    - t_high = el MENOR umbral con Precisión >= precision_objetivo, entre los
      umbrales que dejan al menos `min_positivos` casos predichos positivos
      (sin este soporte mínimo, un único caso con la probabilidad máxima
      daría precisión 1.0 aunque el modelo no tuviera señal).
    Los umbrales candidatos son los valores únicos de p (el recall solo
    cambia en ellos). Si algún objetivo no es alcanzable o t_low >= t_high,
    se usan los valores de respaldo y se deja constancia en `motivo_respaldo`.
    """
    y, p = np.asarray(y), np.asarray(p)
    candidatos = np.unique(p)
    rp = [(t, *_recall_precision(y, p, t)) for t in candidatos]
    ok_low = [t for t, r, _, _ in rp if r >= recall_objetivo]
    ok_high = [
        t
        for t, _, pr, n in rp
        if n >= min_positivos and not np.isnan(pr) and pr >= precision_objetivo
    ]
    t_low = float(max(ok_low)) if ok_low else None
    t_high = float(min(ok_high)) if ok_high else None

    motivo = None
    if t_low is None:
        motivo = f"Recall objetivo {recall_objetivo} no alcanzable"
    elif t_high is None:
        motivo = f"Precisión objetivo {precision_objetivo} no alcanzable"
    elif t_low >= t_high:
        motivo = f"t_low ({t_low:.4f}) >= t_high ({t_high:.4f}): no existe banda incierta"
    resultado = {
        "t_low_calculado": t_low,
        "t_high_calculado": t_high,
        "usa_respaldo": motivo is not None,
        "motivo_respaldo": motivo,
        "recall_objetivo": recall_objetivo,
        "precision_objetivo": precision_objetivo,
        "min_positivos_t_high": min_positivos,
    }
    if motivo:
        resultado["t_low"], resultado["t_high"] = map(float, respaldo)
    else:
        resultado["t_low"], resultado["t_high"] = t_low, t_high
    for nombre in ("t_low", "t_high"):
        r, pr, n = _recall_precision(y, p, resultado[nombre])
        resultado[f"recall_en_{nombre}"] = r
        resultado[f"precision_en_{nombre}"] = pr
        resultado[f"n_positivos_en_{nombre}"] = n
    return resultado


def nivel_ml(p, t_low: float, t_high: float):
    """'bajo' si p < t_low; 'incierto' si t_low <= p < t_high; 'alto' si p >= t_high.
    Acepta un escalar o un array."""
    p_arr = np.asarray(p, float)
    niveles = np.where(p_arr < t_low, "bajo", np.where(p_arr < t_high, "incierto", "alto"))
    return str(niveles) if np.ndim(p) == 0 else niveles


def etiqueta_binaria(p, t_low: float):
    """Etiqueta binaria del ML: 1 si p >= t_low (se prioriza el Recall)."""
    return (np.asarray(p, float) >= t_low).astype(int)


# ---------------------------------------------------------------------------
# Métricas de test y bootstrap (E8)
# ---------------------------------------------------------------------------
def metricas_clasificacion(y, pred, score=None) -> dict:
    """Accuracy, Precision, Recall, F1 (y ROC-AUC si hay `score` y ambas clases)."""
    from sklearn.metrics import (
        accuracy_score,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    y, pred = np.asarray(y), np.asarray(pred)
    m = {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
    }
    if score is not None:
        m["roc_auc"] = roc_auc_score(y, score) if len(np.unique(y)) == 2 else np.nan
    return {k: float(v) for k, v in m.items()}


def indices_bootstrap(n: int, n_remuestreos: int, semilla: int) -> np.ndarray:
    """Matriz (n_remuestreos x n) de índices con reemplazo. Se reutiliza la
    MISMA matriz para todos los modelos => intervalos comparables (pareados)."""
    return np.random.default_rng(semilla).integers(0, n, size=(n_remuestreos, n))


def bootstrap_ic(y, pred, score, indices: np.ndarray, nivel: float = 0.95) -> pd.DataFrame:
    """IC por percentiles para cada métrica. Los remuestreos con una sola
    clase se omiten para el ROC-AUC (no está definido)."""
    y, pred = np.asarray(y), np.asarray(pred)
    score = None if score is None else np.asarray(score)
    muestras = []
    for idx in indices:
        muestras.append(
            metricas_clasificacion(y[idx], pred[idx], None if score is None else score[idx])
        )
    df = pd.DataFrame(muestras)
    puntual = metricas_clasificacion(y, pred, score)
    alfa = (1 - nivel) / 2
    filas = []
    for m in puntual:
        col = df[m].dropna()
        filas.append(
            {
                "metrica": m,
                "valor": puntual[m],
                "ic_inf": float(col.quantile(alfa)),
                "ic_sup": float(col.quantile(1 - alfa)),
                "remuestreos_validos": int(col.size),
            }
        )
    return pd.DataFrame(filas).set_index("metrica")


def matriz_confusion(y, pred) -> pd.DataFrame:
    from sklearn.metrics import confusion_matrix

    cm = confusion_matrix(y, pred, labels=[0, 1])
    return pd.DataFrame(cm, index=["real 0", "real 1"], columns=["pred 0", "pred 1"])
