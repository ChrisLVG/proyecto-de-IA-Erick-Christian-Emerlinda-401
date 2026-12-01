"""Experimentos reproducibles E1–E8 (cada uno guarda tablas en
results/tables/*.csv y figuras en results/figures/*.png).

F1 implementa:
- E1: EDA y calidad de datos (SOLO sobre train para no mirar el test; del
  test solo se reportan conteos de clase y de faltantes, que no informan
  ninguna decisión).
- E2: comparación de modelos base con TODAS las variables (hiperparámetros
  por defecto), CV 5x3, Wilcoxon RF vs SVM (orientativo).
- E3: ajuste de hiperparámetros (GridSearchCV pequeño) y elección del
  modelo por F1 medio en CV ANIDADA (rendimiento del modelo ya ajustado,
  sin sesgo de selección de hiperparámetros).
"""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import evaluation as ev
from src.models import (
    CANDIDATOS,
    METRICAS,
    NOMBRES_MODELOS,
    Cronometro,
    ajustar_hiperparametros,
    comparar_wilcoxon,
    crear_modelo,
    cv_anidada,
    cv_repetida,
    elegir_modelo,
    evaluar_cv,
    resumir_folds,
)
from src.preprocessing import (
    BINARIAS,
    CONTINUAS,
    NOMINALES,
    ORDINALES,
    VARIABLES,
    RecortadorIQR,
    build_pipeline,
    cargar_dataset_crudo,
    dividir_train_test,
    recortes_iqr,
    tipar_dataset,
)
from src.utils import fijar_semillas, obtener_logger, ruta_absoluta

LOG = obtener_logger("experimentos")

ETIQUETAS_CATEGORIAS = {
    "cp": {1: "Angina\ntípica", 2: "Angina\natípica", 3: "No\nanginoso", 4: "Asinto-\nmático"},
    "restecg": {0: "Normal", 1: "Anomalía\nST-T", 2: "HVI"},
    "slope": {1: "Ascen-\ndente", 2: "Plana", 3: "Descen-\ndente"},
    "thal": {3: "Normal", 6: "Defecto\nfijo", 7: "Defecto\nreversible"},
    "sex": {0: "Mujer", 1: "Hombre"},
    "fbs": {0: "≤ 120", 1: "> 120"},
    "exang": {0: "No", 1: "Sí"},
    "ca": {0: "0", 1: "1", 2: "2", 3: "3"},
}
ETIQUETAS_CORTAS = {
    "random_forest": "Random\nForest",
    "svm": "SVM\n(RBF)",
    "logreg": "Reg. logística\n(referencia)",
    "dummy": "Dummy\n(referencia)",
}
DESCRIPCION = {
    "age": "Edad (años)",
    "trestbps": "PA sistólica en reposo (mm Hg)",
    "chol": "Colesterol sérico (mg/dl)",
    "thalach": "FC máxima alcanzada (lpm)",
    "oldpeak": "Depresión del ST (mm)",
    "ca": "Vasos coloreados (fluoroscopia)",
    "cp": "Tipo de dolor torácico",
    "restecg": "ECG en reposo",
    "slope": "Pendiente del ST",
    "thal": "Talio (gammagrafía)",
    "sex": "Sexo",
    "fbs": "Glucemia en ayunas (mg/dl)",
    "exang": "Angina inducida por ejercicio",
}


# ---------------------------------------------------------------------------
# Datos
# ---------------------------------------------------------------------------
def preparar_datos(cfg: dict) -> dict:
    """Carga el CSV local, tipa, binariza y divide 80/20 (estratificado).

    Guarda la partición (índices de fila del CSV) para trazabilidad.
    """
    fijar_semillas(cfg["semilla_global"])
    crudo = cargar_dataset_crudo()
    X, y = tipar_dataset(crudo)
    X_tr, X_te, y_tr, y_te = dividir_train_test(X, y, cfg)
    particion = pd.DataFrame(
        {
            "fila_csv": list(X_tr.index) + list(X_te.index),
            "particion": ["train"] * len(X_tr) + ["test"] * len(X_te),
        }
    ).sort_values("fila_csv")
    ev.guardar_tabla(particion, "particion_train_test", cfg, index=False)
    LOG.info(
        "Partición: train=%d, test=%d (estratificada, random_state=%d)",
        len(X_tr),
        len(X_te),
        cfg["division"]["random_state"],
    )
    return {
        "crudo": crudo,
        "X": X,
        "y": y,
        "X_train": X_tr,
        "X_test": X_te,
        "y_train": y_tr,
        "y_test": y_te,
    }


# ---------------------------------------------------------------------------
# E1: EDA y calidad de datos
# ---------------------------------------------------------------------------
def e1_eda(datos: dict, cfg: dict) -> dict:
    """EDA descriptivo sobre TRAIN + calidad de datos."""
    ev.aplicar_estilo()
    X_tr, y_tr = datos["X_train"], datos["y_train"]
    X_num = X_tr.apply(lambda s: s.astype(float))  # categóricas -> códigos float

    # Distribución de clases (estratificación) y faltantes por partición
    clases = pd.DataFrame(
        {
            "completo": datos["y"].value_counts().sort_index(),
            "train": y_tr.value_counts().sort_index(),
            "test": datos["y_test"].value_counts().sort_index(),
        }
    )
    clases.index = [ev.ETIQUETAS_CLASE[i] for i in clases.index]
    clases.loc["% con enfermedad"] = (clases.iloc[1] / clases.sum() * 100).round(1)
    ev.guardar_tabla(clases, "e1_distribucion_clases", cfg)

    faltantes = pd.DataFrame(
        {
            "completo": datos["X"].isna().sum(),
            "train": X_tr.isna().sum(),
            "test": datos["X_test"].isna().sum(),
        }
    )
    ev.guardar_tabla(faltantes, "e1_faltantes", cfg)

    # Resumen descriptivo de train
    filas = []
    for v in VARIABLES:
        s = X_num[v]
        grupo = (
            "continua"
            if v in CONTINUAS
            else "ordinal" if v in ORDINALES else "nominal" if v in NOMINALES else "binaria"
        )
        filas.append(
            {
                "variable": v,
                "descripcion": DESCRIPCION[v],
                "grupo": grupo,
                "faltantes_train": int(s.isna().sum()),
                "min": s.min(),
                "q1": s.quantile(0.25),
                "mediana": s.median(),
                "q3": s.quantile(0.75),
                "max": s.max(),
                "media": s.mean(),
                "std": s.std(),
                "media_sin_enf": s[y_tr == 0].mean(),
                "media_con_enf": s[y_tr == 1].mean(),
            }
        )
    resumen = pd.DataFrame(filas).set_index("variable").round(3)
    ev.guardar_tabla(resumen, "e1_resumen_variables_train", cfg)

    # Atípicos: límites IQR ajustados en train (tras imputar con la mediana)
    imputado = X_num[CONTINUAS].fillna(X_num[CONTINUAS].median())
    rec = RecortadorIQR(cfg["atipicos"]["factor_iqr"]).fit(imputado)
    atip = pd.DataFrame(
        {
            "limite_inferior": rec.limite_inferior_,
            "limite_superior": rec.limite_superior_,
            "n_bajo_limite": (imputado < rec.limite_inferior_).sum().values,
            "n_sobre_limite": (imputado > rec.limite_superior_).sum().values,
            "n_recortados": rec.n_recortados_fit_,
            "max_train": imputado.max().values,
        },
        index=CONTINUAS,
    ).round(2)
    # Comprobación cruzada con el recorte DENTRO del pipeline real
    pipe = build_pipeline(crear_modelo("logreg", cfg), VARIABLES).fit(X_tr, y_tr)
    assert recortes_iqr(pipe) == {k: int(v) for k, v in atip["n_recortados"].items()}
    ev.guardar_tabla(atip, "e1_atipicos_iqr_train", cfg)

    # Tablas de contingencia de categóricas / binarias / ca
    cont = []
    for v in NOMINALES + BINARIAS + ORDINALES:
        tab = pd.crosstab(X_num[v], y_tr)
        for cat, fila in tab.iterrows():
            n = fila.sum()
            cont.append(
                {
                    "variable": v,
                    "categoria": cat,
                    "n": int(n),
                    "sin_enf": int(fila.get(0, 0)),
                    "con_enf": int(fila.get(1, 0)),
                    "pct_con_enf": round(100 * fila.get(1, 0) / n, 1),
                }
            )
    ev.guardar_tabla(pd.DataFrame(cont), "e1_categoricas_por_clase_train", cfg, index=False)

    _figura_continuas(X_num, y_tr, cfg)
    _figura_categoricas(X_num, y_tr, cfg)
    _figura_atipicos(imputado, rec, cfg)
    _figura_correlacion(X_num, y_tr, cfg)
    LOG.info("E1: recortes IQR en train por variable: %s", atip["n_recortados"].to_dict())
    return {"clases": clases, "faltantes": faltantes, "atipicos": atip}


def _leyenda_clases(ax, **kw):
    from matplotlib.lines import Line2D

    manejadores = [
        Line2D([0], [0], color=ev.COLOR_SANO, lw=2),
        Line2D([0], [0], color=ev.COLOR_ENFERMO, lw=2),
    ]
    ax.legend(manejadores, list(ev.ETIQUETAS_CLASE.values()), **kw)


def _figura_continuas(X_num, y, cfg):
    fig, ejes = plt.subplots(2, 3, figsize=(12, 6.5))
    for ax, v in zip(ejes.flat, CONTINUAS):
        datos = X_num[v].dropna()
        bins = np.histogram_bin_edges(datos, bins=18)
        for clase, color in [(0, ev.COLOR_SANO), (1, ev.COLOR_ENFERMO)]:
            ax.hist(
                datos[y.loc[datos.index] == clase],
                bins=bins,
                histtype="step",
                linewidth=2,
                color=color,
            )
        ax.set_title(DESCRIPCION[v])
        ax.set_ylabel("Pacientes")
    ejes.flat[-1].axis("off")
    _leyenda_clases(ejes.flat[-1], loc="center", fontsize=11)
    fig.suptitle(
        "E1 · Variables continuas por clase (train, n = %d)" % len(y),
        fontweight="bold",
        color=ev.TEXTO_PRIMARIO,
    )
    fig.tight_layout()
    ev.guardar_figura(fig, "e1_continuas_por_clase", cfg)


def _figura_categoricas(X_num, y, cfg):
    variables = NOMINALES + BINARIAS + ORDINALES
    fig, ejes = plt.subplots(2, 4, figsize=(14, 6.8))
    ancho = 0.38
    for ax, v in zip(ejes.flat, variables):
        tab = pd.crosstab(X_num[v], y).reindex(columns=[0, 1], fill_value=0)
        pos = np.arange(len(tab))
        for k, (clase, color) in enumerate([(0, ev.COLOR_SANO), (1, ev.COLOR_ENFERMO)]):
            ax.bar(pos + (k - 0.5) * (ancho + 0.02), tab[clase], width=ancho, color=color)
        ax.set_xticks(
            pos, [ETIQUETAS_CATEGORIAS[v].get(int(c), str(c)) for c in tab.index], fontsize=8
        )
        ax.set_title(DESCRIPCION[v], fontsize=10)
        ax.set_ylabel("Pacientes")
        ax.grid(axis="x", visible=False)
    _leyenda_clases(ejes.flat[0], loc="upper left", fontsize=8)
    fig.suptitle(
        "E1 · Variables categóricas y binarias por clase (train)",
        fontweight="bold",
        color=ev.TEXTO_PRIMARIO,
    )
    fig.tight_layout()
    ev.guardar_figura(fig, "e1_categoricas_por_clase", cfg)


def _figura_atipicos(imputado, rec, cfg):
    fig, ejes = plt.subplots(1, 5, figsize=(14, 4))
    for i, (ax, v) in enumerate(zip(ejes, CONTINUAS)):
        ax.boxplot(
            imputado[v],
            widths=0.5,
            whis=1.5,
            boxprops=dict(color=ev.COLOR_NEUTRO),
            medianprops=dict(color=ev.TEXTO_PRIMARIO),
            whiskerprops=dict(color=ev.COLOR_NEUTRO),
            capprops=dict(color=ev.COLOR_NEUTRO),
            flierprops=dict(
                marker="o", markersize=5, markerfacecolor=ev.COLOR_ENFERMO, markeredgecolor="white"
            ),
        )
        for lim in (rec.limite_inferior_[i], rec.limite_superior_[i]):
            ax.axhline(lim, color=ev.COLOR_SANO, linestyle="--", linewidth=1.2)
        ax.set_title(v)
        ax.set_xticks([])
        ax.text(
            0.5,
            -0.06,
            f"recortados: {rec.n_recortados_fit_[i]}",
            transform=ax.transAxes,
            ha="center",
            va="top",
            color=ev.TEXTO_SECUNDARIO,
            fontsize=9,
        )
    fig.suptitle(
        "E1 · Atípicos por IQR (1.5×) en train — líneas azules: límites de recorte",
        fontweight="bold",
        color=ev.TEXTO_PRIMARIO,
    )
    fig.tight_layout()
    ev.guardar_figura(fig, "e1_atipicos_iqr", cfg)


def _figura_correlacion(X_num, y, cfg):
    df = X_num.copy()
    df["objetivo"] = y
    corr = df.corr(method="spearman")
    fig, ax = plt.subplots(figsize=(8.5, 7.2))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=60, ha="right")
    ax.set_yticks(range(len(corr)), corr.columns)
    ax.grid(False)
    for i in range(len(corr)):
        for j in range(len(corr)):
            val = corr.values[i, j]
            ax.text(
                j,
                i,
                f"{val:.2f}",
                ha="center",
                va="center",
                fontsize=6.5,
                color="white" if abs(val) > 0.55 else ev.TEXTO_PRIMARIO,
            )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="ρ de Spearman")
    ax.set_title("E1 · Correlación de Spearman (train, códigos originales)")
    ev.guardar_tabla(corr.round(3), "e1_correlacion_spearman_train", cfg)
    ev.guardar_figura(fig, "e1_correlacion_spearman", cfg)


# ---------------------------------------------------------------------------
# E2: comparación de modelos base
# ---------------------------------------------------------------------------
def e2_comparacion_modelos(datos: dict, cfg: dict) -> dict:
    """RF, SVM, LogReg y Dummy con todas las variables e hiperparámetros por
    defecto; CV estratificada repetida (mismos folds para todos)."""
    ev.aplicar_estilo()
    X, y = datos["X_train"], datos["y_train"]
    folds = {}
    for nombre in ("random_forest", "svm", "logreg", "dummy"):
        with Cronometro() as t:
            pipe = build_pipeline(
                crear_modelo(nombre, cfg), VARIABLES, cfg["atipicos"]["factor_iqr"]
            )
            folds[nombre] = evaluar_cv(pipe, X, y, cv_repetida(cfg))
        LOG.info(
            "E2: %-14s F1 = %.3f ± %.3f  (%.1f s)",
            nombre,
            folds[nombre]["f1"].mean(),
            folds[nombre]["f1"].std(),
            t.segundos,
        )
    resumen = resumir_folds(folds)
    wil = pd.DataFrame(
        [comparar_wilcoxon(folds["random_forest"][m], folds["svm"][m], m) for m in METRICAS]
    ).set_index("metrica")
    todos = pd.concat({k: v for k, v in folds.items()}, names=["modelo", "fold"])

    ev.guardar_tabla(resumen.round(4), "e2_comparacion_modelos", cfg)
    ev.guardar_tabla(
        ev.formatear_media_std(resumen, METRICAS), "e2_comparacion_modelos_texto", cfg
    )
    ev.guardar_tabla(todos.round(4), "e2_metricas_por_fold", cfg)
    ev.guardar_tabla(wil.round(4), "e2_wilcoxon_rf_vs_svm", cfg)
    _figura_folds(
        folds,
        "e2_f1_recall_por_fold",
        "E2 · Modelos base con las 13 variables (CV 5×3 en train)",
        cfg,
    )
    return {"folds": folds, "resumen": resumen, "wilcoxon": wil}


def _figura_folds(folds: dict, nombre_fig: str, titulo: str, cfg: dict):
    nombres = list(folds)
    fig, ejes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    rng = np.random.default_rng(0)
    for ax, metrica in zip(ejes, ["f1", "recall"]):
        datos = [folds[n][metrica].values for n in nombres]
        ax.boxplot(
            datos,
            widths=0.5,
            showfliers=False,
            boxprops=dict(color=ev.COLOR_NEUTRO),
            medianprops=dict(color=ev.TEXTO_PRIMARIO),
            whiskerprops=dict(color=ev.COLOR_NEUTRO),
            capprops=dict(color=ev.COLOR_NEUTRO),
        )
        for i, d in enumerate(datos, start=1):
            ax.scatter(
                i + rng.uniform(-0.12, 0.12, len(d)),
                d,
                s=22,
                color=ev.COLOR_SANO,
                edgecolor="white",
                linewidth=0.6,
                zorder=3,
            )
            ax.text(i, 1.02, f"{d.mean():.3f}", ha="center", color=ev.TEXTO_SECUNDARIO, fontsize=9)
        ax.set_xticks(
            range(1, len(nombres) + 1), [ETIQUETAS_CORTAS.get(n, n) for n in nombres], fontsize=8.5
        )
        ax.set_title(f"{metrica.upper() if metrica == 'f1' else 'Recall'} por fold (media arriba)")
        ax.set_ylim(0, 1.08)
        ax.grid(axis="x", visible=False)
    ejes[0].set_ylabel("Valor de la métrica")
    fig.suptitle(titulo, fontweight="bold", color=ev.TEXTO_PRIMARIO)
    fig.tight_layout()
    ev.guardar_figura(fig, nombre_fig, cfg)


# ---------------------------------------------------------------------------
# E3: ajuste de hiperparámetros y elección del modelo
# ---------------------------------------------------------------------------
def e3_hiperparametros(datos: dict, cfg: dict, res_e2: dict | None = None) -> dict:
    """GridSearchCV pequeño para RF y SVM.

    1. CV anidada (externa = mismos 15 folds de E2; interna = 5 folds) para
       estimar sin sesgo el F1 del modelo AJUSTADO -> criterio de elección.
    2. GridSearchCV sobre TODO el train -> hiperparámetros finales del
       modelo elegido (los usa el AG en la Etapa B).
    """
    ev.aplicar_estilo()
    X, y = datos["X_train"], datos["y_train"]
    folds_anid, finales, tablas_grid, tiempos = {}, {}, {}, {}
    for nombre in CANDIDATOS:
        with Cronometro() as t:
            folds_anid[nombre], _ = cv_anidada(nombre, X, y, cfg)
            finales[nombre], tablas_grid[nombre], _ = ajustar_hiperparametros(nombre, X, y, cfg)
        tiempos[nombre] = round(t.segundos, 1)
        ev.guardar_tabla(tablas_grid[nombre].round(4), f"e3_grid_{nombre}", cfg, index=False)
        LOG.info(
            "E3: %-14s F1 anidado = %.3f ± %.3f; mejores = %s (%.1f s)",
            nombre,
            folds_anid[nombre]["f1"].mean(),
            folds_anid[nombre]["f1"].std(),
            finales[nombre],
            t.segundos,
        )

    resumen = resumir_folds({k: v.drop(columns="hiperparametros") for k, v in folds_anid.items()})
    wil = pd.DataFrame(
        [
            comparar_wilcoxon(folds_anid["random_forest"][m], folds_anid["svm"][m], m)
            for m in METRICAS
        ]
    ).set_index("metrica")
    elegido = elegir_modelo(resumen)

    ev.guardar_tabla(resumen.round(4), "e3_cv_anidada_resumen", cfg)
    ev.guardar_tabla(ev.formatear_media_std(resumen, METRICAS), "e3_cv_anidada_resumen_texto", cfg)
    ev.guardar_tabla(
        pd.concat(folds_anid, names=["modelo", "fold"]).round(4), "e3_cv_anidada_por_fold", cfg
    )
    ev.guardar_tabla(wil.round(4), "e3_wilcoxon_rf_vs_svm_anidada", cfg)

    eleccion = {
        "modelo_elegido": elegido,
        "nombre": NOMBRES_MODELOS[elegido],
        "criterio": "Mayor F1 medio en CV anidada 5x3 (externa) / 5 (interna) sobre train; "
        "desempate por Recall medio y después orden alfabético.",
        "hiperparametros": finales[elegido],
        "hiperparametros_todos": finales,
        "f1_cv_anidada": {k: round(float(resumen.loc[k, "f1_media"]), 4) for k in CANDIDATOS},
        "recall_cv_anidada": {
            k: round(float(resumen.loc[k, "recall_media"]), 4) for k in CANDIDATOS
        },
        "tiempo_segundos": tiempos,
        "modo_rapido": cfg["_modo_rapido"],
    }
    ruta = ruta_absoluta(cfg["rutas"]["tablas"]) / "e3_modelo_elegido.json"
    ruta.write_text(
        json.dumps(eleccion, indent=2, ensure_ascii=False, default=_json_default), encoding="utf-8"
    )
    LOG.info("E3: modelo elegido = %s con %s", elegido, finales[elegido])

    if res_e2 is not None:
        _figura_e3(res_e2["resumen"], resumen, cfg)
    return {"folds": folds_anid, "resumen": resumen, "wilcoxon": wil, "eleccion": eleccion}


def _figura_e3(res_defecto: pd.DataFrame, res_anidado: pd.DataFrame, cfg: dict):
    fig, ejes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    ancho = 0.36
    for ax, metrica in zip(ejes, ["f1", "recall"]):
        pos = np.arange(len(CANDIDATOS))
        for k, (res, etiqueta, color) in enumerate(
            [
                (res_defecto, "Por defecto (E2)", ev.COLOR_SERIE[0]),
                (res_anidado, "Ajustado, CV anidada (E3)", ev.COLOR_SERIE[1]),
            ]
        ):
            medias = [res.loc[c, f"{metrica}_media"] for c in CANDIDATOS]
            stds = [res.loc[c, f"{metrica}_std"] for c in CANDIDATOS]
            x = pos + (k - 0.5) * (ancho + 0.03)
            ax.bar(x, medias, width=ancho, color=color, label=etiqueta)
            ax.errorbar(
                x,
                medias,
                yerr=stds,
                fmt="none",
                ecolor=ev.TEXTO_SECUNDARIO,
                capsize=3,
                linewidth=1,
            )
            for xi, m in zip(x, medias):
                ax.text(
                    xi,
                    0.04,
                    f"{m:.3f}",
                    ha="center",
                    color="white",
                    fontsize=8.5,
                    fontweight="bold",
                )
        ax.set_xticks(pos, [NOMBRES_MODELOS[c] for c in CANDIDATOS])
        ax.set_title("F1" if metrica == "f1" else "Recall")
        ax.set_ylim(0, 1.05)
        ax.grid(axis="x", visible=False)
    ejes[0].set_ylabel("Media ± desviación (15 folds)")
    manejadores, etiquetas = ejes[0].get_legend_handles_labels()
    fig.suptitle(
        "E3 · Efecto del ajuste de hiperparámetros", fontweight="bold", color=ev.TEXTO_PRIMARIO
    )
    fig.legend(
        manejadores, etiquetas, loc="upper center", ncol=2, fontsize=9, bbox_to_anchor=(0.5, 0.93)
    )
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    ev.guardar_figura(fig, "e3_defecto_vs_ajustado", cfg)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    return str(o)


# ---------------------------------------------------------------------------
# E4: algoritmo genético (convergencia y estabilidad por semilla)
# ---------------------------------------------------------------------------
def cargar_eleccion(cfg: dict) -> dict:
    """Lee el modelo y los hiperparámetros elegidos en E3."""
    ruta = ruta_absoluta(cfg["rutas"]["tablas"]) / "e3_modelo_elegido.json"
    if not ruta.exists():
        raise FileNotFoundError("Falta e3_modelo_elegido.json: ejecuta antes E3.")
    eleccion = json.loads(ruta.read_text(encoding="utf-8"))
    eleccion["hiperparametros"] = {k: v for k, v in eleccion["hiperparametros"].items()}
    return eleccion


def modelo_elegido(cfg: dict, eleccion: dict):
    """Instancia el clasificador elegido con sus hiperparámetros de E3."""
    return crear_modelo(eleccion["modelo_elegido"], cfg, **eleccion["hiperparametros"])


def e4_algoritmo_genetico(datos: dict, cfg: dict, eleccion: dict | None = None) -> dict:
    """Ejecuta el AG con varias semillas sobre train y elige la solución final.

    1. Mide el coste de una evaluación y estima el total.
    2. Ejecuta la primera semilla y proyecta el tiempo real; si supera el
       presupuesto (~30 min), reduce las semillas de 10 a 5.
    3. Frecuencia de selección de cada variable entre semillas.
    4. Solución final: entre los mejores subconjuntos de cada semilla, el de
       mayor fitness MEDIO re-evaluado con la CV repetida 5x3 (folds distintos
       a los del AG). Desempate: menos variables, más semillas que lo
       encontraron, orden lexicográfico del cromosoma.
    """
    from src.genetic_algorithm import (
        AlgoritmoGenetico,
        FitnessF1,
        N_GENES,
        cromosoma_a_texto,
        cromosoma_a_variables,
    )

    ev.aplicar_estilo()
    eleccion = eleccion or cargar_eleccion(cfg)
    ag = cfg["algoritmo_genetico"]
    X, y = datos["X_train"], datos["y_train"]
    modelo = modelo_elegido(cfg, eleccion)
    fitness = FitnessF1(
        X,
        y,
        modelo,
        n_folds=ag["n_folds_fitness"],
        lambda_pen=ag["lambda_penalizacion"],
        semilla_folds=cfg["semilla_global"],
        factor_iqr=cfg["atipicos"]["factor_iqr"],
    )

    # 1) Coste de UNA evaluación (sin caché) y cota superior
    rng = np.random.default_rng(cfg["semilla_global"])
    tiempos = []
    for _ in range(3):
        crom = rng.integers(0, 2, N_GENES)
        crom[:3] = 1
        with Cronometro() as t:
            fitness.f1_cv(cromosoma_a_variables(crom))
        tiempos.append(t.segundos)
    t_eval = float(np.median(tiempos))
    semillas = list(ag["semillas"])
    n_folds = ag["n_folds_fitness"]
    cota_seg = (
        ag["poblacion"] * (ag["generaciones"] + 1) * n_folds * len(semillas) * (t_eval / n_folds)
    )
    LOG.info(
        "E4: 1 evaluación = %.3f s (%d folds). Cota sup. sin caché (%d semillas): %.1f min",
        t_eval,
        n_folds,
        len(semillas),
        cota_seg / 60,
    )

    # 2) Ejecución por semilla con proyección tras la primera
    resultados, decision = [], "Se mantienen las semillas configuradas."
    for i, semilla in enumerate(semillas):
        alg = AlgoritmoGenetico(
            fitness,
            poblacion=ag["poblacion"],
            generaciones=ag["generaciones"],
            torneo_k=ag["torneo_k"],
            prob_cruce=ag["prob_cruce"],
            prob_mutacion=ag["prob_mutacion"],
            elitismo=ag["elitismo"],
            min_activas=ag["min_variables"],
            semilla=semilla,
        )
        r = alg.ejecutar()
        resultados.append(r)
        LOG.info(
            "E4: semilla %d -> fitness %.4f, %d vars %s (%.1f s, %d evals nuevas / %d consultas)",
            semilla,
            r.mejor_fitness,
            len(r.variables),
            r.variables,
            r.segundos,
            r.evaluaciones_nuevas,
            r.consultas,
        )
        if i == 0:
            proyeccion_min = r.segundos * len(semillas) / 60
            if proyeccion_min > ag["presupuesto_minutos"] and len(semillas) > 5:
                semillas = semillas[:5]
                decision = (
                    f"Proyección {proyeccion_min:.1f} min > {ag['presupuesto_minutos']} min: "
                    "se reducen las semillas de 10 a 5."
                )
                LOG.warning("E4: %s", decision)
            if len(semillas) <= i + 1:
                break
        if i + 1 >= len(semillas):
            break

    tiempo_total = sum(r.segundos for r in resultados)
    coste = pd.DataFrame(
        [
            {
                "t_evaluacion_s": round(t_eval, 4),
                "folds": n_folds,
                "poblacion": ag["poblacion"],
                "generaciones": ag["generaciones"],
                "semillas_configuradas": len(ag["semillas"]),
                "semillas_usadas": len(resultados),
                "cota_superior_sin_cache_min": round(cota_seg / 60, 2),
                "tiempo_real_min": round(tiempo_total / 60, 2),
                "evaluaciones_reales": fitness.n_evaluaciones,
                "consultas_totales": fitness.n_consultas,
                "tasa_acierto_cache": round(
                    1 - fitness.n_evaluaciones / max(fitness.n_consultas, 1), 3
                ),
                "decision": decision,
                "modo_rapido": cfg["_modo_rapido"],
            }
        ]
    )
    ev.guardar_tabla(coste, "e4_coste", cfg, index=False)

    # Historial y mejores por semilla
    historial = pd.concat(
        [r.historial.assign(semilla=r.semilla) for r in resultados], ignore_index=True
    )
    ev.guardar_tabla(historial.round(5), "e4_historial_por_generacion", cfg, index=False)
    mejores = pd.DataFrame(
        [
            {
                "semilla": r.semilla,
                "cromosoma": cromosoma_a_texto(r.mejor_cromosoma),
                "n_variables": len(r.variables),
                "variables": " ".join(r.variables),
                "fitness": r.mejor_fitness,
                "f1_cv_ag": fitness.evaluar(r.mejor_cromosoma)["f1"],
                "segundos": round(r.segundos, 1),
                "evaluaciones_nuevas": r.evaluaciones_nuevas,
            }
            for r in resultados
        ]
    )
    ev.guardar_tabla(mejores.round(5), "e4_mejor_por_semilla", cfg, index=False)

    # 3) Frecuencia de selección
    matriz = np.array([r.mejor_cromosoma for r in resultados])
    frecuencia = pd.DataFrame(
        {"variable": VARIABLES, "veces": matriz.sum(axis=0), "frecuencia": matriz.mean(axis=0)}
    )

    # 4) Solución final: re-evaluación con CV repetida 5x3
    candidatos = []
    for texto, grupo in mejores.groupby("cromosoma"):
        variables = grupo["variables"].iloc[0].split()
        folds = evaluar_cv(
            build_pipeline(modelo, variables, cfg["atipicos"]["factor_iqr"]),
            X,
            y,
            cv_repetida(cfg),
        )
        candidatos.append(
            {
                "cromosoma": texto,
                "variables": " ".join(variables),
                "n_variables": len(variables),
                "semillas_que_lo_encontraron": len(grupo),
                "fitness_ag": grupo["fitness"].iloc[0],
                "f1_cv_5x3": folds["f1"].mean(),
                "f1_cv_5x3_std": folds["f1"].std(),
                "recall_cv_5x3": folds["recall"].mean(),
                "fitness_medio_5x3": folds["f1"].mean()
                - ag["lambda_penalizacion"] * len(variables) / N_GENES,
            }
        )
    candidatos = (
        pd.DataFrame(candidatos)
        .sort_values(
            ["fitness_medio_5x3", "n_variables", "semillas_que_lo_encontraron", "cromosoma"],
            ascending=[False, True, False, True],
        )
        .reset_index(drop=True)
    )
    ev.guardar_tabla(candidatos.round(5), "e4_candidatos_solucion_final", cfg, index=False)
    final = candidatos.iloc[0]
    variables_finales = final["variables"].split()
    frecuencia["en_solucion_final"] = frecuencia["variable"].isin(variables_finales)
    ev.guardar_tabla(frecuencia.round(3), "e4_frecuencia_variables", cfg, index=False)

    solucion = {
        "variables": variables_finales,
        "cromosoma": final["cromosoma"],
        "n_variables": int(final["n_variables"]),
        "variables_descartadas": [v for v in VARIABLES if v not in variables_finales],
        "fitness_ag": float(final["fitness_ag"]),
        "f1_cv_5x3": float(final["f1_cv_5x3"]),
        "fitness_medio_5x3": float(final["fitness_medio_5x3"]),
        "semillas_que_lo_encontraron": int(final["semillas_que_lo_encontraron"]),
        "semillas_usadas": [r.semilla for r in resultados],
        "criterio": "Mayor fitness medio (F1 CV 5x3 - lambda*n/13) entre los mejores de cada "
        "semilla; desempate: menos variables, más semillas, orden lexicográfico.",
        "modelo": eleccion["modelo_elegido"],
        "hiperparametros": eleccion["hiperparametros"],
        "modo_rapido": cfg["_modo_rapido"],
    }
    (ruta_absoluta(cfg["rutas"]["tablas"]) / "e4_solucion_ag.json").write_text(
        json.dumps(solucion, indent=2, ensure_ascii=False, default=_json_default), encoding="utf-8"
    )
    LOG.info(
        "E4: solución final = %s (F1 CV 5x3 = %.4f; %d semillas la encontraron)",
        variables_finales,
        final["f1_cv_5x3"],
        final["semillas_que_lo_encontraron"],
    )

    _figura_convergencia(historial, resultados, cfg)
    _figura_frecuencias(frecuencia, len(resultados), cfg)
    _figura_soluciones(matriz, [r.semilla for r in resultados], variables_finales, cfg)
    return {
        "solucion": solucion,
        "coste": coste,
        "historial": historial,
        "mejores": mejores,
        "frecuencia": frecuencia,
        "fitness": fitness,
    }


def _figura_convergencia(historial, resultados, cfg):
    fig, ejes = plt.subplots(1, 2, figsize=(12, 4.3))
    s0 = historial[historial["semilla"] == resultados[0].semilla]
    ax = ejes[0]
    for col, etiqueta, color in [
        ("mejor_fitness_gen", "Mejor", ev.COLOR_SERIE[0]),
        ("media_fitness", "Media", ev.COLOR_SERIE[1]),
        ("peor_fitness", "Peor", ev.COLOR_NEUTRO),
    ]:
        ax.plot(s0["generacion"], s0[col], color=color, label=etiqueta)
    ax.set_title(f"Población por generación (semilla {resultados[0].semilla})")
    ax.set_xlabel("Generación")
    ax.set_ylabel("Fitness (F1 − λ·n/13)")
    ax.legend(loc="lower right")
    ax = ejes[1]
    for r in resultados:
        h = historial[historial["semilla"] == r.semilla]
        ax.plot(h["generacion"], h["mejor_fitness_global"], color="#c9c9c9", linewidth=1.2)
    media = historial.groupby("generacion")["mejor_fitness_global"].mean()
    ax.plot(
        media.index,
        media.values,
        color=ev.COLOR_SERIE[0],
        linewidth=2.2,
        label="Media entre semillas",
    )
    ax.plot([], [], color="#c9c9c9", linewidth=1.2, label="Cada semilla")
    ax.set_title(f"Mejor fitness acumulado ({len(resultados)} semillas)")
    ax.set_xlabel("Generación")
    ax.legend(loc="lower right")
    fig.suptitle(
        "E4 · Convergencia del algoritmo genético", fontweight="bold", color=ev.TEXTO_PRIMARIO
    )
    fig.tight_layout()
    ev.guardar_figura(fig, "e4_convergencia", cfg)


def _figura_frecuencias(frecuencia, n_semillas, cfg):
    f = frecuencia.sort_values("frecuencia")
    fig, ax = plt.subplots(figsize=(7.5, 5))
    colores = [ev.COLOR_SERIE[0] if s else "#c9c9c9" for s in f["en_solucion_final"]]
    ax.barh(
        [f"{v}  ({DESCRIPCION[v]})" for v in f["variable"]],
        f["frecuencia"],
        color=colores,
        height=0.65,
    )
    for i, (fr, n) in enumerate(zip(f["frecuencia"], f["veces"])):
        ax.text(
            fr + 0.01,
            i,
            f"{int(n)}/{n_semillas}",
            va="center",
            fontsize=8.5,
            color=ev.TEXTO_SECUNDARIO,
        )
    ax.set_xlim(0, 1.12)
    ax.set_xlabel("Fracción de semillas cuyo mejor cromosoma incluye la variable")
    ax.grid(axis="y", visible=False)
    ax.set_title("E4 · Estabilidad de la selección (azul: solución final)")
    fig.tight_layout()
    ev.guardar_figura(fig, "e4_frecuencia_variables", cfg)


def _figura_soluciones(matriz, semillas, finales, cfg):
    from matplotlib.colors import ListedColormap

    fig, ax = plt.subplots(figsize=(9, 0.42 * len(semillas) + 1.6))
    ax.imshow(
        matriz, cmap=ListedColormap(["#f1f1f1", ev.COLOR_SERIE[0]]), aspect="auto", vmin=0, vmax=1
    )
    ax.set_xticks(range(len(VARIABLES)), VARIABLES, rotation=45, ha="right")
    for lbl in ax.get_xticklabels():
        if lbl.get_text() in finales:
            lbl.set_fontweight("bold")
            lbl.set_color(ev.TEXTO_PRIMARIO)
    ax.set_yticks(range(len(semillas)), [f"semilla {s}" for s in semillas])
    ax.set_xticks(np.arange(-0.5, len(VARIABLES)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(semillas)), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.grid(which="major", visible=False)
    ax.tick_params(which="minor", length=0)
    ax.set_title(
        "E4 · Mejor cromosoma por semilla (azul = variable activa; "
        "en negrita, la solución final)",
        fontsize=10,
    )
    fig.tight_layout()
    ev.guardar_figura(fig, "e4_soluciones_por_semilla", cfg)


# ---------------------------------------------------------------------------
# E5: AG vs todas vs filtro univariado vs aleatorio
# ---------------------------------------------------------------------------
def cargar_solucion_ag(cfg: dict) -> dict:
    ruta = ruta_absoluta(cfg["rutas"]["tablas"]) / "e4_solucion_ag.json"
    if not ruta.exists():
        raise FileNotFoundError("Falta e4_solucion_ag.json: ejecuta antes E4.")
    return json.loads(ruta.read_text(encoding="utf-8"))


def e5_comparacion_seleccion(
    datos: dict, cfg: dict, eleccion: dict | None = None, solucion: dict | None = None
) -> dict:
    """Misma CV (5x3) y mismo modelo para: todas las variables, la solución
    del AG, el filtro de información mutua (top-k, ajustado DENTRO de cada
    fold) y subconjuntos aleatorios del mismo tamaño k (media de N)."""
    from src.genetic_algorithm import FiltroInfoMutua

    ev.aplicar_estilo()
    eleccion = eleccion or cargar_eleccion(cfg)
    solucion = solucion or cargar_solucion_ag(cfg)
    X, y = datos["X_train"], datos["y_train"]
    modelo = modelo_elegido(cfg, eleccion)
    fiqr = cfg["atipicos"]["factor_iqr"]
    k = solucion["n_variables"]
    semilla = cfg["semilla_global"]

    folds = {
        "todas": evaluar_cv(build_pipeline(modelo, VARIABLES, fiqr), X, y, cv_repetida(cfg)),
        "ag": evaluar_cv(
            build_pipeline(modelo, solucion["variables"], fiqr), X, y, cv_repetida(cfg)
        ),
    }
    pipe_filtro = build_pipeline(
        modelo, VARIABLES, fiqr, paso_previo=FiltroInfoMutua(k=k, semilla=semilla)
    )
    folds["filtro_mi"], estimadores = evaluar_cv(
        pipe_filtro, X, y, cv_repetida(cfg), devolver_estimadores=True
    )
    elegidas_filtro = pd.Series(
        [v for e in estimadores for v in e.named_steps["filtro"].variables_]
    ).value_counts()
    ev.guardar_tabla(
        pd.DataFrame(
            {
                "veces_elegida": elegidas_filtro,
                "fraccion_folds": elegidas_filtro / len(estimadores),
            }
        ),
        "e5_filtro_mi_variables_por_fold",
        cfg,
    )
    mi_train = FiltroInfoMutua(k=k, semilla=semilla).fit(X, y).puntuaciones_
    ev.guardar_tabla(
        mi_train.rename("informacion_mutua").round(4).to_frame(), "e5_informacion_mutua_train", cfg
    )

    # Subconjuntos aleatorios del mismo tamaño
    rng = np.random.default_rng(semilla)
    n_alea = cfg["algoritmo_genetico"]["n_subconjuntos_aleatorios"]
    filas_alea, folds_alea = [], []
    for i in range(n_alea):
        vars_i = sorted(rng.choice(VARIABLES, size=k, replace=False).tolist(), key=VARIABLES.index)
        f = evaluar_cv(build_pipeline(modelo, vars_i, fiqr), X, y, cv_repetida(cfg))
        folds_alea.append(f)
        filas_alea.append(
            {"subconjunto": i, "variables": " ".join(vars_i), **{m: f[m].mean() for m in METRICAS}}
        )
    aleatorios = pd.DataFrame(filas_alea)
    ev.guardar_tabla(aleatorios.round(4), "e5_subconjuntos_aleatorios", cfg, index=False)
    # Media de los N subconjuntos fold a fold (para comparar pareado)
    folds["aleatorio"] = sum(f[list(METRICAS)] for f in folds_alea) / n_alea

    nombres = {
        "todas": "Todas (13)",
        "ag": f"AG ({k})",
        "filtro_mi": f"Filtro IM top-{k}",
        "aleatorio": f"Aleatorio {k} (media de {n_alea})",
    }
    filas = []
    for clave, f in folds.items():
        fila = {
            "metodo": clave,
            "nombre": nombres[clave],
            "n_variables": 13 if clave == "todas" else k,
        }
        for m in METRICAS:
            fila[f"{m}_media"] = f[m].mean()
            fila[f"{m}_std"] = f[m].std(ddof=1)
        filas.append(fila)
    tabla = pd.DataFrame(filas).set_index("metodo")
    tabla.loc["aleatorio", "f1_std_entre_subconjuntos"] = aleatorios["f1"].std(ddof=1)
    ev.guardar_tabla(tabla.round(4), "e5_comparacion_seleccion", cfg)
    wil = pd.DataFrame(
        [
            {
                **comparar_wilcoxon(folds["ag"]["f1"], folds[o]["f1"], "f1"),
                "comparacion": f"ag vs {o}",
            }
            for o in ("todas", "filtro_mi", "aleatorio")
        ]
    ).set_index("comparacion")
    ev.guardar_tabla(wil.round(4), "e5_wilcoxon_ag_vs_otros", cfg)
    for clave in folds:
        LOG.info(
            "E5: %-22s F1 = %.3f ± %.3f",
            nombres[clave],
            folds[clave]["f1"].mean(),
            folds[clave]["f1"].std(),
        )
    _figura_e5(folds, aleatorios, nombres, cfg)
    return {"tabla": tabla, "folds": folds, "aleatorios": aleatorios, "wilcoxon": wil}


def _figura_e5(folds, aleatorios, nombres, cfg):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    orden = ["todas", "ag", "filtro_mi"]
    rng = np.random.default_rng(0)
    for i, clave in enumerate(orden, start=1):
        d = folds[clave]["f1"].values
        ax.boxplot(
            [d],
            positions=[i],
            widths=0.5,
            showfliers=False,
            boxprops=dict(color=ev.COLOR_NEUTRO),
            medianprops=dict(color=ev.TEXTO_PRIMARIO),
            whiskerprops=dict(color=ev.COLOR_NEUTRO),
            capprops=dict(color=ev.COLOR_NEUTRO),
        )
        ax.scatter(
            i + rng.uniform(-0.12, 0.12, len(d)),
            d,
            s=22,
            color=ev.COLOR_SERIE[0],
            edgecolor="white",
            linewidth=0.6,
            zorder=3,
        )
        ax.text(i, 1.02, f"{d.mean():.3f}", ha="center", color=ev.TEXTO_SECUNDARIO, fontsize=9)
    i = len(orden) + 1
    d = aleatorios["f1"].values
    ax.boxplot(
        [d],
        positions=[i],
        widths=0.5,
        showfliers=False,
        boxprops=dict(color=ev.COLOR_NEUTRO),
        medianprops=dict(color=ev.TEXTO_PRIMARIO),
        whiskerprops=dict(color=ev.COLOR_NEUTRO),
        capprops=dict(color=ev.COLOR_NEUTRO),
    )
    ax.scatter(
        i + rng.uniform(-0.12, 0.12, len(d)),
        d,
        s=22,
        color=ev.COLOR_SERIE[1],
        edgecolor="white",
        linewidth=0.6,
        zorder=3,
    )
    ax.text(i, 1.02, f"{d.mean():.3f}", ha="center", color=ev.TEXTO_SECUNDARIO, fontsize=9)
    ax.set_xticks(
        range(1, i + 1),
        [nombres[c].replace(" (", "\n(") for c in orden + ["aleatorio"]],
        fontsize=9,
    )
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("F1")
    ax.grid(axis="x", visible=False)
    ax.set_title(
        "E5 · Selección de variables con el mismo modelo y la misma CV 5×3\n"
        "(azul: F1 por fold; naranja: F1 medio de cada subconjunto aleatorio)",
        fontsize=10,
    )
    fig.tight_layout()
    ev.guardar_figura(fig, "e5_comparacion_seleccion", cfg)


# ---------------------------------------------------------------------------
# E6: modelo final (Etapa C): re-ajuste, calibración, OOF y bandas
# ---------------------------------------------------------------------------
def e6_calibracion(
    datos: dict, cfg: dict, eleccion: dict | None = None, solucion: dict | None = None
) -> dict:
    """Etapa C sobre train:

    1. GridSearchCV pequeño re-ajustado con el subconjunto del AG.
    2. CalibratedClassifierCV(sigmoid, cv=5) con esos hiperparámetros.
    3. Probabilidades OOF (CV anidada) -> curva de calibración, Brier, ECE.
       Se compara también la isotónica (solo informativo).
    4. Umbrales t_low / t_high y bandas de ml_level desde las OOF.
    5. Ajuste final sobre todo el train y guardado con joblib.
    """
    import joblib

    from src.models import construir_calibrado, probabilidades_oof

    ev.aplicar_estilo()
    eleccion = eleccion or cargar_eleccion(cfg)
    solucion = solucion or cargar_solucion_ag(cfg)
    X, y = datos["X_train"], datos["y_train"]
    nombre, variables = eleccion["modelo_elegido"], solucion["variables"]
    ccfg, ucfg = cfg["calibracion"], cfg["umbrales"]

    # 1) Re-ajuste de hiperparámetros sobre el subconjunto del AG
    hp, tabla_grid, _ = ajustar_hiperparametros(nombre, X, y, cfg, variables=variables)
    ev.guardar_tabla(tabla_grid.round(4), "e6_grid_subconjunto_ag", cfg, index=False)
    LOG.info("E6: hiperparámetros re-ajustados con %d variables: %s", len(variables), hp)

    # 2-3) Calibración y probabilidades OOF
    calibrado = construir_calibrado(nombre, hp, variables, cfg)
    with Cronometro() as t:
        p_oof = probabilidades_oof(calibrado, X, y, cfg)
    p_iso = probabilidades_oof(
        construir_calibrado(nombre, hp, variables, cfg, metodo="isotonic"), X, y, cfg
    )
    met = pd.DataFrame(
        {
            "sigmoide (elegida)": ev.metricas_probabilidad(y, p_oof, ccfg["n_bins_ece"]),
            "isotónica (comparación)": ev.metricas_probabilidad(y, p_iso, ccfg["n_bins_ece"]),
        }
    ).T
    ev.guardar_tabla(met.round(4), "e6_metricas_calibracion_oof", cfg)
    curva = ev.tabla_calibracion(y, p_oof, ccfg["n_bins_ece"])
    ev.guardar_tabla(curva.round(4), "e6_curva_calibracion_oof", cfg, index=False)
    LOG.info(
        "E6: OOF sigmoide -> Brier %.4f, ECE %.4f, AUC %.4f (%.1f s)",
        met.iloc[0]["brier"],
        met.iloc[0]["ece"],
        met.iloc[0]["roc_auc"],
        t.segundos,
    )

    # 4) Umbrales y bandas
    umbrales = ev.calcular_umbrales(
        y,
        p_oof,
        ucfg["recall_objetivo_t_low"],
        ucfg["precision_objetivo_t_high"],
        (ucfg["respaldo_t_low"], ucfg["respaldo_t_high"]),
        ucfg["min_positivos_t_high"],
    )
    if umbrales["usa_respaldo"]:
        LOG.warning(
            "E6: se usan umbrales de RESPALDO (%s, %s): %s",
            umbrales["t_low"],
            umbrales["t_high"],
            umbrales["motivo_respaldo"],
        )
    else:
        LOG.info(
            "E6: t_low = %.4f (recall OOF %.3f), t_high = %.4f (precisión OOF %.3f)",
            umbrales["t_low"],
            umbrales["recall_en_t_low"],
            umbrales["t_high"],
            umbrales["precision_en_t_high"],
        )
    niveles = ev.nivel_ml(p_oof, umbrales["t_low"], umbrales["t_high"])
    oof = pd.DataFrame(
        {
            "fila_csv": X.index,
            "y_real": y.values,
            "p_calibrada": p_oof,
            "p_isotonica": p_iso,
            "ml_level": niveles,
            "etiqueta_ml": ev.etiqueta_binaria(p_oof, umbrales["t_low"]),
        }
    )
    ev.guardar_tabla(oof.round(5), "e6_probabilidades_oof_train", cfg, index=False)
    bandas = (
        oof.groupby("ml_level")["y_real"]
        .agg(n="size", con_enfermedad="sum")
        .reindex(list(ev.NIVELES_ML))
    )
    bandas["sin_enfermedad"] = bandas["n"] - bandas["con_enfermedad"]
    bandas["pct_casos"] = (100 * bandas["n"] / len(oof)).round(1)
    bandas["pct_con_enfermedad"] = (100 * bandas["con_enfermedad"] / bandas["n"]).round(1)
    ev.guardar_tabla(bandas, "e6_bandas_oof_train", cfg)

    # 5) Ajuste final sobre todo el train y guardado
    with Cronometro() as t:
        calibrado.fit(X, y)
    paquete = {
        "modelo_calibrado": calibrado,
        "variables": variables,
        "modelo": nombre,
        "hiperparametros": hp,
        "umbrales": {"t_low": umbrales["t_low"], "t_high": umbrales["t_high"]},
        "metricas_oof": met.iloc[0].to_dict(),
        "modo_rapido": cfg["_modo_rapido"],
    }
    ruta_modelo = ruta_absoluta(cfg["rutas"]["modelos"]) / "modelo_final.joblib"
    ruta_modelo.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(paquete, ruta_modelo)
    resumen = {
        "modelo": nombre,
        "variables": variables,
        "hiperparametros": hp,
        "calibracion": {"metodo": ccfg["metodo"], "cv": ccfg["cv"], "ensemble": True},
        **{
            k: (float(v) if isinstance(v, (np.floating, float)) else v)
            for k, v in umbrales.items()
        },
        "metricas_oof": {k: round(float(v), 4) for k, v in met.iloc[0].items()},
        "bandas_oof": {nv: int(bandas.loc[nv, "n"]) for nv in ev.NIVELES_ML},
        "ruta_modelo": _ruta_legible(ruta_modelo),
        "modo_rapido": cfg["_modo_rapido"],
    }
    (ruta_absoluta(cfg["rutas"]["tablas"]) / "e6_umbrales.json").write_text(
        json.dumps(resumen, indent=2, ensure_ascii=False, default=_json_default), encoding="utf-8"
    )
    LOG.info("E6: modelo final guardado en %s (%.1f s)", ruta_modelo, t.segundos)

    _figura_calibracion(curva, y, p_oof, p_iso, met, cfg)
    _figura_umbrales(y, p_oof, umbrales, cfg)
    return {
        "umbrales": umbrales,
        "metricas": met,
        "oof": oof,
        "bandas": bandas,
        "paquete": paquete,
        "hiperparametros": hp,
    }


def _figura_calibracion(curva, y, p_oof, p_iso, met, cfg):
    fig, ejes = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw={"width_ratios": [1, 1.15]})
    ax = ejes[0]
    ax.plot(
        [0, 1],
        [0, 1],
        color=ev.COLOR_NEUTRO,
        linestyle="--",
        linewidth=1.2,
        label="Calibración perfecta",
    )
    iso = ev.tabla_calibracion(y, p_iso, len(curva))
    for tabla, etiqueta, color in [
        (
            curva,
            f"Sigmoide (Brier {met.iloc[0]['brier']:.3f}, ECE {met.iloc[0]['ece']:.3f})",
            ev.COLOR_SERIE[0],
        ),
        (
            iso,
            f"Isotónica (Brier {met.iloc[1]['brier']:.3f}, ECE {met.iloc[1]['ece']:.3f})",
            ev.COLOR_SERIE[1],
        ),
    ]:
        t = tabla.dropna()
        ax.plot(
            t["prob_media"],
            t["frecuencia_observada"],
            marker="o",
            markersize=7,
            color=color,
            label=etiqueta,
            markeredgecolor="white",
        )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_xlabel("Probabilidad predicha (media del bin)")
    ax.set_ylabel("Frecuencia observada de enfermedad")
    ax.set_title("Diagrama de fiabilidad (OOF, 10 bins)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=8.5)
    ax = ejes[1]
    bins = np.linspace(0, 1, 21)
    for clase, color in [(0, ev.COLOR_SANO), (1, ev.COLOR_ENFERMO)]:
        ax.hist(
            p_oof[np.asarray(y) == clase],
            bins=bins,
            histtype="step",
            linewidth=2,
            color=color,
            label=ev.ETIQUETAS_CLASE[clase],
        )
    ax.set_xlabel("Probabilidad calibrada (sigmoide)")
    ax.set_ylabel("Pacientes de train")
    ax.set_title("Distribución de probabilidades OOF por clase")
    ax.legend(loc="upper center")
    fig.suptitle(
        "E6 · Calibración del modelo final (SVM + Platt, CV 5)",
        fontweight="bold",
        color=ev.TEXTO_PRIMARIO,
    )
    fig.tight_layout()
    ev.guardar_figura(fig, "e6_calibracion", cfg)


def _figura_umbrales(y, p, umbrales, cfg):
    y = np.asarray(y)
    ts = np.linspace(0, 1, 201)
    rec, prec = [], []
    for t in ts:
        pred = p >= t
        tp = (pred & (y == 1)).sum()
        rec.append(tp / (y == 1).sum())
        prec.append(tp / pred.sum() if pred.any() else np.nan)
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    t_low, t_high = umbrales["t_low"], umbrales["t_high"]
    for (a, b), etiqueta, color in [
        ((0, t_low), "bajo", ev.COLOR_SANO),
        ((t_low, t_high), "incierto", "#9a9a9a"),
        ((t_high, 1), "alto", ev.COLOR_ENFERMO),
    ]:
        ax.axvspan(a, b, color=color, alpha=0.08, linewidth=0)
        ax.text(
            (a + b) / 2,
            1.04,
            f"ml_level = {etiqueta}",
            ha="center",
            fontsize=9,
            color=ev.TEXTO_SECUNDARIO,
        )
    ax.plot(ts, rec, color=ev.COLOR_SERIE[0], label="Recall (OOF)")
    ax.plot(ts, prec, color=ev.COLOR_SERIE[1], label="Precisión (OOF)")
    ax.axhline(umbrales["recall_objetivo"], color=ev.COLOR_SERIE[0], linestyle=":", linewidth=1)
    ax.axhline(umbrales["precision_objetivo"], color=ev.COLOR_SERIE[1], linestyle=":", linewidth=1)
    for t, nombre in [(t_low, "t_low"), (t_high, "t_high")]:
        ax.axvline(t, color=ev.TEXTO_PRIMARIO, linewidth=1.2)
        ax.text(t, 0.03, f" {nombre} = {t:.3f}", fontsize=9, color=ev.TEXTO_PRIMARIO)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.09)
    ax.set_xlabel("Umbral sobre la probabilidad calibrada")
    ax.set_ylabel("Valor de la métrica")
    titulo = "E6 · Bandas de ml_level a partir de probabilidades OOF de train"
    if umbrales["usa_respaldo"]:
        titulo += "\n(RESPALDO 0.35 / 0.65: " + umbrales["motivo_respaldo"] + ")"
    ax.set_title(titulo, fontsize=10.5)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.08))
    fig.tight_layout()
    ev.guardar_figura(fig, "e6_umbrales_bandas", cfg)


# ---------------------------------------------------------------------------
# E7: evaluación del sistema integrado (desde las predicciones congeladas)
# ---------------------------------------------------------------------------
REVISION = ("CUESTIONADA", "NO_CONCLUYENTE")


def evaluacion_integrada(df: pd.DataFrame) -> dict:
    """Análisis del sistema integrado sobre un DataFrame con columnas
    y_real, ml_level, etiqueta_final, regla_ganadora, accion_final y
    validacion_ml (test congelado o, a modo descriptivo, OOF de train)."""
    tabla = (
        df.groupby(["ml_level", "regla_ganadora", "accion_final", "validacion_ml"])["y_real"]
        .agg(n="size", con_enfermedad="sum")
        .reset_index()
    )
    tabla["sin_enfermedad"] = tabla["n"] - tabla["con_enfermedad"]
    tabla["ml_level"] = pd.Categorical(tabla["ml_level"], list(ev.NIVELES_ML), ordered=True)
    tabla = tabla.sort_values(["ml_level", "regla_ganadora"]).reset_index(drop=True)

    df = df.assign(revision=df["validacion_ml"].isin(REVISION))
    fn = df[(df["y_real"] == 1) & (df["etiqueta_final"] == 0)]
    fp = df[(df["y_real"] == 0) & (df["etiqueta_final"] == 1)]
    errores = pd.DataFrame(
        [
            {
                "error_ml": nombre,
                "n": len(sub),
                **{
                    f"n_{v.lower()}": int((sub["validacion_ml"] == v).sum())
                    for v in ("CONFIRMADA", "CUESTIONADA", "NO_CONCLUYENTE")
                },
                "n_marcados_revision": int(sub["revision"].sum()),
                "pct_marcados_revision": (
                    round(100 * sub["revision"].mean(), 1) if len(sub) else np.nan
                ),
            }
            for nombre, sub in [
                ("falsos negativos (y=1, p < t_low)", fn),
                ("falsos positivos (y=0, p >= t_low)", fp),
            ]
        ]
    )
    conf = df[df["validacion_ml"] == "CONFIRMADA"]
    carga = pd.DataFrame(
        [
            {
                "casos": len(df),
                "marcados_revision": int(df["revision"].sum()),
                "pct_marcados_revision": round(100 * df["revision"].mean(), 1),
                "cuestionados": int((df["validacion_ml"] == "CUESTIONADA").sum()),
                "no_concluyentes": int((df["validacion_ml"] == "NO_CONCLUYENTE").sum()),
                "confirmados": len(conf),
                "confirmados_alto_con_enfermedad": int(
                    ((conf["ml_level"] == "alto") & (conf["y_real"] == 1)).sum()
                ),
                "confirmados_alto_total": int((conf["ml_level"] == "alto").sum()),
                "confirmados_bajo_sin_enfermedad": int(
                    ((conf["ml_level"] == "bajo") & (conf["y_real"] == 0)).sum()
                ),
                "confirmados_bajo_total": int((conf["ml_level"] == "bajo").sum()),
                "enfermos_sin_revision_y_no_confirmados_alto": int(
                    ((df["y_real"] == 1) & ~df["revision"] & (df["ml_level"] != "alto")).sum()
                ),
            }
        ]
    )
    return {"tabla": tabla, "errores": errores, "carga": carga}


def e7_sistema_integrado(datos: dict, cfg: dict) -> dict:
    """E7 sobre las predicciones de test CONGELADAS. Como contexto
    (descriptivo) se repite el análisis con las probabilidades OOF de train."""
    from src.expert_system import SistemaExperto
    from src.pipeline import cargar_congeladas
    from src.preprocessing import indicadores_calidad

    ev.aplicar_estilo()
    test, _ = cargar_congeladas(cfg)
    res_test = evaluacion_integrada(test)
    for clave, df in res_test.items():
        ev.guardar_tabla(df, f"e7_{clave}_test", cfg, index=False)

    # Contexto: mismo análisis sobre OOF de train (no informa decisiones)
    oof = pd.read_csv(ruta_absoluta(cfg["rutas"]["tablas"]) / "e6_probabilidades_oof_train.csv")
    se = SistemaExperto(cfg["rutas"]["reglas"])
    filas = []
    for _, o in oof.iterrows():
        caso = {
            v: (
                None
                if pd.isna(datos["crudo"].loc[int(o["fila_csv"]), v])
                else float(datos["crudo"].loc[int(o["fila_csv"]), v])
            )
            for v in VARIABLES
        }
        r = se.evaluar_paciente(caso, o["ml_level"], indicadores_calidad(caso)["imputed_count"])
        filas.append(
            {
                "y_real": int(o["y_real"]),
                "ml_level": o["ml_level"],
                "etiqueta_final": int(o["etiqueta_ml"]),
                "regla_ganadora": r["regla_ganadora"],
                "accion_final": r["accion_final"],
                "validacion_ml": r["validacion_ml"],
            }
        )
    res_train = evaluacion_integrada(pd.DataFrame(filas))
    for clave, df in res_train.items():
        ev.guardar_tabla(df, f"e7_{clave}_train_oof", cfg, index=False)

    c = res_test["carga"].iloc[0]
    LOG.info(
        "E7 (test): %d/%d casos marcados para revisión (%.1f %%)",
        c["marcados_revision"],
        c["casos"],
        c["pct_marcados_revision"],
    )
    for _, e in res_test["errores"].iterrows():
        LOG.info(
            "E7 (test): %s: %d, marcados para revisión %d",
            e["error_ml"],
            e["n"],
            e["n_marcados_revision"],
        )
    _figura_e7(res_test["tabla"], cfg)
    return {"test": res_test, "train_oof": res_train}


def _figura_e7(tabla: pd.DataFrame, cfg: dict):
    t = tabla.iloc[::-1].reset_index(drop=True)
    etiquetas = [f"{r.ml_level} · {r.regla_ganadora} · {r.validacion_ml}" for r in t.itertuples()]
    fig, ax = plt.subplots(figsize=(10, 0.55 * len(t) + 1.6))
    y = np.arange(len(t))
    alto = 0.38
    ax.barh(
        y + alto / 2 + 0.01,
        t["sin_enfermedad"],
        height=alto,
        color=ev.COLOR_SANO,
        label=ev.ETIQUETAS_CLASE[0],
    )
    ax.barh(
        y - alto / 2 - 0.01,
        t["con_enfermedad"],
        height=alto,
        color=ev.COLOR_ENFERMO,
        label=ev.ETIQUETAS_CLASE[1],
    )
    for yi, (s, e) in enumerate(zip(t["sin_enfermedad"], t["con_enfermedad"])):
        ax.text(
            s + 0.2, yi + alto / 2, str(s), va="center", fontsize=8.5, color=ev.TEXTO_SECUNDARIO
        )
        ax.text(
            e + 0.2, yi - alto / 2, str(e), va="center", fontsize=8.5, color=ev.TEXTO_SECUNDARIO
        )
    ax.set_yticks(y, etiquetas, fontsize=9)
    ax.set_xlabel("Pacientes de test")
    ax.set_xlim(0, max(t["sin_enfermedad"].max(), t["con_enfermedad"].max()) * 1.08 + 1)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    ax.set_title(
        "E7 · Sistema integrado en test: ml_level · regla ganadora · validación del ML",
        fontsize=10.5,
    )
    fig.tight_layout()
    ev.guardar_figura(fig, "e7_sistema_integrado_test", cfg)


# ---------------------------------------------------------------------------
# E8: test final (bootstrap IC 95 %, curvas, calibración y análisis por sexo)
# ---------------------------------------------------------------------------
MODELOS_TEST = {
    # clave: (columna_pred, columna_score, nombre)
    "random_forest": (
        "random_forest_pred",
        "random_forest_score",
        "Random Forest (13 var., umbral 0.5)",
    ),
    "svm": ("svm_pred", "svm_score", "SVM (13 var., umbral 0.5)"),
    "final_t_low": ("etiqueta_final", "p_final", "Sistema final (9 var., calibrado, p ≥ t_low)"),
    "final_05": ("etiqueta_final_05", "p_final", "Sistema final (9 var., calibrado, p ≥ 0.5)"),
}


def e8_test_final(datos: dict, cfg: dict) -> dict:
    """Todas las métricas de test salen del archivo de predicciones congeladas."""
    from sklearn.metrics import roc_curve

    from src.pipeline import cargar_congeladas

    ev.aplicar_estilo()
    test, alea = cargar_congeladas(cfg)
    y = test["y_real"].values
    bcfg = cfg["bootstrap"]
    indices = ev.indices_bootstrap(len(y), bcfg["n_remuestreos"], cfg["semilla_global"])

    # 1) Métricas + IC 95 % (mismos remuestreos para todos los modelos)
    filas, matrices = [], []
    for clave, (cp, cs, nombre) in MODELOS_TEST.items():
        ic = ev.bootstrap_ic(y, test[cp].values, test[cs].values, indices, bcfg["nivel_confianza"])
        filas.append(ic.reset_index().assign(modelo=clave, nombre=nombre))
        cm = ev.matriz_confusion(y, test[cp].values)
        matrices.append(
            {
                "modelo": clave,
                "VN": cm.iloc[0, 0],
                "FP": cm.iloc[0, 1],
                "FN": cm.iloc[1, 0],
                "VP": cm.iloc[1, 1],
            }
        )
    metricas = pd.concat(filas, ignore_index=True)[
        ["modelo", "nombre", "metrica", "valor", "ic_inf", "ic_sup", "remuestreos_validos"]
    ]
    ev.guardar_tabla(metricas.round(4), "e8_metricas_test_ic95", cfg, index=False)
    ev.guardar_tabla(pd.DataFrame(matrices), "e8_matrices_confusion_test", cfg, index=False)
    for clave in MODELOS_TEST:
        m = metricas[metricas["modelo"] == clave].set_index("metrica")
        LOG.info(
            "E8: %-13s F1 = %.3f [%.3f, %.3f]  Recall = %.3f [%.3f, %.3f]",
            clave,
            m.loc["f1", "valor"],
            m.loc["f1", "ic_inf"],
            m.loc["f1", "ic_sup"],
            m.loc["recall", "valor"],
            m.loc["recall", "ic_inf"],
            m.loc["recall", "ic_sup"],
        )

    # 2) Calibración en test (parte final de E6)
    cal = pd.DataFrame(
        [ev.metricas_probabilidad(y, test["p_final"].values, cfg["calibracion"]["n_bins_ece"])]
    ).round(4)
    cal.insert(0, "n_test", len(y))
    ev.guardar_tabla(cal, "e6_calibracion_test", cfg, index=False)
    curva_test = ev.tabla_calibracion(y, test["p_final"].values, cfg["calibracion"]["n_bins_ece"])
    ev.guardar_tabla(curva_test.round(4), "e6_curva_calibracion_test", cfg, index=False)
    LOG.info("E8: calibración en test -> Brier %.4f, ECE %.4f", cal["brier"][0], cal["ece"][0])

    # 3) E5 en test (selección de variables, umbral 0.5)
    filas_e5 = []
    for clave, (cp, cs, nombre) in {
        "todas": ("svm_pred", "svm_score", "Todas (13)"),
        "ag": ("e5_ag_pred", "e5_ag_score", "AG"),
        "filtro_mi": ("e5_filtro_mi_pred", "e5_filtro_mi_score", "Filtro IM top-k"),
    }.items():
        filas_e5.append(
            {
                "metodo": clave,
                "nombre": nombre,
                **ev.metricas_clasificacion(y, test[cp].values, test[cs].values),
            }
        )
    cols = [c for c in alea.columns if c.startswith("subconjunto_")]
    met_alea = pd.DataFrame([ev.metricas_clasificacion(y, alea[c].values) for c in cols])
    filas_e5.append(
        {
            "metodo": "aleatorio",
            "nombre": f"Aleatorio (media de {len(cols)})",
            **met_alea.mean().to_dict(),
            "f1_std_entre_subconjuntos": met_alea["f1"].std(),
        }
    )
    ev.guardar_tabla(
        pd.DataFrame(filas_e5).round(4), "e5_comparacion_seleccion_test", cfg, index=False
    )

    # 4) Análisis por sexo (exploratorio: subgrupos muy pequeños)
    filas_sexo = []
    rng_semilla = cfg["semilla_global"]
    for sexo, etiqueta in [(0.0, "mujer"), (1.0, "hombre")]:
        sub = test[test["sex"] == sexo]
        ys = sub["y_real"].values
        idx = ev.indices_bootstrap(len(ys), bcfg["n_remuestreos"], rng_semilla)
        ic = ev.bootstrap_ic(
            ys, sub["etiqueta_final"].values, sub["p_final"].values, idx, bcfg["nivel_confianza"]
        )
        for metrica, fila in ic.iterrows():
            filas_sexo.append(
                {
                    "sexo": etiqueta,
                    "n": len(sub),
                    "con_enfermedad": int(ys.sum()),
                    "metrica": metrica,
                    **fila.to_dict(),
                }
            )
        filas_sexo.append(
            {
                "sexo": etiqueta,
                "n": len(sub),
                "con_enfermedad": int(ys.sum()),
                "metrica": "pct_marcados_revision",
                "valor": 100 * sub["validacion_ml"].isin(REVISION).mean(),
            }
        )
    por_sexo = pd.DataFrame(filas_sexo)
    ev.guardar_tabla(por_sexo.round(4), "e8_por_sexo_test", cfg, index=False)

    _figura_matrices(matrices, cfg)
    _figura_roc(test, y, roc_curve, cfg)
    _figura_ic(metricas, cfg)
    _figura_calibracion_test(curva_test, cal, cfg)
    _figura_sexo(por_sexo, cfg)
    return {"metricas": metricas, "matrices": matrices, "calibracion": cal, "por_sexo": por_sexo}


def _figura_matrices(matrices, cfg):
    fig, ejes = plt.subplots(1, 4, figsize=(14, 3.6))
    for ax, m in zip(ejes, matrices):
        cm = np.array([[m["VN"], m["FP"]], [m["FN"], m["VP"]]])
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.sum())
        for i in range(2):
            for j in range(2):
                etiqueta = [["VN", "FP"], ["FN", "VP"]][i][j]
                ax.text(
                    j,
                    i,
                    f"{cm[i, j]}\n{etiqueta}",
                    ha="center",
                    va="center",
                    fontsize=11,
                    color="white" if cm[i, j] > cm.sum() * 0.45 else ev.TEXTO_PRIMARIO,
                )
        ax.set_xticks([0, 1], ["pred 0", "pred 1"])
        ax.set_yticks([0, 1], ["real 0", "real 1"])
        ax.grid(False)
        ax.set_title(MODELOS_TEST[m["modelo"]][2].replace(" (", "\n("), fontsize=9)
    fig.suptitle(
        "E8 · Matrices de confusión en test (n = %d, evaluado una sola vez)" % cm.sum(),
        fontweight="bold",
        color=ev.TEXTO_PRIMARIO,
    )
    fig.tight_layout()
    ev.guardar_figura(fig, "e8_matrices_confusion_test", cfg)


def _figura_roc(test, y, roc_curve, cfg):
    from sklearn.metrics import roc_auc_score

    fig, ax = plt.subplots(figsize=(5.8, 5.4))
    ax.plot([0, 1], [0, 1], color=ev.COLOR_NEUTRO, linestyle="--", linewidth=1)
    # El sistema final se dibuja el ÚLTIMO (encima) y con línea discontinua
    # para que no quede oculto donde las curvas coinciden.
    series = [
        ("random_forest_score", "Random Forest, 13 variables", ev.COLOR_SERIE[2], "-", 2.6),
        ("svm_score", "SVM, 13 variables", ev.COLOR_SERIE[1], "-", 2.0),
        ("p_final", "Sistema final (calibrado, 9 var.)", ev.COLOR_SERIE[0], (0, (4, 2)), 2.0),
    ]
    for cs, nombre, color, estilo, grosor in series:
        fpr, tpr, _ = roc_curve(y, test[cs])
        ax.plot(
            fpr,
            tpr,
            color=color,
            linestyle=estilo,
            linewidth=grosor,
            label=f"{nombre} (AUC {roc_auc_score(y, test[cs]):.3f})",
        )
    ax.set_xlabel("Tasa de falsos positivos")
    ax.set_ylabel("Tasa de verdaderos positivos (Recall)")
    ax.set_aspect("equal")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.set_title("E8 · Curvas ROC en test")
    fig.tight_layout()
    ev.guardar_figura(fig, "e8_curvas_roc_test", cfg)


def _figura_ic(metricas, cfg):
    claves = list(MODELOS_TEST)
    nombres_m = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    fig, ax = plt.subplots(figsize=(11, 4.6))
    colores = ev.COLOR_SERIE + ["#6a4ce2"]
    ancho = 0.8 / len(claves)
    for k, clave in enumerate(claves):
        m = metricas[metricas["modelo"] == clave].set_index("metrica").loc[nombres_m]
        x = np.arange(len(nombres_m)) + (k - (len(claves) - 1) / 2) * ancho
        ax.errorbar(
            x,
            m["valor"],
            yerr=[m["valor"] - m["ic_inf"], m["ic_sup"] - m["valor"]],
            fmt="o",
            color=colores[k],
            markersize=7,
            capsize=3,
            linewidth=1.4,
            markeredgecolor="white",
            label=MODELOS_TEST[clave][2],
        )
    ax.set_xticks(range(len(nombres_m)), ["Accuracy", "Precisión", "Recall", "F1", "ROC-AUC"])
    ax.set_ylim(0.4, 1.02)
    ax.set_ylabel("Valor en test (IC 95 % bootstrap)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, fontsize=8.5)
    ax.set_title("E8 · Métricas en test con IC 95 % (1000 remuestreos, mismos índices para todos)")
    fig.tight_layout()
    ev.guardar_figura(fig, "e8_metricas_ic95_test", cfg)


def _figura_calibracion_test(curva, cal, cfg):
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    ax.plot([0, 1], [0, 1], color=ev.COLOR_NEUTRO, linestyle="--", linewidth=1.2)
    t = curva.dropna()
    ax.plot(
        t["prob_media"],
        t["frecuencia_observada"],
        color=ev.COLOR_SERIE[0],
        linewidth=1.5,
        zorder=2,
    )
    # Tamaño del punto proporcional al nº de casos del bin
    ax.scatter(
        t["prob_media"],
        t["frecuencia_observada"],
        s=18 + 9 * t["n"],
        color=ev.COLOR_SERIE[0],
        edgecolor="white",
        linewidth=1,
        zorder=3,
    )
    ax.text(
        0.98,
        0.04,
        "tamaño del punto ∝ nº de casos\n"
        + "n por bin: "
        + ", ".join(str(int(n)) for n in t["n"]),
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8,
        color=ev.TEXTO_SECUNDARIO,
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.03)
    ax.set_aspect("equal")
    ax.set_xlabel("Probabilidad predicha (media del bin)")
    ax.set_ylabel("Frecuencia observada de enfermedad")
    ax.set_title(
        f"E6 (test) · Fiabilidad: Brier {cal['brier'][0]:.3f}, ECE {cal['ece'][0]:.3f}\n"
        f"(n = {cal['n_test'][0]}: bins con muy pocos casos)",
        fontsize=10,
    )
    fig.tight_layout()
    ev.guardar_figura(fig, "e6_calibracion_test", cfg)


def _figura_sexo(por_sexo, cfg):
    metr = ["accuracy", "precision", "recall", "f1"]
    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    for k, (sexo, color) in enumerate(
        [("mujer", ev.COLOR_SERIE[0]), ("hombre", ev.COLOR_SERIE[1])]
    ):
        m = por_sexo[(por_sexo["sexo"] == sexo)].set_index("metrica").loc[metr]
        x = np.arange(len(metr)) + (k - 0.5) * 0.25
        ax.errorbar(
            x,
            m["valor"],
            yerr=[m["valor"] - m["ic_inf"], m["ic_sup"] - m["valor"]],
            fmt="o",
            color=color,
            markersize=7,
            capsize=3,
            markeredgecolor="white",
            label=f"{sexo} (n = {int(m['n'].iloc[0])}, con enfermedad = "
            f"{int(m['con_enfermedad'].iloc[0])})",
        )
    ax.set_xticks(range(len(metr)), ["Accuracy", "Precisión", "Recall", "F1"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Valor (IC 95 % bootstrap)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower left", fontsize=8.5)
    ax.set_title(
        "E8 · Sistema final por sexo en test (EXPLORATORIO: subgrupos muy pequeños)", fontsize=10
    )
    fig.tight_layout()
    ev.guardar_figura(fig, "e8_por_sexo_test", cfg)


def _ruta_legible(ruta) -> str:
    """Ruta relativa al proyecto si cae dentro de él; si no, absoluta."""
    from pathlib import Path

    ruta = Path(ruta)
    try:
        return ruta.relative_to(ruta_absoluta(".")).as_posix()
    except ValueError:
        return ruta.as_posix()
