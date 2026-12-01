# SISTD – Apoyo a la decisión para el riesgo de enfermedad cardíaca

> ⚠️ **AVISO LEGAL:** sistema **académico y educativo** de apoyo a la decisión.
> **No es una herramienta diagnóstica** y no sustituye la valoración de un
> profesional de la salud. Toda salida del sistema incluye este aviso.

Trabajo de Curso de *Inteligencia Artificial y Aprendizaje Automático*.
Sistema Inteligente de Soporte a la Toma de Decisiones (SISTD) para estimar el
riesgo de enfermedad cardíaca con la base **Cleveland** de UCI Heart Disease.

## Descripción

El sistema integra tres módulos que dependen unos de otros:

| Módulo | Qué hace | Código |
|---|---|---|
| **1. Núcleo predictivo (ML)** | Pipeline de scikit-learn con imputación, recorte de atípicos por IQR, one-hot y escalado. Compara Random Forest y SVM (más Dummy y regresión logística como referencias) con CV estratificada 5×3, ajusta hiperparámetros con GridSearchCV y calibra la probabilidad (sigmoide). | `src/preprocessing.py`, `src/models.py` |
| **2. Conocimiento (sistema experto)** | Motor de reglas de producción con **encadenamiento hacia adelante** en dos etapas, escrito desde cero. Base de conocimiento en `knowledge/rules.json`. **Valida o filtra** la predicción del ML (`validacion_ml` = CONFIRMADA / CUESTIONADA / NO_CONCLUYENTE) y propone una acción final. | `src/expert_system.py` |
| **3. Búsqueda y optimización (AG)** | Algoritmo genético **desde cero** (numpy) para seleccionar variables; fitness = F1 en CV − λ·(nº variables / 13). | `src/genetic_algorithm.py` |

**Cómo se conectan (`src/pipeline.py`, clase `DecisionSupportSystem`):**

```
Entrenamiento (solo train):
  Etapa A  ML con las 13 variables -> modelo elegido (SVM) + hiperparámetros
  Etapa B  AG con ese modelo -> subconjunto de variables (9 de 13)
  Etapa C  re-ajuste con el subconjunto + calibración + umbrales t_low / t_high (OOF)
  Etapa D  carga de la base de conocimiento (no se entrena)

Inferencia (predict_case):
  paciente (13 variables crudas, admite faltantes)
    -> indicadores de calidad (qué falta / qué se imputa)
    -> ML con las variables del AG -> probabilidad calibrada -> ml_level (bajo / incierto / alto)
    -> sistema experto con los valores CRUDOS de las 13 variables (incluidas las que el AG
       descartó) + ml_level -> validacion_ml, acción final, traza y explicación
```

Las variables que el AG descarta del modelo (edad, presión arterial, glucemia
y ECG en reposo) siguen llegando al sistema experto, que las usa para derivar
factores de riesgo: es conocimiento complementario al modelo.

## Requisitos

- Windows, Linux o macOS con **Python 3.12** (desarrollado y probado con 3.12).
- Librerías (versiones fijadas en `requirements.txt`): numpy, pandas, scipy,
  scikit-learn, matplotlib, joblib, PyYAML, jsonschema, pytest, python-docx
  (informe Word) y ucimlrepo (solo para la descarga inicial). La interfaz usa
  Tkinter, que viene incluido en Python para Windows.
- Internet **solo una vez**, para instalar dependencias (y, si hiciera falta,
  descargar el dataset). Después, el sistema funciona **100 % offline**.

## Instalación paso a paso (entorno virtual)

**Windows (PowerShell):**

```powershell
cd "D:\proyecto de IA"
python -m venv .venv
.\.venv\Scripts\Activate.ps1        # en CMD: .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Si PowerShell bloquea la activación del entorno, ejecuta una sola vez
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` y repite la activación.

**Linux / macOS:**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Descarga de datos

El CSV ya viene incluido en `data/raw/heart_cleveland.csv` (303 filas × 14
columnas). Solo hace falta descargarlo de nuevo si se borra:

```powershell
python scripts/download_data.py           # descarga si no existe y valida
python scripts/download_data.py --force   # fuerza la descarga
```

El script prueba, en orden, `ucimlrepo` (`fetch_ucirepo(id=45)`), el zip
oficial de UCI y una copia en GitHub del archivo original, que solo se acepta
si su huella SHA-256 coincide (ver decisión 2). Después valida el archivo
(dimensiones, distribución de `num` = 164/55/36/35/13 y faltantes solo en `ca`
y `thal`) y se detiene con un error claro si algo no coincide.

## Ejecutar todo

```powershell
python run_all.py          # modo completo: resultados finales en results/ (~8 min)
python run_all.py --fast   # modo rápido: solo para pruebas, en results/rapido/ (~1 min)
```

`run_all.py` regenera **todas** las tablas y figuras sin intervención, en este
orden:

1. **E1** EDA y calidad de datos (solo train) y **E2** comparación de modelos base.
2. `DecisionSupportSystem.fit`: Etapa A (**E3**, hiperparámetros y elección del
   modelo), Etapa B (**E4**, AG), Etapa C (**E6**, calibración y umbrales) y Etapa D.
3. **E5**: AG frente a todas las variables, filtro univariado y subconjuntos aleatorios (CV en train).
4. `DecisionSupportSystem.evaluate`: **único punto que usa el test**, que se predice una
   sola vez y se guarda "congelado".
5. **E7** (sistema integrado) y **E8** (IC por bootstrap, curvas y análisis por sexo),
   calculados **solo** a partir de las predicciones congeladas.

## Interfaz gráfica

**Con doble clic en `SISTD.exe`** (en la carpeta del proyecto), o desde PowerShell:

```powershell
python interfaz.py        # o bien: python main.py --gui
```

`SISTD.exe` es un **lanzador** (62 KB): abre la interfaz con el entorno
virtual del proyecto (`.venv\Scripts\pythonw.exe interfaz.py`) sin mostrar la
ventana de consola. Requisitos y comportamiento:

- Debe estar **dentro de la carpeta del proyecto** (junto a `interfaz.py`) y el
  entorno virtual `.venv` debe existir con las dependencias instaladas (ver
  «Instalación»). Si falta algo, muestra un mensaje con los pasos a seguir.
- Si Python termina con un error (por ejemplo, falta una librería), lo avisa y
  guarda el detalle en `results\logs\error_interfaz.log`.
- Para crear un acceso directo en el escritorio: clic derecho en `SISTD.exe`
  → *Mostrar más opciones* → *Enviar a* → *Escritorio (crear acceso directo)*.
- Al ser un programa sin firma digital, la primera vez Windows puede mostrar
  «Windows protegió su PC»: pulsa *Más información* → *Ejecutar de todas formas*.
- El código fuente está en `launcher/` (`sistd_launcher.c`, icono y recursos);
  se recompila con `launcher/construir_launcher.sh` (MinGW-w64).

Es una ventana (Tkinter, incluido en Python para Windows; funciona sin
internet) con un formulario para los 13 datos del paciente. Cada campo indica
si es **● Obligatorio** u **○ Opcional**:

| Tipo | Campos | Motivo |
|---|---|---|
| **Obligatorio (10)** | edad, sexo, tipo de dolor torácico, colesterol, FC máxima, angina de esfuerzo, depresión del ST, pendiente del ST, vasos coloreados, gammagrafía con talio | Son las 9 variables que el AG seleccionó y que usa el modelo, más la **edad**, que necesitan las reglas (riesgo por edad y FC esperada). |
| **Opcional (3)** | presión arterial sistólica, glucemia en ayunas > 120, ECG en reposo | El AG las descartó del modelo. Si se rellenan, las usa el sistema experto para derivar factores de riesgo; si no, el análisis lo indica. |

La lista de obligatorios se calcula a partir del modelo guardado: si se
reentrena y cambian las variables, la interfaz se adapta sola.

Uso:
1. Rellena los campos (o pulsa **Cargar ejemplo**). Los decimales admiten coma o punto.
2. Pulsa **Analizar**. Si falta un obligatorio o hay un valor no válido, el
   campo se marca en rojo y se explica el error.
3. Confirma el envío de los datos en el cuadro que muestra el resumen.
4. El análisis aparece a la derecha: nivel de riesgo (BAJO / INCIERTO / ALTO)
   y probabilidad, concordancia con los hallazgos clínicos, recomendación,
   hallazgos clínicos (redactados con los valores del paciente) y calidad de los
   datos. El aviso legal está fijo en la cabecera de la ventana.
5. **Generar informe Word** guarda `Analisis_SISTD_AAAAMMDD_HHMMSS.docx` en
   `C:\Users\Merly\OneDrive\Documentos` (configurable en `config/config.yaml`,
   clave `informes.carpeta_word`). Si esa carpeta no existe en el equipo,
   pregunta dónde guardarlo. En Windows ofrece abrir el documento al terminar.

El informe Word incluye solo información clínica: aviso legal (al inicio),
resultado, hallazgos clínicos, calidad de los datos y datos del paciente. No
incluye detalles técnicos del procedimiento (bandas de probabilidad, códigos de
reglas ni traza); esos detalles siguen disponibles en `python main.py --patient
archivo.json`.

## Demo y uso con un paciente (línea de comandos)

```powershell
python main.py --demo                                    # paciente ficticio de ejemplo
python main.py --patient examples/paciente_ejemplo.json  # paciente desde archivo
python main.py --demo --json                             # salida completa en JSON
```

El archivo del paciente es un objeto JSON con las 13 variables en la
codificación original de UCI (`null` o ausente = faltante); también se acepta
una lista de pacientes. La salida contiene: probabilidad calibrada, `ml_level`,
etiqueta binaria del ML (p ≥ t_low), variables usadas por el modelo, calidad de
datos, reglas disparadas (traza ordenada, con su fuente), `validacion_ml`,
acción final, hallazgos secundarios, notas (p. ej. VERIFICAR_CALIDAD_DE_DATOS),
explicación en español y aviso legal. Requiere `results/models/modelo_final.joblib`,
que genera `python run_all.py`.

| Variable | Significado y codificación |
|---|---|
| age | edad (años) |
| sex | 1 hombre, 0 mujer |
| cp | dolor torácico: 1 angina típica, 2 atípica, 3 no anginoso, 4 asintomático |
| trestbps | presión arterial sistólica en reposo (mm Hg) |
| chol | colesterol sérico (mg/dl) |
| fbs | glucemia en ayunas > 120 mg/dl (1 sí, 0 no) |
| restecg | ECG en reposo: 0 normal, 1 anomalía ST-T, 2 HVI probable o definida |
| thalach | frecuencia cardíaca máxima alcanzada |
| exang | angina inducida por ejercicio (1 sí, 0 no) |
| oldpeak | depresión del ST inducida por ejercicio (mm) |
| slope | pendiente del ST en el pico: 1 ascendente, 2 plana, 3 descendente |
| ca | vasos principales coloreados por fluoroscopia (0–3) |
| thal | 3 normal, 6 defecto fijo, 7 defecto reversible |

## Pruebas

```powershell
python -m pytest
```

Son 121 pruebas. Cubren la ausencia de fuga de datos (los parámetros
de cada fold se aprenden solo con su train), `build_pipeline` con cualquier
subconjunto y con faltantes, la reproducibilidad del AG y la determinación del
fitness con folds fijos, los umbrales t_low < t_high y la activación del
respaldo, el esquema de `rules.json`, las 5 pruebas obligatorias del motor (48
combinaciones de hechos, negación solo tras el punto fijo, traza determinista,
todos los operadores y valores crudos frente a recortados) y la integración
(`predict_case`, test congelado, `main.py`) y la interfaz (campos
obligatorios u opcionales, validación, confirmación e informe Word). Las dos
pruebas de `main.py` se omiten si antes no se ha ejecutado
`python run_all.py --fast`, y las 4 de la ventana, si no hay pantalla.

## Estructura de carpetas

```
proyecto de IA/
├── README.md, requirements.txt, pytest.ini, .gitignore
├── main.py                  # CLI: --demo / --patient archivo.json [--json] / --gui
├── interfaz.py              # abre la interfaz gráfica
├── SISTD.exe                # lanzador de la interfaz con doble clic (Windows)
├── launcher/                # código fuente, icono y script de compilación de SISTD.exe
├── run_all.py               # regenera E1–E8 sin intervención
├── config/config.yaml       # TODOS los parámetros (semillas, CV, AG, umbrales…)
├── data/raw/heart_cleveland.csv
├── scripts/download_data.py # descarga única + validación
├── knowledge/rules.json     # base de conocimiento (28 reglas, fuentes S1–S6)
├── examples/paciente_ejemplo.json
├── src/
│   ├── preprocessing.py     # carga, validación, tipado, transformadores, build_pipeline
│   ├── models.py            # modelos, CV, Wilcoxon, GridSearch, calibración, OOF
│   ├── genetic_algorithm.py # AG desde cero, fitness F1, filtro de información mutua
│   ├── expert_system.py     # motor de reglas de dos etapas + validación del esquema
│   ├── pipeline.py          # DecisionSupportSystem (fit / evaluate / predict_case)
│   ├── evaluation.py        # métricas, ECE, umbrales, bootstrap, estilo de figuras
│   ├── gui.py               # interfaz gráfica (Tkinter)
│   ├── informe.py           # campos obligatorios/opcionales, validación, informe Word
│   ├── experimentos.py      # E1–E8 (tablas y figuras)
│   └── utils.py             # configuración, semillas, logging, aviso legal
├── tests/                   # pytest (F0–F5 e interfaz)
└── results/
    ├── tables/              # *.csv y *.json de E1–E8 (+ predicciones de test congeladas)
    ├── figures/             # *.png de E1–E8
    ├── models/              # modelo_final.joblib
    └── rapido/              # salidas de --fast (no son resultados finales)
```

La carpeta opcional `notebooks/` no se incluye: todo el EDA está en E1.

## Dónde está cada resultado

| Experimento | Tablas (`results/tables/`) | Figuras (`results/figures/`) |
|---|---|---|
| E1 EDA y calidad | `e1_*` | `e1_*` |
| E2 modelos base | `e2_comparacion_modelos*`, `e2_wilcoxon_rf_vs_svm` | `e2_f1_recall_por_fold` |
| E3 hiperparámetros | `e3_cv_anidada_*`, `e3_grid_*`, `e3_modelo_elegido.json` | `e3_defecto_vs_ajustado` |
| E4 AG | `e4_coste`, `e4_historial_por_generacion`, `e4_mejor_por_semilla`, `e4_frecuencia_variables`, `e4_solucion_ag.json` | `e4_convergencia`, `e4_frecuencia_variables`, `e4_soluciones_por_semilla` |
| E5 selección | `e5_comparacion_seleccion` (CV) y `e5_comparacion_seleccion_test` | `e5_comparacion_seleccion` |
| E6 calibración | `e6_metricas_calibracion_oof`, `e6_umbrales.json`, `e6_bandas_oof_train`, `e6_calibracion_test` | `e6_calibracion`, `e6_umbrales_bandas`, `e6_calibracion_test` |
| E7 sistema integrado | `e7_tabla_test`, `e7_errores_test`, `e7_carga_test` (y `*_train_oof` como contexto) | `e7_sistema_integrado_test` |
| E8 test final | `e8_metricas_test_ic95`, `e8_matrices_confusion_test`, `e8_por_sexo_test` | `e8_*` |

## Decisiones de diseño

| # | Decisión | Motivo |
|---|----------|--------|
| 1 | Python 3.12 y versiones fijadas en `requirements.txt` (comprobadas con instaladores para Windows). | Reproducibilidad en el PC del estudiante. |
| 2 | Descarga en cascada: (a) `ucimlrepo`; (b) zip oficial de UCI; (c) copia en GitHub del archivo original `processed.cleveland.data`, aceptada **solo** si su SHA-256 es `a74b7efa387bc9d108d7d0115d831fe9b414b29ae7124f331b622b4efa0427c8` (huella idéntica en 5 repositorios independientes). Nunca Kaggle. **El CSV del proyecto se obtuvo por la vía (c)**, porque UCI no era accesible, y supera todas las validaciones. | UCI no estaba accesible desde la red del estudiante; la huella garantiza que es el archivo original sin recodificar. |
| 3 | La validación del CSV es estricta (dimensiones, columnas, distribución de `num`, faltantes solo en `ca`/`thal`, 6 filas incompletas) y detiene el proceso con un error claro. | Garantiza que se trabaja con la base Cleveland original. |
| 4 | Se añaden `src/utils.py` (configuración, semillas, logging) y `pytest.ini`, no listados en la estructura del enunciado. | Evitar duplicar código entre módulos. |
| 5 | Todos los parámetros (semillas, CV, AG, umbrales, bootstrap) están en `config/config.yaml`, con una sección `modo_rapido` para `--fast`. | Un único punto de configuración. |
| 6 | Las nominales (cp, restecg, slope, thal) se tipan como `category` con el catálogo oficial de UCI, guardado como float (3.0, 6.0, 7.0), igual que en el CSV. Un valor fuera del catálogo se convierte en faltante (NaN) y se imputa. | Evita conversiones float→int con NaN; un código inválido no debe inventar una categoría nueva. |
| 7 | `build_pipeline` usa selectores de columnas dinámicos (clase `_ColumnasPresentes`, serializable con joblib) e incluye solo los grupos presentes. | Funciona con cualquier subconjunto (AG) y con pasos previos que eliminen columnas (filtro univariado de F2). |
| 8 | **Elección del modelo:** por F1 medio en **CV anidada** (externa 5×3 = los mismos 15 folds de E2; interna 5 folds con GridSearchCV). Desempate por Recall y después alfabético. Los hiperparámetros finales salen de un GridSearchCV sobre todo el train. | Comparar modelos ya ajustados sin el sesgo optimista de evaluar la rejilla con los mismos folds con los que se eligió. |
| 9 | E2 compara los modelos con hiperparámetros por defecto; E3 con hiperparámetros ajustados. Ambos usan los mismos folds, así que el Wilcoxon es pareado. | Separar el efecto del algoritmo del efecto del ajuste. |
| 10 | El Dummy usa `strategy="stratified"` (no `most_frequent`). | `most_frequent` da F1 = 0 siempre; el estratificado es un azar informativo. |
| 11 | El EDA (E1) se calcula **solo sobre train**. Del test solo se reportan conteos de clase y de faltantes. | Regla de no mirar el test. |
| 12 | Random Forest usa `n_jobs=1` y se paraleliza a nivel de folds (`cross_validate(n_jobs=-1)`). | Evita saturar la CPU con paralelismo anidado; el resultado es idéntico. |
| 13 | Los experimentos viven en `src/experimentos.py` (módulo no listado en el enunciado) y `run_all.py` los orquesta. | Separar la lógica reutilizable (models, preprocessing) de la generación de tablas y figuras. |
| 14 | **Solución final del AG:** con folds fijos el fitness es determinista, así que el "fitness medio" de un mismo subconjunto no varía entre semillas. Se toma el mejor cromosoma de cada semilla y se **re-evalúa con la CV repetida 5×3** (folds distintos a los del AG); gana el de mayor `F1 medio − λ·n/13`. Desempate: menos variables, más semillas que lo encontraron, orden lexicográfico. | Reduce el sobreajuste a los 5 folds del AG. En la ejecución real, el cromosoma con mejor fitness en los folds del AG (0.8330, 3 semillas) quedó **segundo** al re-evaluarlo en 5×3: es evidencia directa de ese optimismo. |
| 15 | Los 5 folds fijos del fitness (`StratifiedKFold(shuffle, random_state=42)`) coinciden con los de la CV interna del GridSearch de E3. | Es coherente (mismo protocolo), pero hiperparámetros y subconjunto se ajustan sobre los mismos splits: otra razón por la que la CV es optimista y **la medida honesta es el test final**. |
| 16 | La caché de fitness se **comparte entre semillas** (mismo modelo, datos y folds). | Las semillas tardías reutilizan evaluaciones: 80 % de aciertos de caché en la ejecución completa. |
| 17 | Filtro univariado (`FiltroInfoMutua`): puntúa las 13 variables originales con `mutual_info_classif`, tratando como discretas las nominales, las binarias y `ca` (entero 0–3). Imputa temporalmente con mediana o moda del train del fold y va **dentro del pipeline**. | Sin fuga: se reajusta en cada fold. `ca` tiene solo 4 valores, para los que el estimador continuo (k-NN) no es adecuado. |
| 18 | Subconjuntos aleatorios: 30, del mismo tamaño k que la solución del AG, con la semilla global. Su F1 se promedia fold a fold, lo que permite un Wilcoxon pareado (orientativo). | Línea base "sin inteligencia" del mismo tamaño. |
| 19 | `--fast` escribe en `results/rapido/` y nunca sobrescribe los resultados finales. | Probar sin perder los resultados del modo completo. |
| 20 | **Probabilidades OOF por CV anidada:** `cross_val_predict` entrena el `CalibratedClassifierCV` completo (pipeline + Platt con cv=5 interno) en 4/5 del train y predice el 1/5 restante. Los hiperparámetros de la Etapa C son los del GridSearch sobre todo el train (no se re-buscan dentro de cada fold). | Ninguna probabilidad OOF viene de un modelo que haya visto ese caso. Limitación: los hiperparámetros sí vieron todo el train (efecto pequeño con una rejilla de 9 combinaciones). |
| 21 | `CalibratedClassifierCV(estimator=pipeline, method="sigmoid", cv=StratifiedKFold(5), ensemble=True)`; firma verificada en scikit-learn 1.9.1 (sin `cv="prefit"`). `ensemble=True` se fija explícitamente (en esta versión el valor por defecto es `"auto"`). | Comportamiento estable entre versiones: se promedian los 5 pares modelo + sigmoide. |
| 22 | **Soporte mínimo para t_high:** solo se aceptan umbrales que dejan al menos 10 casos predichos positivos (`umbrales.min_positivos_t_high`). | Con la definición literal, un único caso con probabilidad máxima da precisión 1.0 aunque el modelo no tenga señal. En los datos reales no cambia nada: en t_high hay 101 casos. |
| 23 | Sigmoide frente a isotónica (OOF, solo informativo): la isotónica obtiene un Brier algo menor (0.118 frente a 0.122) y ECE 0.073 frente a 0.084, pero un log-loss claramente peor (0.476 frente a 0.392), señal de probabilidades escalonadas y extremas. Se mantiene la sigmoide, como pide el enunciado. | Con ~48 casos por fold de calibración, la isotónica es inestable. Las diferencias de Brier y ECE son pequeñas frente al ruido de 242 casos en 10 bins. |
| 24 | Los umbrales y las métricas OOF se guardan en `results/tables/e6_umbrales.json`; el modelo final, con sus variables, hiperparámetros y umbrales, en `results/models/modelo_final.joblib`. | Un solo artefacto contiene todo lo necesario para inferir offline. |
| 25 | Las reglas de derivación (D01–D19), cuya prioridad no fija el enunciado, tienen prioridad 50. | En la etapa 1 la prioridad solo ordena la traza: el punto fijo es el mismo en cualquier orden porque las reglas son monótonas. |
| 26 | D15 (edad como factor de riesgo) cita la fuente **S2** (NCEP ATP III), con estado `por_verificar`. | El enunciado sugiere ATP III, pero el esquema exige un código S#; queda pendiente confirmar la referencia exacta. |
| 27 | La red de seguridad C99 (sin condiciones) solo se evalúa si **ninguna** otra conclusión se dispara. | Así "solo gana si ninguna otra se disparó" y no aparece como hallazgo secundario vacío en todos los casos. |
| 28 | Una condición sobre un hecho ausente o faltante es **falsa** con cualquier operador, incluido `ne`. Los booleanos no se mezclan con números (`True` ≠ 1); la comparación numérica es por valor (3.0 == 3) y el orden (`lt`, `gte`…) solo entre números. | Comportamiento conservador y predecible. Consecuencia: si faltan `ca` o `thal`, `imaging_signal` queda en false y C06 podría CONFIRMAR riesgo bajo; en ese caso se añade siempre la nota VERIFICAR_CALIDAD_DE_DATOS. |
| 29 | Etapa 1 = ciclo reconocer-actuar: en cada iteración se dispara **una** regla (la ganadora del conjunto conflicto) hasta que no quede ninguna aplicable (tope: 100). | Es la forma clásica del encadenamiento hacia adelante y hace la traza explícita y determinista. |
| 30 | Los hechos booleanos que inician en false son los que alguna regla puede asertar (`dato_atipico`, `dato_imputado`, `rf_*`, `stress_positive`, `imaging_signal`). El validador **rechaza** el archivo si una regla de etapa 1 usa `ne`, compara con `false` o aserta `false`. | La monotonía de la etapa 1 se garantiza por construcción, no por convención. |
| 31 | `imputed_count` cuenta las variables faltantes o inválidas **entre las 13 crudas** (no solo las que usa el modelo). La salida distingue además cuáles de ellas imputa el modelo. | Un dato que falta resta fiabilidad tanto al ML como a las reglas. |
| 32 | `DecisionSupportSystem.fit` reutiliza el código de E3 (Etapa A), E4 (Etapa B) y E6 (Etapa C). | Una sola implementación de cada etapa: lo que se reporta es exactamente lo que se entrena. |
| 33 | **Test congelado:** `evaluate()` es el único punto del proyecto que predice el test. Lo hace una vez para el sistema final, los dos modelos base (RF y SVM, 13 variables, umbral 0.5) y las variantes de E5, y lo guarda en `results/tables/predicciones_test_congeladas.csv` (más `predicciones_test_aleatorios_e5.csv`). E7 y E8 **solo leen esos archivos**; una prueba verifica que no vuelven a llamar al modelo. | Regla de evaluación única del test. |
| 34 | "Marcado para revisión" = `validacion_ml` CUESTIONADA o NO_CONCLUYENTE. | Son las dos salidas que piden intervención humana; CONFIRMADA no la pide. |
| 35 | El sistema final se reporta con su etiqueta real (p ≥ t_low) y también con p ≥ 0.5. | El umbral t_low prioriza el Recall (y baja la precisión); el de 0.5 permite comparar con E2–E5. |
| 36 | El bootstrap (1000 remuestreos) usa la **misma** matriz de índices para todos los modelos. En el análisis por sexo se remuestrea dentro de cada subgrupo. | Intervalos comparables entre modelos; el análisis por sexo es exploratorio (20 mujeres y 41 hombres en test). |
| 37 | El paciente de `--demo` es **ficticio** (no pertenece al dataset); hay otro ejemplo, con un faltante, en `examples/paciente_ejemplo.json`. | Demostrar el sistema sin mostrar casos del test. |
| 38 | Estilo: PEP 8 con longitud máxima de línea **99** (el máximo que PEP 8 admite por acuerdo del equipo), aplicado con `black --line-length 99` y verificado con `pycodestyle --max-line-length=99` sin avisos. | Con 79 caracteres, los nombres descriptivos en español obligaban a partir casi todas las líneas. `black` garantiza que el reformateo no cambia el significado del código. |
| 39 | No se incluye la carpeta opcional `notebooks/`. | El EDA completo está en E1 y es reproducible con `run_all.py`. |
| 40 | **Interfaz gráfica con Tkinter** (`src/gui.py`) y el informe con `python-docx` (`src/informe.py`, única dependencia nueva). La lógica (campos, validación, textos y Word) está separada de la ventana. | Tkinter viene con Python para Windows y funciona offline. La separación permite probar la lógica sin pantalla. |
| 41 | **Campos obligatorios** = variables del modelo (elegidas por el AG) + edad; el resto, opcionales. | Sin las variables del modelo habría que imputar lo más informativo. La edad la necesitan las reglas D14 y D15. |
| 42 | Validación del formulario: rangos físicos amplios (p. ej. presión 40–300) en lugar de los del dataset. | Un valor raro pero posible no se bloquea: lo analiza el sistema y la regla V01 lo marca como atípico (VERIFICAR_CALIDAD_DE_DATOS). |
| 43 | Antes de analizar se pide **confirmación** mostrando el resumen de los datos introducidos. | Requisito del usuario; evita analizar datos mal escritos. |
| 44 | `main.py` y `run_all.py` fuerzan la salida en UTF-8. | En Windows, al redirigir la salida (`> archivo.txt`) Python usa cp1252 y los acentos se estropean. |
| 45 | La interfaz y el informe Word muestran **solo información clínica**: los hallazgos se redactan con los valores del paciente (p. ej. "Colesterol total de 270 mg/dl: alto"), sin bandas de probabilidad, códigos de reglas, traza ni explicaciones del procedimiento. El aviso legal aparece una vez (cabecera de la ventana e inicio del Word). Junto a cada casilla numérica se muestra su unidad de medida (años, mm Hg, mg/dl, lpm, mm), sin rangos del dataset. | Petición del usuario: un informe orientado a quien lo lee, no al funcionamiento interno. La trazabilidad técnica completa sigue en `main.py` y en las tablas de `results/`. |
| 46 | **`SISTD.exe` es un lanzador**, no un ejecutable autónomo: un programa en C de 62 KB, compilado con MinGW-w64, que abre `interfaz.py` con `.venv\Scripts\pythonw.exe` sin consola. Solo depende de DLL presentes en todo Windows (KERNEL32, USER32 y msvcrt). | Un ejecutable autónomo (PyInstaller, con Python, scikit-learn, etc. dentro) pesaría unos 300 MB y debe compilarse en Windows. El lanzador usa el mismo entorno ya instalado y comprobado. Limitación: no se pudo ejecutar en este entorno de desarrollo (Wine no funciona en él); se verificó estáticamente (cabecera PE de 64 bits, subsistema gráfico, dependencias y recursos). |

### Protocolo de métricas

- E2–E5 usan `predict()` estándar (umbral 0.5, sin calibrar). El ROC-AUC usa
  `predict_proba` (RF, LogReg, Dummy) o `decision_function` (SVC).
- El sistema final usa probabilidades **calibradas** y las bandas
  t_low / t_high, y su etiqueta binaria es p ≥ t_low (prioriza el Recall). Sus
  métricas no son directamente comparables con las de E2–E5; por eso en E8 se
  reporta también con p ≥ 0.5.
- El Wilcoxon sobre los 15 folds es **orientativo**: los folds repetidos
  comparten observaciones y no son independientes.

### Coste del algoritmo genético (medido, no estimado)

Medido en el entorno de desarrollo (2 CPU, Python 3.12) con SVM RBF:

| Concepto | Valor |
|---|---|
| Una evaluación de fitness (5 folds) | 0.15 s |
| Cota superior sin caché (30 × 31 × 10 semillas) | 23.4 min |
| Tiempo real del AG (10 semillas) | 4.1 min |
| Evaluaciones reales / consultas | 1 861 / 9 300 (80 % de aciertos de caché) |
| `run_all.py` completo (E1–E8) | 7.6 min (modo completo) y 46 s (`--fast`), medidos en un entorno limpio |

Como la proyección no superó ~30 min, se mantuvieron las **10 semillas**. El
código mide el coste antes de lanzar el AG y reduce a 5 semillas si hiciera
falta (queda registrado en `results/tables/e4_coste.csv`). En un PC más lento
los tiempos serán mayores, pero la regla se aplica automáticamente.

## Limitaciones

**Del dataset:**
- **Muestra pequeña:** 303 pacientes (242 de train y 61 de test). Los
  intervalos de confianza del test son amplios y las diferencias entre modelos
  no son concluyentes.
- **Un solo centro** (Cleveland Clinic) y **datos de 1989**: la práctica
  clínica y las poblaciones han cambiado.
- **Predominio masculino** (≈ 68 %). El análisis por sexo es solo exploratorio
  (20 mujeres en test).
- **El objetivo es la presencia angiográfica de enfermedad** (estenosis en
  coronariografía), no un evento clínico ni un riesgo a largo plazo.
- Solo hay presión **sistólica**, y `fbs` solo indica glucemia > 120 mg/dl
  (no equivale a los umbrales de 100 y 126 mg/dl de la ADA).

**Del método:**
- El **fitness del AG** se mide en CV sobre train y es optimista para el
  subconjunto elegido. Además, los folds del AG coinciden con los de la CV
  interna del GridSearch. La medida honesta es el test final.
- Los hiperparámetros de la Etapa C se eligieron con todo el train, así que
  las probabilidades OOF no son perfectamente ajenas a esa elección.
- El **ECE** es inestable con pocos casos por bin (242 en OOF y 61 en test).
- En el análisis de E2 la regresión logística (referencia) rinde igual o mejor
  que RF y SVM. El enunciado restringe la elección a RF o SVM.
- **Sistema experto:** las reglas D09–D17 están `por_verificar` y la fuente S4
  está pendiente. La regla C01 es muy permisiva, porque la edad sola activa
  `rf_any`, así que casi todo riesgo alto queda CONFIRMADO (en test, 5 sanos con
  riesgo alto fueron confirmados). Esta debilidad se discute y no se corrige,
  porque las reglas se implementaron tal cual las fija el enunciado.
- La carga de revisión es alta: el 36 % (22 de 61) de los casos de test queda marcado
  para revisión (CUESTIONADA o NO_CONCLUYENTE).
- **No es una herramienta diagnóstica:** no ha sido validada clínicamente ni
  externamente.

## Reglas pendientes de verificación

Las reglas marcadas `por_verificar` en `knowledge/rules.json` deben contrastarse
con literatura real antes de usarse fuera del ámbito académico.

| Regla | Afirmación clínica | Qué fuente buscar |
|---|---|---|
| D09 | Depresión del ST inducida por ejercicio ≥ 2.0 mm = depresión "marcada" y prueba positiva. | Guía ACC/AHA de pruebas de esfuerzo (Gibbons et al., 2002, y actualizaciones): criterios de positividad y de alto riesgo del ST. |
| D10 | Depresión del ST de 1.0–1.9 mm = "significativa" y prueba positiva. | Misma guía: umbral de ≥ 1 mm de depresión horizontal o descendente. Ojo: `oldpeak` no indica la morfología (horizontal, ascendente…). |
| D11 | Depresión del ST < 1.0 mm = no significativa. | Misma guía (criterio complementario de D10). |
| D12 | La angina inducida por el ejercicio indica una prueba de esfuerzo positiva. | Guía ACC/AHA de pruebas de esfuerzo: la angina limitante como criterio de positividad. |
| D13 | Pendiente del ST descendente en el pico + depresión ≥ 1 mm = prueba positiva. | Guía ACC/AHA de pruebas de esfuerzo; Detrano et al. (1989) para el significado de `slope` en el dataset. |
| D14 | FC máxima < 85 % de la estimada por edad (220 − edad) = respuesta cronotrópica reducida. | Guía ACC/AHA de pruebas de esfuerzo (insuficiencia cronotrópica y prueba submáxima); validez de la fórmula 220 − edad. |
| D15 | Edad como factor de riesgo: hombre ≥ 45 años o mujer ≥ 55 años. | NCEP ATP III (Circulation 2002;106:3143), tabla de factores de riesgo mayores. |
| D16 | ≥ 1 vaso principal coloreado por fluoroscopia es una señal de enfermedad en imagen. | Detrano et al. (1989) y la documentación de UCI: qué mide exactamente `ca` y su relación con la estenosis. |
| D17 | Un defecto fijo o reversible en la gammagrafía con talio es una señal en imagen. | Guías de imagen de perfusión miocárdica (ASNC / ACC-AHA); Detrano et al. (1989). |

**Fuente S4 pendiente:** el estudiante debe localizar y citar la referencia
exacta de la guía ACC/AHA de pruebas de esfuerzo.

## Cita del dataset

Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989). *Heart Disease*
[Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X.
Licencia CC BY 4.0.

Referencia de las variables: Detrano, R. et al. (1989). International
application of a new probability algorithm for the diagnosis of coronary artery
disease. *American Journal of Cardiology*, 64(5), 304–310.
