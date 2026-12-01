# SISTD – Apoyo a la decisión para el riesgo de enfermedad cardíaca

Sistema Inteligente de Soporte a la Toma de Decisiones (SISTD) que estima el
riesgo de enfermedad cardíaca con la base **Cleveland** de UCI Heart Disease.

## Descripción

El sistema integra tres módulos que dependen unos de otros:

| Módulo | Qué hace | Código |
|---|---|---|
| **1. Núcleo predictivo (ML)** | Pipeline de scikit-learn con imputación, recorte de atípicos por IQR, one-hot y escalado. Compara Random Forest y SVM (más Dummy y regresión logística como referencias) con validación cruzada estratificada 5×3, ajusta hiperparámetros con GridSearchCV y calibra la probabilidad (sigmoide). | `src/preprocessing.py`, `src/models.py` |
| **2. Conocimiento (sistema experto)** | Motor de reglas de producción con encadenamiento hacia adelante, escrito desde cero. Base de conocimiento en `knowledge/rules.json`. Valida o filtra la predicción del ML y propone una acción final. | `src/expert_system.py` |
| **3. Búsqueda y optimización (AG)** | Algoritmo genético desde cero (numpy) para seleccionar variables; fitness = F1 en CV − λ·(nº de variables / 13). | `src/genetic_algorithm.py` |

Los módulos se conectan en `src/pipeline.py` (clase `DecisionSupportSystem`):

```
Entrenamiento (solo con train):
  Etapa A  ML con las 13 variables -> modelo elegido + hiperparámetros
  Etapa B  AG con ese modelo -> subconjunto de variables
  Etapa C  re-ajuste con el subconjunto + calibración + umbrales t_low / t_high
  Etapa D  carga de la base de conocimiento (no se entrena)

Inferencia (predict_case):
  paciente (13 variables, admite faltantes)
    -> ML con las variables del AG -> probabilidad calibrada -> nivel (bajo / incierto / alto)
    -> sistema experto con los valores originales de las 13 variables + nivel
       -> validación del ML, acción final, traza y explicación
```

## Requisitos y dependencias

- Windows, Linux o macOS con **Python 3.12**.
- Internet **solo una vez**, para instalar dependencias (y, si hiciera falta,
  descargar el dataset). Después, el sistema funciona **100 % offline**.
- Dependencias (versiones fijadas en `requirements.txt`):

| Paquete | Versión | Uso |
|---|---|---|
| numpy | 2.5.5 | cálculo numérico y algoritmo genético |
| pandas | 3.1.1 | manejo de datos |
| scipy | 1.18.1 | prueba de Wilcoxon |
| scikit-learn | 1.9.1 | pipeline, modelos, validación cruzada y calibración |
| matplotlib | 3.11.2 | figuras |
| joblib | 1.6.0 | guardar y cargar el modelo |
| PyYAML | 6.0.4 | lectura de `config/config.yaml` |
| jsonschema | 4.26.0 | validación de `knowledge/rules.json` |
| pytest | 9.2.0 | pruebas |
| python-docx | 1.2.0 | informe en Word de la interfaz gráfica |
| lxml | 6.2.1 | dependencia de python-docx |
| ucimlrepo | 0.0.7 | solo para la descarga inicial del dataset |

La interfaz gráfica usa **Tkinter**, que viene incluido con Python para Windows.

## Instalación (entorno virtual)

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

## Datos

El CSV ya viene incluido en `data/raw/heart_cleveland.csv` (303 filas × 14
columnas). Solo hace falta descargarlo de nuevo si se borra:

```powershell
python scripts/download_data.py           # descarga si no existe y valida
python scripts/download_data.py --force   # fuerza la descarga
```

El script prueba, en orden, `ucimlrepo`, el zip oficial de UCI y una copia en
GitHub del archivo original (esta última solo se acepta si su huella SHA-256
coincide). Después valida el archivo (dimensiones, distribución de la variable
objetivo y faltantes solo en `ca` y `thal`) y se detiene con un error claro si
algo no coincide.

## Ejecutar todo

```powershell
python run_all.py          # modo completo: resultados finales en results/ (~8 min)
python run_all.py --fast   # modo rápido: solo para pruebas, en results/rapido/ (~1 min)
```

`run_all.py` regenera todas las tablas y figuras sin intervención, en este
orden:

1. **E1** análisis exploratorio y calidad de datos (solo train) y **E2** comparación de modelos base.
2. `DecisionSupportSystem.fit`: Etapa A (**E3**, hiperparámetros y elección del
   modelo), Etapa B (**E4**, algoritmo genético), Etapa C (**E6**, calibración y umbrales) y Etapa D.
3. **E5**: AG frente a todas las variables, filtro univariado y subconjuntos aleatorios (CV en train).
4. `DecisionSupportSystem.evaluate`: único punto que usa el conjunto de test, que se predice una sola vez y se guarda.
5. **E7** (sistema integrado) y **E8** (intervalos por bootstrap, curvas y análisis por sexo), calculados solo a partir de las predicciones guardadas.

El modo `--fast` nunca sobrescribe los resultados del modo completo.

## Interfaz gráfica

Requiere haber ejecutado antes `python run_all.py` (genera
`results/models/modelo_final.joblib`).

**Con doble clic en `SISTD.exe`** (en la carpeta del proyecto), o desde PowerShell:

```powershell
python interfaz.py        # o bien: python main.py --gui
```

`SISTD.exe` es un lanzador que abre la interfaz con el entorno virtual del
proyecto (`.venv\Scripts\pythonw.exe interfaz.py`) sin mostrar la ventana de
consola. Para usarlo:

- Debe estar dentro de la carpeta del proyecto (junto a `interfaz.py`) y el
  entorno virtual `.venv` debe existir con las dependencias instaladas.
- Si Python termina con un error, lo avisa y guarda el detalle en
  `results\logs\error_interfaz.log`.
- Al ser un programa sin firma digital, la primera vez Windows puede mostrar
  «Windows protegió su PC»: pulsa *Más información* → *Ejecutar de todas formas*.
- El código fuente está en `launcher/` y se recompila con
  `launcher/construir_launcher.sh` (MinGW-w64).

Uso de la ventana:

1. Rellena los campos (o pulsa **Cargar ejemplo**). Los campos marcados como
   **● Obligatorio** deben completarse; los **○ Opcional** pueden dejarse
   vacíos. Los decimales admiten coma o punto.
2. Pulsa **Analizar**. Si falta un obligatorio o hay un valor no válido, el
   campo se marca en rojo y se explica el error.
3. Confirma el envío de los datos en el cuadro que muestra el resumen.
4. El análisis aparece a la derecha: nivel de riesgo (BAJO / INCIERTO / ALTO),
   probabilidad, concordancia con los hallazgos clínicos, recomendación,
   hallazgos clínicos y calidad de los datos.
5. **Generar informe Word** guarda `Analisis_SISTD_AAAAMMDD_HHMMSS.docx` en la
   carpeta indicada en `config/config.yaml` (clave `informes.carpeta_word`).
   Si esa carpeta no existe en el equipo, pregunta dónde guardarlo. En Windows
   ofrece abrir el documento al terminar.

Los campos obligatorios se calculan a partir del modelo guardado: son las
variables que usa el modelo más la edad. Si se reentrena y cambian las
variables, la interfaz se adapta sola.

## Uso desde la línea de comandos

```powershell
python main.py --demo                                    # paciente ficticio de ejemplo
python main.py --patient examples/paciente_ejemplo.json  # paciente desde archivo
python main.py --demo --json                             # salida completa en JSON
```

El archivo del paciente es un objeto JSON con las 13 variables en la
codificación original de UCI (`null` o ausente = faltante); también se acepta
una lista de pacientes. La salida contiene: probabilidad calibrada, nivel,
etiqueta binaria, variables usadas por el modelo, calidad de datos, reglas
disparadas (traza ordenada), validación del ML, acción final, hallazgos
secundarios, notas, explicación en español y aviso legal.

| Variable | Significado y codificación |
|---|---|
| age | edad (años) |
| sex | 1 hombre, 0 mujer |
| cp | dolor torácico: 1 angina típica, 2 atípica, 3 no anginoso, 4 asintomático |
| trestbps | presión arterial sistólica en reposo (mm Hg) |
| chol | colesterol sérico (mg/dl) |
| fbs | glucemia en ayunas > 120 mg/dl (1 sí, 0 no) |
| restecg | ECG en reposo: 0 normal, 1 anomalía ST-T, 2 hipertrofia ventricular probable o definida |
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

Cubren la ausencia de fuga de datos, `build_pipeline` con cualquier subconjunto
y con faltantes, la reproducibilidad del algoritmo genético, los umbrales de
probabilidad, el esquema de `rules.json`, el motor del sistema experto, la
integración (`predict_case`, test congelado, `main.py`) y la interfaz. Las
pruebas de `main.py` se omiten si antes no se ha ejecutado
`python run_all.py --fast`, y las de la ventana, si no hay pantalla.

## Configuración

Todos los parámetros (semillas, validación cruzada, algoritmo genético,
umbrales, bootstrap, carpeta del informe Word) están en `config/config.yaml`.
La sección `modo_rapido` define las sobrescrituras de `--fast`.

## Estructura de carpetas

```
proyecto de IA/
├── README.md, requirements.txt, pytest.ini, .gitignore
├── main.py                  # CLI: --demo / --patient archivo.json [--json] / --gui
├── interfaz.py              # abre la interfaz gráfica
├── SISTD.exe                # lanzador de la interfaz con doble clic (Windows)
├── launcher/                # código fuente, icono y script de compilación de SISTD.exe
├── run_all.py               # regenera E1–E8 sin intervención
├── config/config.yaml       # parámetros del proyecto
├── data/raw/heart_cleveland.csv
├── scripts/download_data.py # descarga única + validación
├── knowledge/rules.json     # base de conocimiento del sistema experto
├── examples/paciente_ejemplo.json
├── src/
│   ├── preprocessing.py     # carga, validación, tipado, transformadores, build_pipeline
│   ├── models.py            # modelos, CV, Wilcoxon, GridSearch, calibración, OOF
│   ├── genetic_algorithm.py # algoritmo genético desde cero, filtro de información mutua
│   ├── expert_system.py     # motor de reglas de dos etapas + validación del esquema
│   ├── pipeline.py          # DecisionSupportSystem (fit / evaluate / predict_case)
│   ├── evaluation.py        # métricas, ECE, umbrales, bootstrap, estilo de figuras
│   ├── gui.py               # interfaz gráfica (Tkinter)
│   ├── informe.py           # campos del formulario, validación, informe Word
│   ├── experimentos.py      # E1–E8 (tablas y figuras)
│   └── utils.py             # configuración, semillas, logging, aviso legal
├── tests/                   # pruebas con pytest
└── results/
    ├── tables/              # *.csv y *.json de E1–E8
    ├── figures/             # *.png de E1–E8
    ├── models/              # modelo_final.joblib (se genera con run_all.py)
    └── rapido/              # salidas de --fast (no son resultados finales)
```

## Dónde está cada resultado

| Experimento | Tablas (`results/tables/`) | Figuras (`results/figures/`) |
|---|---|---|
| E1 EDA y calidad | `e1_*` | `e1_*` |
| E2 modelos base | `e2_comparacion_modelos*`, `e2_wilcoxon_rf_vs_svm` | `e2_f1_recall_por_fold` |
| E3 hiperparámetros | `e3_cv_anidada_*`, `e3_grid_*`, `e3_modelo_elegido.json` | `e3_defecto_vs_ajustado` |
| E4 algoritmo genético | `e4_coste`, `e4_historial_por_generacion`, `e4_mejor_por_semilla`, `e4_frecuencia_variables`, `e4_solucion_ag.json` | `e4_convergencia`, `e4_frecuencia_variables`, `e4_soluciones_por_semilla` |
| E5 selección de variables | `e5_comparacion_seleccion` (CV) y `e5_comparacion_seleccion_test` | `e5_comparacion_seleccion` |
| E6 calibración | `e6_metricas_calibracion_oof`, `e6_umbrales.json`, `e6_bandas_oof_train`, `e6_calibracion_test` | `e6_calibracion`, `e6_umbrales_bandas`, `e6_calibracion_test` |
| E7 sistema integrado | `e7_tabla_test`, `e7_errores_test`, `e7_carga_test` (y `*_train_oof` como contexto) | `e7_sistema_integrado_test` |
| E8 test final | `e8_metricas_test_ic95`, `e8_matrices_confusion_test`, `e8_por_sexo_test` | `e8_*` |

## Cita del dataset

Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989). *Heart Disease*
[Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X.
Licencia CC BY 4.0.