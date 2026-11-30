# BankFlow

### Machine Learning para priorizar contactos de campañas bancarias

Aplicación que convierte perfiles de clientes en un ranking de contactos, permite ajustar la capacidad de llamadas y exporta la selección. Integra un experimento temporal reproducible, un modelo persistido, una API con validación de datos y una interfaz web que consume el servicio.

`Python` · `scikit-learn` · `FastAPI` · `Pydantic` · `Optuna` · `pandas` · `JavaScript` · `pytest`

![BankFlow: carga de clientes, capacidad de llamadas, ranking y exportación](assets/bankflow-demo.png)

[Probar localmente](#inicio-rápido) · [Resultados](#resultados-y-conclusión) · [Arquitectura](#arquitectura) · [API](#api) · [Evidencia técnica](#evidencia-técnica)

## El problema

Si un equipo comercial solo puede llamar al 20 % de su lista, ¿a quién contacta primero? BankFlow estudia si el perfil y el historial anterior del cliente permiten concentrar más suscriptores de depósitos a plazo dentro de esa capacidad.

La unidad de análisis es un contacto registrado de campaña. El servicio utiliza **diez entradas disponibles antes de decidir la llamada**. Excluye la duración de la llamada y otras variables del último contacto para evitar utilizar información posterior a la decisión.

El proyecto recorre el proceso completo: análisis exploratorio, preparación, comparación de modelos, optimización, evaluación temporal, interpretación, persistencia e inferencia desde una aplicación.

## Qué se puede explorar

| Componente | Implementación |
|---|---|
| Campañas | Carga de CSV, ranking, selección por capacidad, búsqueda, paginación y descarga de seleccionados |
| Consulta individual | Score histórico, perfil demográfico y explicación por sustitución de entradas |
| Evaluación | Métricas, referencias simples, errores y límites del experimento |
| Segmentación | K-Means sobre variables demográficas, con asignación de nuevos registros |
| Calidad de entrada | Validación de tipos, rangos, historial, identificadores y categorías nuevas |
| Monitoreo | Comparación descriptiva de distribuciones mediante PSI |

**Alcance actual:** demostración local funcional con datos históricos. No se ha desplegado una demo pública ni se ha validado su uso en una campaña comercial nueva.

## Inicio rápido

El repositorio incluye el modelo entrenado y los datos de demostración: **no necesitas reentrenar para probar la app**. Backend e interfaz se sirven desde el mismo proceso; no requieren Node, claves de API ni servicios externos.

Entorno comprobado: **Python 3.14.6, macOS ARM64**. Las versiones están fijadas en [requirements.txt](requirements.txt); [requirements.lock.txt](requirements.lock.txt) registra el entorno completo.

Clona el repositorio y prepara el entorno:

```bash
git clone https://github.com/Piers18/bankflow.git
cd bankflow
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn bankflow.api:app --host 127.0.0.1 --port 8000
```

Abre **[http://127.0.0.1:8000](http://127.0.0.1:8000)**.

- **Contrato interactivo:** [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).
- **Salud del servicio:** [http://127.0.0.1:8000/api/health](http://127.0.0.1:8000/api/health).
- **Detener:** `Ctrl+C`. Si el puerto está ocupado, usa `--port 8001` y abre esa URL.

<details>
<summary>Windows, uv y entorno ya instalado</summary>

En Windows con Python 3.14 instalado:

```powershell
py -3.14 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m uvicorn bankflow.api:app --host 127.0.0.1 --port 8000
```

Alternativa con uv en macOS/Linux:

```bash
uv venv --python 3.14
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m uvicorn bankflow.api:app --host 127.0.0.1 --port 8000
```

Si ya tienes el entorno preparado en macOS/Linux, basta el último comando. En macOS también puedes ejecutar `iniciar.command`. Windows y Linux se ofrecen como instrucciones de instalación; su ejecución no fue verificada en este equipo.

</details>

### Recorrido de dos minutos

1. Pulsa **Explorar con datos de ejemplo**: se procesan 160 contactos históricos con identificadores artificiales.
2. Mantén capacidad **20 %** y observa **32 seleccionados**. Cambia a **30 %** y pulsa **Generar priorización**: obtendrás **48**.
3. Busca un contacto, abre su perfil y revisa la explicación local.
4. Activa **Solo seleccionados** y descarga el CSV.
5. Revisa **Evaluación**, **Segmentos** y **Modelo y alcance** para contrastar el ranking con su evidencia.

La interfaz utiliza inferencia real del artefacto incluido. Después de instalar las dependencias, la demo puede ejecutarse sin conexión a Internet.

## Resultados y conclusión

Evaluación sobre **6 177 registros** del último bloque temporal, con prevalencia de suscripción de **38.4 %**. Los resultados completos están en [reports/results.json](reports/results.json).

| Alternativa | Average Precision | ROC-AUC | Captación al contactar al 20 % |
|---|---:|---:|---:|
| Probabilidad constante | 0.384 | 0.500 | 20.0 % |
| Regla de éxito en campaña previa | 0.494 | 0.626 | **35.3 %** |
| Regresión logística con spline | **0.521** | **0.635** | 31.3 % |

La captación mide qué proporción de todos los suscriptores observados aparece dentro del 20 % mejor puntuado; no es la tasa de conversión de los contactos seleccionados.

**El modelo mejora AP y ROC-AUC, pero la regla simple recupera más suscriptores con el mismo presupuesto de llamadas.** Tampoco se alcanza la meta inicial de captación de 40 %. Esta diferencia entre calidad global del ranking y utilidad a capacidad fija es una de las conclusiones del proyecto.

![Captación acumulada del modelo frente a selección aleatoria en la prueba temporal](reports/figures/gain.png)

### Cómo se evaluó

Se conservó el orden cronológico publicado por UCI. Tras eliminar 12 duplicados exactos quedaron 41 176 registros, distribuidos antes de modelar:

| Bloque | Índices Python, fin excluido | Uso |
|---|---|---|
| Entrenamiento, 70 % | `[0, 28823)` | Preparación, candidatos, tres ventanas expansivas y 18 ensayos Optuna |
| Calibración, 7.5 % | `[28823, 31911)` | Ajuste sigmoide del score |
| Validación de política, 7.5 % | `[31911, 34999)` | Umbral por F1, errores e interpretación |
| Prueba retrospectiva, 15 % | `[34999, 41176)` | Evaluación final y comparación con referencias |

Se compararon logística lineal, logística con spline de edad, Random Forest e HistGradientBoosting. La selección utiliza la media de AP/prevalencia en las ventanas de desarrollo. Los parámetros, métricas por fold, tiempos, versiones y hash de datos se registran en SQLite, JSON y CSV.

El pipeline ajusta imputación, escalamiento, spline y codificación dentro de cada entrenamiento. PCA sobre el bloque macroeconómico se evalúa como ablación; no forma parte del modelo del servicio. El segmentador K-Means usa variables demográficas y su resultado tampoco entra como predictor del clasificador.

### Límites que afectan la interpretación

- **Evaluación retrospectiva:** el histórico completo ya se exploró durante el trabajo parcial; el bloque final no equivale a una campaña externa inédita.
- **Probabilidades inestables:** en la validación posterior, la calibración empeora el Brier de 0.0659 a 0.0705. Los scores absolutos deben interpretarse con esa limitación.
- **Contexto acotado:** un banco portugués, datos de 2008–2010, sin identificador permanente de cliente ni fecha completa. No se garantiza independencia por persona.
- **Sin evidencia causal o económica:** no se mide el efecto de llamar, rentabilidad ni transferencia al contexto actual. Las explicaciones y los perfiles no constituyen una auditoría completa de equidad.

Los [metadatos del modelo](models/metadata.json) y los [resultados del experimento](reports/results.json) permiten revisar la configuración, el entorno y la evidencia detrás de estas conclusiones.

## Arquitectura

```mermaid
flowchart LR
    D[Datos UCI] --> T[Entrenamiento temporal y Optuna]
    T --> M[Pipeline y artefactos Joblib]
    U[Usuario y CSV] --> F[Frontend HTML CSS JavaScript]
    F --> A[FastAPI y validación Pydantic]
    M --> A
    A --> R[Scores segmentos y explicaciones]
    R --> F
    F --> C[Selección por capacidad y exportación CSV]
```

La API carga el pipeline, el calibrador y el segmentador desde un artefacto local. El frontend utiliza `fetch` y rutas relativas; la app se sirve con Uvicorn en una sola URL. Los transformadores viven en un módulo importable para que entrenamiento y servicio compartan la preparación.

Los lotes se procesan en memoria. El registro operativo guarda tamaño del lote, cantidad seleccionada y versión del modelo, sin persistir los perfiles de clientes. El servicio es local y no incorpora autenticación ni infraestructura de producción. El Dockerfile está incluido como alternativa de empaquetado; su construcción no se verificó en este equipo.

## Decisiones de diseño

| Decisión | Alternativa considerada | Motivo |
|---|---|---|
| Validación temporal con ventanas expansivas | División aleatoria | Aproximar el uso de registros pasados para puntuar campañas posteriores |
| Pipeline persistido de scikit-learn | Preparación manual en la API | Compartir transformaciones aprendidas entre entrenamiento e inferencia |
| Logística con spline de edad | Logística lineal, Random Forest e HGB | Selección por AP/prevalencia en ventanas de desarrollo |
| Optuna y bitácora SQLite/JSON/CSV | GridSearch y servidor MLflow | Registrar 18 ensayos y sus métricas sin un servicio adicional |
| K-Means demográfico | DBSCAN y clustering jerárquico | Asignar registros nuevos mediante `predict` y revisar perfiles simples |
| PCA como ablación de macroeconomía | Incorporarlo al servicio | Evaluar redundancia sin asumir que más componentes mejoran la extrapolación |
| Permutación y sustitución por referencia | SHAP | Compatibilidad con el pipeline y límites explícitos de la explicación |
| FastAPI y frontend HTML/CSS/JavaScript | Flask o Streamlit | Contrato validado, consumo explícito de la API y un único proceso local |

El trabajo parcial utiliza una división aleatoria y selecciona HGB; el trabajo final cambia el protocolo, reduce las entradas a diez campos previos al contacto y selecciona la logística. La captación de 67.4 % del parcial y la de 31.3 % del final corresponden a protocolos distintos y no representan una comparación directa de mejora o deterioro.

## API

| Método | Endpoint | Función |
|---|---|---|
| `GET` | `/api/health` | Estado del servicio y del artefacto |
| `GET` | `/api/model` | Contrato, categorías, métricas y límites |
| `GET` | `/api/evaluation` | Evidencia experimental |
| `POST` | `/api/predict` | Inferencia individual y explicación local |
| `POST` | `/api/rank` | Ranking JSON: `clients` y `capacity_percent` |
| `POST` | `/api/rank-csv` | Ranking CSV: multipart `file` y `capacity_percent` |
| `POST` | `/api/monitor` | Cambios descriptivos de entradas mediante PSI |
| `GET` | `/api/examples/demo` | Contactos de demostración |
| `GET` | `/api/examples/template` | Plantilla CSV |

Ejemplo de consulta individual, con el servicio iniciado:

```bash
curl -X POST http://127.0.0.1:8000/api/predict \
  -H 'Content-Type: application/json' \
  -d '{
    "client_id": "DEMO-001",
    "age": 37,
    "job": "blue-collar",
    "marital": "single",
    "education": "professional.course",
    "default": "no",
    "housing": "yes",
    "loan": "no",
    "pdays": 999,
    "previous": 0,
    "poutcome": "nonexistent"
  }'
```

La respuesta incluye `probability`, `segment`, `explanation`, `model_version` y advertencias. La explicación sustituye una entrada por una referencia aprendida en entrenamiento; no es SHAP ni una explicación causal.

<details>
<summary>Contrato CSV y reglas de selección</summary>

CSV UTF-8, separado por coma o punto y coma, de 1 a 5 000 registros y hasta 5 MB. Cabeceras obligatorias:

```text
age,job,marital,education,default,housing,loan,pdays,previous,poutcome
```

- `client_id` es opcional, único por lote y de hasta 80 caracteres. Si falta, se genera por posición.
- `age`: 17–100 o faltante. `previous`: entero 0–100 o faltante. `pdays`: entero 0–999 o faltante.
- `pdays=999` es un centinela: se transforma en indicador de contacto reciente.
- `previous=0` no admite `poutcome=success/failure` ni un `pdays` distinto de 999. `previous>0` junto con `pdays=999` sí existe en el histórico y se admite.
- Las categorías se normalizan. Los faltantes se convierten en `unknown`; las categorías nuevas se aceptan con advertencia y se codifican sin indicador propio.
- El JSON rechaza campos ajenos al contrato. Las columnas CSV adicionales, incluidas `y` y `duration`, se ignoran con aviso y nunca entran al modelo.

La app selecciona `ceil(n × capacidad / 100)` contactos. Los empates conservan el orden de carga. La evaluación experimental utiliza desempate aleatorio reproducible, independiente de las etiquetas. El umbral F1 de 0.16056 se conserva para diagnóstico; no determina los seleccionados de la campaña.

Archivos disponibles: [plantilla](data/examples/plantilla_clientes.csv) y [demostración](data/examples/clientes_demo.csv).

</details>

## Evidencia técnica

| Verificación | Resultado registrado |
|---|---|
| Pruebas automatizadas | **20 aprobadas**: contrato, inferencia, datos inválidos, capacidad, CSV, fuga de información y monitoreo |
| Persistencia | 20 predicciones comparadas tras recargar el artefacto; diferencia máxima aproximada `8.33e-17`, tolerancia absoluta `1e-12` |
| Notebook final | 32 celdas, 12 de código ejecutadas y cero salidas de error |
| Navegador | Demo de 160 contactos, cambios de capacidad, consulta individual, exportación y navegación |
| Interfaz adaptable | Verificada en escritorio de 1440 × 1050 y móvil de 390 × 844 |

Consulta las [pruebas](tests/test_api.py), el [notebook ejecutado](notebooks/02_tf1_proyecto_integrador.ipynb) y los [resultados completos](reports/results.json). La verificación registrada corresponde a ejecución local; no incluye hosting público ni pruebas de Docker.

### Reproducir y comprobar

Con el entorno activado, desde la raíz del proyecto:

```bash
python -m pytest -q
```

Para reconstruir el experimento y ejecutar el notebook:

```bash
python -m scripts.train --trials 18
python -m scripts.build_notebook
```

El entrenamiento reemplaza los artefactos y resultados guardados. Conserva una copia si deseas comparar corridas y reinicia la API después de reentrenar. El CSV original permanece intacto.

El repositorio contiene la aplicación, los datos públicos, el modelo, el experimento y las pruebas. Los informes y materiales de la entrega académica se conservan por separado y no son necesarios para ejecutar estos comandos.

## Estructura del repositorio

```text
bankflow/       Preparación, entrenamiento e inferencia; servicio FastAPI
frontend/       Interfaz HTML, CSS y JavaScript
scripts/        Entrenamiento y generación del notebook ejecutado
tests/          Pruebas de API, datos y protocolo
data/           Datos originales y ejemplos de entrada
models/         Modelo persistido y metadatos
notebooks/      Trabajo parcial y notebook final ejecutado
reports/        Resultados, ensayos, predicciones, errores y figuras
assets/         Captura de la aplicación para el README
```

## Datos y autoría

Datos: Moro, S., Rita, P., & Cortez, P. (2014). *Bank Marketing* [Conjunto de datos]. UCI Machine Learning Repository. [DOI: 10.24432/C5K306](https://doi.org/10.24432/C5K306). Versión utilizada: `bank-additional-full.csv`, **41 188 filas × 21 columnas**, bajo licencia **CC BY 4.0**. La atribución de los datos no implica una licencia para el código del repositorio.

Proyecto desarrollado por **Piero Antonio Aguilar Anticona** y **Humberto Chumbiauca Camac** en el curso Data Mining Tools CC209 de la Universidad Peruana de Ciencias Aplicadas. Docente: Carlos Fernando Montoya Cubas.

Se utilizó IA generativa como apoyo significativo en implementación, pruebas, interfaz y documentación. La comprensión, revisión y sustentación de procedimientos y resultados corresponde a los integrantes.
