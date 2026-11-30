"""Construye y ejecuta el notebook de evidencia TF1 usando el artefacto entregado."""
import json
import os
from pathlib import Path
import sys

import nbformat as nbf
from nbclient import NotebookClient
from bankflow.modeling import ROOT


def build():
    cells=[]
    def md(s):cells.append(nbf.v4.new_markdown_cell(s))
    def code(s):cells.append(nbf.v4.new_code_cell(s))
    md('''# Priorización de clientes para campañas bancarias
## Trabajo Final del proyecto integrador
**UPC · CC209 · Carlos Fernando Montoya Cubas**  
Piero Antonio Aguilar Anticona · Humberto Chumbiauca Camac  
30 de noviembre de 2026

Este notebook verifica la evidencia del TF1, el pipeline persistido y la inferencia fuera del entrenamiento. El experimento completo se reproduce con `python -m scripts.train --trials 18` desde la raíz; sus resultados se leen aquí sin volver a optimizar sobre test. La aplicación se inicia con `python -m uvicorn bankflow.api:app`.

**Conclusión:** se completa una demostración técnica de API y frontend. La utilidad comercial aún no se demuestra: el modelo temporal no alcanza el objetivo inicial de captación ni supera a la regla de éxito previo en top 20 %. El histórico ya fue examinado durante TP1, por lo que esta es una evaluación retrospectiva.''')
    code('''from pathlib import Path
import sys, json, hashlib, platform
ROOT = Path.cwd() if (Path.cwd()/'bankflow').exists() else Path.cwd().parent
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import joblib
from IPython.display import display, Image, Markdown
from sklearn.metrics import confusion_matrix, adjusted_rand_score
from bankflow.modeling import FEATURES, MACRO, metrics, capture, calibrated_scores, explain_local
r = json.loads((ROOT/'reports/results.json').read_text())
a = joblib.load(ROOT/'models/bankflow.joblib')
print('Versión del modelo:', a['version'])
print('Entorno de entrenamiento:', r['environment'])
print('Python del notebook:', platform.python_version())''')
    md('''## 1 Problema y criterios de utilidad
Antes de una llamada, ordenar contactos para concentrar suscriptores probables con una capacidad limitada. Unidad: contacto registrado en una campaña; no existe ID de cliente. La etiqueta de campaña no permite medir la respuesta causal a cada llamada.

Criterios heredados: superar AP de baselines; captar al menos 40 % de suscriptores en top 20 %; usar información anterior al contacto. La evaluación temporal revisa si el resultado es defendible ante un cambio de contexto.''')
    md('''## 2 Datos y calidad
UCI Bank Marketing, `bank-additional-full.csv`, CC BY 4.0. Registros ordenados por fecha entre mayo de 2008 y noviembre de 2010; no hay fecha completa ni intervalos igualmente espaciados. [Fuente oficial](https://archive.ics.uci.edu/dataset/222/bank+marketing).

Se conserva el CSV original y se verifica su hash antes de usar los resultados.''')
    code('''path=ROOT/'data/raw/bank-additional-full.csv'
assert hashlib.sha256(path.read_bytes()).hexdigest()==r['source_sha256']
raw=pd.read_csv(path,sep=';')
df=raw.drop_duplicates().reset_index(drop=True)
y=df.y.eq('yes').astype(int)
X=df[FEATURES]
display(pd.DataFrame({'indicador':['filas originales','columnas','duplicados exactos','filas limpias','suscriptores limpios','NaN explícitos'],
                     'valor':[len(raw),len(raw.columns),raw.duplicated().sum(),len(df),int(y.sum()),int(raw.isna().sum().sum())]}))
display(raw.dtypes.to_frame('tipo'))
display(pd.DataFrame({'unknown':raw.eq('unknown').sum(),'porcentaje':100*raw.eq('unknown').mean()}).query('unknown > 0'))
print('pdays=999 con previous>0:',int(((raw.pdays==999)&(raw.previous>0)).sum()))
assert len(df)==r['n_clean']''')
    md('''**Evidencia:** no hay NaN explícitos, pero sí valores `unknown`, un centinela de historial y 12 filas idénticas. Se eliminan estas coincidencias exactas como decisión de depuración; sin ID no se puede demostrar si cada coincidencia era un error de carga o una repetición real. `pdays=999` no se trata como 999 días reales. Mantener `unknown` evita imponer una categoría mayoritaria sin sustento.''')
    md('''## 3 EDA de desarrollo
El TP1 exploró el conjunto completo; este análisis de desarrollo utiliza el primer 70 %. Se describen asociaciones, sin inferir causas.''')
    code('''train_end=r['splits']['train'][1]
development=df.iloc[:train_end].assign(target=y.iloc[:train_end].values)
display(development.groupby('poutcome').target.agg(['size','mean']))
display(development.groupby(pd.cut(development.age,[16,25,40,60,100]),observed=True).target.agg(['size','mean']))
display(development[['age','campaign','previous']].describe().T)
display(development[MACRO].corr(method='spearman').round(2))
display(Image(filename=str(ROOT/'reports/figures/prevalence.png')))''')
    md('''**Lectura:** la prevalencia varía fuertemente entre bloques. Un split aleatorio comparte contextos entre entrenamiento y prueba. La relación observada de edad o historial con suscripción puede reflejar selección histórica; no prueba que cambiar esos atributos modifique la respuesta.''')
    md('''## 4 Disponibilidad y preparación
El servicio usa diez campos crudos anteriores al contacto. Excluye `duration`, `campaign`, `contact`, calendario y macro. La selección del momento de predicción es conservadora: no supone conocer las características del último contacto de la campaña.

`HistoryFeatures` crea el indicador desde `pdays`. Imputación, escalamiento, spline y one-hot se ajustan dentro del pipeline. Las clases viven en un módulo importable, por lo que no hay que redefinirlas al cargar el modelo.''')
    code('''display(pd.DataFrame({'entrada':r['features']}))
print('Excluidas:',r['excluded'])
display(a['pipeline'])
assert not set(FEATURES)&set(r['excluded'])
print('Número de columnas transformadas:',a['pipeline'].named_steps['prepare'].transform(a['pipeline'].named_steps['history'].transform(X.head(2))).shape[1])''')
    md('''## 5 Protocolo temporal y selección
Dentro del primer 70 % se comparan candidatos en tres ventanas expansivas. Se optimiza la media de AP/prevalencia por ventana con Optuna. El bloque siguiente calibra probabilidades y otro bloque posterior fija el umbral por F1. El último 15 % se reserva como comprobación final retrospectiva.

La elección se persiste en `selection_before_test.json` y `protocol_frozen.json` antes de evaluar test. No se decide por test. La consulta previa en TP1 impide llamarlo una muestra externa inédita.''')
    code('''display(pd.DataFrame(r['folds']))
display(pd.DataFrame([{'bloque':k,'inicio':v[0],'fin_excluido':v[1],'prevalencia':r['prevalences'][k]} for k,v in r['splits'].items()]))
for fold in r['folds']:assert fold['train_end']<fold['validation_start']
print('Seleccionado:',r['selected']['name'],r['selected']['params'])
display(pd.DataFrame(r['selected']['folds']))''')
    md('''## 6 Experimentación y técnica adicional
Se comparan logística, spline de edad, Random Forest e HGB; 18 ensayos Optuna quedan registrados en SQLite, JSON y CSV. El registro incluye métricas por ventana, parámetros, tiempo, semilla, versión y hash de datos.

PCA sobre macro estandarizada retiene 90 % de varianza como ablación predeclarada. Se estudia si resumir redundancia ayuda; PCA preserva varianza y no garantiza extrapolación temporal. Estas configuraciones no son elegibles para la API.''')
    code('''columns=['name','ap_mean','ap_std','ap_lift_mean','roc_auc_mean','capture_top20_mean','seconds']
display(pd.DataFrame(r['candidates'])[columns].round(4))
trials=pd.read_csv(ROOT/'reports/optuna_trials.csv')
print('Ensayos registrados:',len(trials));display(trials.head())
display(pd.DataFrame(r['ablation'])[columns].round(4))''')
    md('''## 7 Evaluación final y baselines
AP se reporta como Average Precision, no como integración trapezoidal. Su referencia depende de la prevalencia del bloque. Captación top k evalúa el presupuesto de llamadas; F1 evalúa otra política basada en umbral.''')
    code('''start,end=r['splits']['test'];Xt=X.iloc[start:end];yt=y.iloc[start:end]
scores=calibrated_scores(a,Xt)
measured=metrics(yt,scores,a['threshold'])
assert np.isclose(measured['ap'],r['test']['ap'])
assert np.isclose(measured['capture_top20'],r['test']['capture_top20'])
display(pd.DataFrame({'Modelo TF1':measured,**r['baselines_test']}).T.round(4))
display(Image(filename=str(ROOT/'reports/figures/gain.png')))
print('Meta de captación >=40%:',measured['capture_top20']>=.4)
print('Mejora de captación respecto a regla:',measured['capture_top20']-r['baselines_test']['previous_success']['capture_top20'])''')
    md('''**Conclusión observada:** AP y AUC superan al dummy y AP supera a la regla; sin embargo, el modelo recupera 31.3 % en top 20 %, frente a 35.3 % de éxito previo. La meta inicial de 40 % no se cumple. No se selecciona un modelo alternativo después de observar estos resultados ni se atribuye éxito comercial a la entrega técnica.

El 67.4 % del TP1 corresponde a test aleatorio. Compararlo como si fuera la misma prueba temporal induciría una conclusión incorrecta.''')
    md('''## 8 Calibración y errores
El calibrador sigmoide es monótono y mantiene el ranking. No se presupone que mejore las probabilidades en períodos posteriores; se mide su Brier en un bloque distinto al que lo ajustó.''')
    code('''display(pd.DataFrame({k:v for k,v in r['calibration'].items() if isinstance(v,dict)}).T.round(4))
cm=confusion_matrix(yt,scores>=a['threshold'],labels=[0,1])
display(pd.DataFrame(cm,index=['Real no','Real sí'],columns=['Predicho no','Predicho sí']))
preds=pd.read_csv(ROOT/'reports/test_predictions.csv')
display(preds.groupby('error').agg(n=('actual','size'),score_medio=('probability','mean')))
display(pd.DataFrame(r['error_groups']))
for error in ['FP','FN']:
    print('CASOS',error)
    display(preds[preds.error==error].sort_values('probability',ascending=error=='FN').head(3))''')
    md('''**Evidencia:** calibrar empeora el Brier de la validación siguiente (0.0659 a 0.0705). Esto advierte sobre el cambio de prevalencia y limita la lectura de valores absolutos. Al umbral congelado hay 1707 FP y 891 FN; se recomienda llamar a cerca del 52 %, una política diferente a top 20 %.

**Hipótesis para los errores:** el perfil y el historial omiten preferencias actuales, montos y condiciones del producto. El cambio del grupo contactado y del contexto puede alterar sus relaciones con la etiqueta. No se dispone de evidencia para atribuir cada fallo a una causa específica.''')
    md('''## 9 Segmentación demográfica
K-Means usa edad escalada y one-hot de ocupación, estado civil y educación. No recibe y ni el score. Se exploran K=2…6, exigiendo al menos 5 % de train por segmento y ARI de estabilidad de al menos 0.75 entre dos semillas. Entre elegibles se considera silhouette. Los centroides y el preprocesamiento se ajustan solo en train.

La asignación de nuevos clientes usa `predict`. Los nombres son descriptivos y numéricos, sin suponer categorías naturales ni jerarquías de valor.''')
    code('''display(pd.DataFrame(r['segment_candidates']).round(4))
display(pd.DataFrame([{k:v for k,v in s.items() if k!='metrics'} for s in r['segments']]))
display(pd.DataFrame([{'segmento':s['name'],**s['metrics']} for s in r['segments']]).round(4))
display(Image(filename=str(ROOT/'reports/figures/segments.png')))
print('Segmentos de tres clientes:',a['segmenter'].predict(Xt.head(3)))''')
    md('''**Lectura:** K=2 es estable en las dos semillas ensayadas, pero esa comparación no demuestra estabilidad en otras muestras ni utilidad comercial. Los segmentos distinguen especialmente edades; las métricas por perfil se interpretan con su tamaño y prevalencia. No constituyen por sí solas una auditoría de equidad.''')
    md('''## 10 Interpretabilidad global y local
La permutación mide cuánto cambia AP al desordenar una entrada original en validación. Una importancia negativa pequeña puede reflejar variabilidad, correlación o escasa utilidad; no prueba un efecto causal negativo.

La explicación local sustituye una variable por la referencia de entrenamiento y compara scores. No es SHAP: los cambios no son aditivos, no son efectos causales y pueden generar combinaciones de historial poco plausibles. Se contrastan dos casos de validación elegidos por score alto/bajo.''')
    code('''display(Image(filename=str(ROOT/'reports/figures/importance.png')))
for example in r['local_examples']:
    display(pd.DataFrame([example['input']]))
    print('Score:',round(example['probability'],4),'Real:',example['actual'])
    display(pd.DataFrame(example['explanation']).head(5))''')
    md('''## 11 Persistencia y contrato del servicio
Se comprueba recarga en un objeto nuevo y equivalencia de 20 predicciones. La prueba de API se ejecuta sin servidor externo mediante TestClient; el navegador utiliza el mismo contrato por HTTP.''')
    code('''restored=joblib.load(ROOT/'models/bankflow.joblib')
np.testing.assert_allclose(calibrated_scores(a,Xt.head(20)),calibrated_scores(restored,Xt.head(20)),atol=1e-12,rtol=0)
print('Persistencia: 20 predicciones equivalentes, tolerancia absoluta 1e-12.')
from fastapi.testclient import TestClient
from bankflow.api import app
example=pd.read_csv(ROOT/'data/examples/clientes_demo.csv').head(10).to_dict('records')
with TestClient(app) as client:
    assert client.get('/api/health').status_code==200
    response=client.post('/api/rank',json={'clients':example,'capacity_percent':20})
    assert response.status_code==200,response.text
    result=response.json();assert result['selected_count']==2
    print('API:',result['model_version'],result['total'],'contactos;',result['selected_count'],'seleccionados')
    display(pd.DataFrame(result['rows']).drop(columns='input').head())
    monitoring=client.post('/api/monitor',json={'clients':example}).json()
    display(pd.DataFrame(monitoring['signals']))
    print(monitoring['interpretation'])''')
    md('''## 12 Aplicación y arquitectura
Usuario → frontend HTML/CSS/JS → API FastAPI/Pydantic → pipeline/calibrador y segmentador → ranking → selección por capacidad → CSV.

La interfaz usa `fetch` al servicio: carga CSV, ejemplo histórico, selector de capacidad, búsqueda, paginación, exportación, consulta individual, evaluación, segmentos y monitoreo descriptivo. No usa scores ficticios ni almacena listas. Los errores de entrada y conexión se muestran sin fabricar resultados.

Consulte `README.md`, `/docs` y `tests/test_api.py`. La app no necesita GPU ni servicios externos. El Dockerfile es opcional y no se validó en este equipo.''')
    md('''## 13 Evolución y herramientas
La tabla completa está en la sección «Decisiones de diseño» de `README.md`. Se preserva el TP1 como antecedente; el TF1 cambia disponibilidad, protocolo, selección, interpretabilidad y forma de uso.''')
    code('''readme=(ROOT/'README.md').read_text()
decisions=readme.split('## Decisiones de diseño\\n',1)[1].split('\\n## API',1)[0]
display(Markdown('## Decisiones de diseño\\n'+decisions))''')
    md('''## 14 Conclusiones y trabajo futuro
Se demuestra inferencia reproducible fuera del notebook y una interfaz que consume una API. La validación temporal debilita la conclusión favorable del split aleatorio. El modelo aún no cumple el objetivo de captación y la regla simple debe mantenerse como referencia real.

Próximos pasos justificados: nueva campaña externa intacta; ID de cliente para separar personas; fecha completa; disponibilidad de cada dato al decidir; condiciones del producto y costos; evaluación temporal repetida, calibración y errores por segmentos. No se justifica añadir Deep Learning únicamente por complejidad.

**Qué no puede concluirse:** rentabilidad, efecto causal de llamar, ausencia de sesgos o transferencia a otro banco o al contexto actual.

**IA generativa:** apoyo significativo en implementación, documentación, interfaz y pruebas. La comprensión, revisión y sustentación corresponden a los integrantes.

### Referencias
Moro, S., Rita, P., & Cortez, P. (2014). *Bank Marketing*. UCI. https://doi.org/10.24432/C5K306.  
Guía de proyecto integrador y material docente CC209 de 2026 proporcionados por el usuario.  
Documentación oficial de scikit-learn (Pipeline, TimeSeriesSplit, métricas, K-Means, PCA), Optuna y FastAPI.''')
    notebook=nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3 (BankFlow)','language':'python','name':'bankflow'},'language_info':{'name':'python','version':sys.version.split()[0]}})
    out=ROOT/'notebooks/02_tf1_proyecto_integrador.ipynb'
    nbf.write(notebook,out)
    base=Path('/private/tmp/bankflow-jupyter');kernel=base/'kernels/bankflow';kernel.mkdir(parents=True,exist_ok=True)
    (kernel/'kernel.json').write_text(json.dumps({'argv':[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],'display_name':'Python 3 (BankFlow)','language':'python'}))
    os.environ['JUPYTER_PATH']=str(base)
    os.environ['JUPYTER_RUNTIME_DIR']=str(base/'runtime')
    os.environ['MPLCONFIGDIR']='/private/tmp/bankflow-matplotlib'
    NotebookClient(notebook,timeout=240,kernel_name='bankflow',resources={'metadata':{'path':str(ROOT)}}).execute()
    nbf.write(notebook,out)
    print('Notebook ejecutado:',out,'celdas:',len(cells))


if __name__=='__main__':build()
