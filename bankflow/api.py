"""API de inferencia y frontend local. uvicorn bankflow.api:app --port 8000."""
from contextlib import asynccontextmanager
from functools import lru_cache
from io import StringIO
import json
import logging
import math
import warnings

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator, ValidationError
from threadpoolctl import threadpool_limits

from bankflow import __version__
from bankflow.modeling import ROOT, FEATURES, CAT, calibrated_scores, explain_local

logger = logging.getLogger('bankflow')


class Client(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False, str_strip_whitespace=True)
    client_id: str | None = Field(default=None, max_length=80)
    age: float | None = Field(ge=17, le=100)
    job: str = Field(min_length=1, max_length=60)
    marital: str = Field(min_length=1, max_length=60)
    education: str = Field(min_length=1, max_length=60)
    default: str = Field(min_length=1, max_length=60)
    housing: str = Field(min_length=1, max_length=60)
    loan: str = Field(min_length=1, max_length=60)
    pdays: int | None = Field(ge=0, le=999)
    previous: int | None = Field(ge=0, le=100)
    poutcome: str = Field(min_length=1, max_length=60)

    @field_validator(*CAT, mode='before')
    @classmethod
    def clean_category(cls, value):
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return 'unknown'
        return value.strip().lower() if isinstance(value, str) else value

    @model_validator(mode='after')
    def history_consistency(self):
        if self.previous == 0 and self.poutcome in ['success', 'failure']:
            raise ValueError('previous=0 exige poutcome=nonexistent o unknown.')
        if self.previous == 0 and self.pdays is not None and self.pdays != 999:
            raise ValueError('Sin contactos previos, use pdays=999.')
        return self


class RankRequest(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    clients: list[Client] = Field(min_length=1, max_length=5000)
    capacity_percent: float = Field(default=20, gt=0, le=100)


@lru_cache(maxsize=1)
def artifact():
    path = ROOT/'models/bankflow.joblib'
    if not path.exists():
        raise HTTPException(503, 'Falta el modelo. Ejecute python -m scripts.train antes de iniciar.')
    # Solo se carga el artefacto generado por este proyecto. No se aceptan modelos subidos.
    return joblib.load(path)


def results():
    path = ROOT/'reports/results.json'
    if not path.exists():
        raise HTTPException(503, 'Faltan los resultados del entrenamiento.')
    return json.loads(path.read_text())


@asynccontextmanager
async def lifespan(app):
    # Limita los hilos también durante inferencia (OpenMP podría usar todos los núcleos).
    with threadpool_limits(limits=2):
        artifact()
        yield


app = FastAPI(title='BankFlow · Priorización de campañas', version=__version__,
    description='Demostración académica retrospectiva con Bank Marketing. No validada para campañas comerciales actuales.',
    lifespan=lifespan)


def frame(clients):
    return pd.DataFrame([{k:v for k,v in c.model_dump().items() if k in FEATURES} for c in clients], columns=FEATURES).replace({None:np.nan})


def input_warnings(clients, a):
    messages = []
    unknown = sorted({f'{key}: {getattr(c,key)}' for c in clients for key in CAT if getattr(c,key) not in a['known_categories'][key]})
    missing = sum(any(getattr(c,key) is None for key in ['age','pdays','previous']) for c in clients)
    if unknown:
        messages.append('Categorías nuevas codificadas sin indicador propio: '+', '.join(unknown[:8])+'. Revise si corresponden a categorías conocidas.')
    if missing:
        messages.append(f'{missing} registros con datos numéricos faltantes; se aplicaron las reglas aprendidas en entrenamiento.')
    messages.append('Probabilidades históricas: pueden descalibrarse en otra campaña. El ranking no garantiza suscripciones.')
    return messages


def rank_clients(request, extra_warnings=None):
    a = artifact()
    X = frame(request.clients)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        score = calibrated_scores(a, X)
        segments = a['segmenter'].predict(X)
    n = len(X)
    selected_n = max(1, math.ceil(n*request.capacity_percent/100))
    ids = [c.client_id or f'CLIENTE-{i+1:04d}' for i,c in enumerate(request.clients)]
    if len(set(ids)) != len(ids):
        raise HTTPException(422, 'Los identificadores client_id deben ser únicos dentro de la lista.')
    # Desempates por posición de carga: política transparente, independiente de etiquetas.
    order = np.argsort(-score, kind='stable')
    rows = []
    for rank, pos in enumerate(order, 1):
        c = request.clients[int(pos)]
        rows.append({'rank':rank,'client_id':ids[pos], 'probability':float(score[pos]),
            'selected':rank<=selected_n,'segment':int(segments[pos]),
            'age':c.age,'job':c.job,'poutcome':c.poutcome,'previous':c.previous,'input':c.model_dump()})
    # Solo metadatos operativos: no se persisten entradas, identificadores ni probabilidades individuales.
    logger.info('rank n=%d selected=%d model=%s',n,selected_n,a['version'])
    return {'model_version':a['version'],'total':n,'selected_count':selected_n,
        'capacity_percent_requested':request.capacity_percent,'capacity_percent_effective':100*selected_n/n,
        'mean_score_selected':float(np.mean(score[order[:selected_n]])),
        'rows':rows,'warnings':(extra_warnings or [])+input_warnings(request.clients,a)}


@app.get('/api/health')
def health():
    a=artifact()
    return {'status':'ok','model_loaded':True,'version':a['version']}


@app.get('/api/model')
def model_info():
    a=artifact();r=results()
    names={'logistic':'Regresión logística con spline','forest':'Random Forest','boosting':'HistGradientBoosting'}
    return {'version':a['version'],'name':names[r['selected']['family']],'experiment':r['selected']['name'],'features':FEATURES,
        'categories':a['known_categories'],'threshold':a['threshold'], 'segments':a['segment_profiles'],
        'test':r['test'],'validation':r['validation'],'limitations':r['limitations'],
        'excluded':r['excluded'],'environment':r['environment'],'source_sha256':r['source_sha256']}


@app.get('/api/evaluation')
def evaluation():
    return results()


@app.get('/api/examples/{name}')
def examples(name:str):
    files={'demo':'clientes_demo.csv','template':'plantilla_clientes.csv'}
    if name not in files:raise HTTPException(404,'Ejemplo no encontrado.')
    return FileResponse(ROOT/'data/examples'/files[name],media_type='text/csv',filename=files[name])


@app.post('/api/predict')
def predict(client:Client):
    a=artifact();X=frame([client])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',UserWarning)
        score=float(calibrated_scores(a,X)[0]);segment=int(a['segmenter'].predict(X)[0])
        explanation=explain_local(a,X)
    return {'client_id':client.client_id,'probability':score,'reference_class':int(score>=a['threshold']),
        'threshold':a['threshold'],'segment':segment,'model_version':a['version'],
        'explanation':explanation,'explanation_method':'Sustitución individual por referencia de entrenamiento. Las contribuciones no son aditivas ni causales.',
        'warnings':input_warnings([client],a)}


@app.post('/api/rank')
def rank(request:RankRequest):
    return rank_clients(request)


@app.post('/api/rank-csv')
async def rank_csv(file:UploadFile=File(...),capacity_percent:float=Form(20)):
    data=await file.read(5_000_001)
    if len(data)>5_000_000:raise HTTPException(413,'El CSV excede el límite de 5 MB.')
    try:
        text=data.decode('utf-8-sig')
        first=text.splitlines()[0]
        sep=';' if first.count(';')>first.count(',') else ','
        # Se rechazan cabeceras repetidas antes de que pandas las renombre silenciosamente.
        import csv
        headers=next(csv.reader(StringIO(text),delimiter=sep))
        if len(headers)!=len(set(headers)):raise ValueError('Hay columnas repetidas.')
        df=pd.read_csv(StringIO(text),sep=sep,nrows=5001)
    except Exception as exc:
        raise HTTPException(422,'No se pudo leer el CSV UTF-8: '+str(exc)[:160]) from exc
    if len(df)==0 or len(df)>5000:raise HTTPException(422,'El CSV debe contener entre 1 y 5000 filas.')
    missing=[c for c in FEATURES if c not in df]
    if missing:raise HTTPException(422,'Faltan columnas: '+', '.join(missing))
    extras=sorted(set(df.columns)-set(FEATURES)-{'client_id'})
    records=df[[c for c in ['client_id']+FEATURES if c in df]].astype(object).where(pd.notna(df),None).to_dict('records')
    try:
        request=RankRequest(clients=[Client.model_validate(r) for r in records],capacity_percent=capacity_percent)
    except ValidationError as exc:
        raise HTTPException(422,'Datos inválidos: '+str(exc)[:500]) from exc
    notes=['Se ignoraron columnas ajenas al contrato de inferencia: '+', '.join(extras)] if extras else []
    return rank_clients(request,notes)


@app.post('/api/monitor')
def monitor(request:RankRequest):
    a=artifact();X=frame(request.clients);signals=[]
    for col, ref in a['drift_reference'].items():
        vals=X[col].dropna()
        if len(vals)==0:
            signals.append({'feature':col,'psi':None,'note':'Sin valores observados.'});continue
        counts,_=np.histogram(vals,bins=ref['edges']);observed=counts/max(1,counts.sum())
        p=np.maximum(observed,.0001);q=np.maximum(ref['shares'],.0001)
        psi=float(np.sum((p-q)*np.log(p/q)))
        signals.append({'feature':col,'psi':psi,'note':'Comparación descriptiva con train; no demuestra degradación.'})
    return {'n':len(X),'reliable_sample':len(X)>=100,'signals':signals,
        'unknown_categories':input_warnings(request.clients,a)[:-1],
        'interpretation':'PSI compara distribuciones de entrada. Sin etiquetas maduras no se mide rendimiento ni se puede confirmar concept drift. Muestras pequeñas producen estimaciones inestables.'}


@app.get('/api/figures/{name}')
def figure(name:str):
    if name not in {'gain','precision_recall','confusion','importance','prevalence','segments'}:raise HTTPException(404)
    return FileResponse(ROOT/'reports/figures'/f'{name}.png',media_type='image/png')


app.mount('/', StaticFiles(directory=ROOT/'frontend',html=True),name='frontend')
