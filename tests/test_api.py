import json
import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from bankflow.api import app, artifact
from bankflow.modeling import ROOT, FEATURES, calibrated_scores


@pytest.fixture(scope='module')
def client():
    with TestClient(app) as c:yield c


@pytest.fixture
def row():
    return {'client_id':'PRUEBA','age':38,'job':'admin.','marital':'married','education':'university.degree',
        'default':'no','housing':'yes','loan':'no','pdays':999,'previous':0,'poutcome':'nonexistent'}


def test_health_and_frontend(client):
    assert client.get('/api/health').json()['model_loaded']
    assert client.get('/').status_code==200
    assert client.get('/api/model').json()['features']==FEATURES


@pytest.mark.parametrize('patch',[{}, {'age':17,'previous':1,'pdays':0,'poutcome':'success'},
    {'age':98,'previous':7,'pdays':999,'poutcome':'failure'},
    {'age':None,'job':'categoria_nueva','housing':None}])
def test_normal_extreme_missing_unknown(client,row,patch):
    row.update(patch);r=client.post('/api/predict',json=row)
    assert r.status_code==200,r.text
    assert 0<=r.json()['probability']<=1
    assert len(r.json()['explanation'])==len(FEATURES)


@pytest.mark.parametrize('patch',[{'age':-5},{'age':101},{'pdays':-1},{'previous':1.5},
    {'poutcome':'success','previous':0},{'duration':120},{'y':'yes'},{'loan':''}])
def test_invalid_or_leakage_rejected(client,row,patch):
    assert client.post('/api/predict',json={**row,**patch}).status_code==422


def test_rank_matches_pipeline_and_capacity(client):
    df=pd.read_csv(ROOT/'data/examples/clientes_demo.csv').head(20)
    records=df.to_dict('records')
    r=client.post('/api/rank',json={'clients':records,'capacity_percent':20})
    assert r.status_code==200,r.text
    data=r.json();assert data['selected_count']==4
    assert sum(v['selected'] for v in data['rows'])==4
    probs=calibrated_scores(artifact(),df[FEATURES]);lookup=dict(zip(df.client_id,probs))
    assert all(np.isclose(x['probability'],lookup[x['client_id']]) for x in data['rows'])
    assert [v['probability'] for v in data['rows']]==sorted(probs,reverse=True)


def test_persistence_in_fresh_object():
    df=pd.read_csv(ROOT/'data/examples/clientes_demo.csv').head(20)[FEATURES]
    restored=joblib.load(ROOT/'models/bankflow.joblib')
    np.testing.assert_allclose(calibrated_scores(artifact(),df),calibrated_scores(restored,df),atol=1e-12,rtol=0)


def test_csv_parser_and_label_ignored(client):
    df=pd.read_csv(ROOT/'data/examples/clientes_demo.csv').head(10)
    df['y']='yes';df['duration']=9999
    r=client.post('/api/rank-csv',files={'file':('x.csv',df.to_csv(index=False,sep=';'),'text/csv')},data={'capacity_percent':'30'})
    assert r.status_code==200,r.text
    assert r.json()['selected_count']==3
    df['y']='no';df['duration']=0
    other=client.post('/api/rank-csv',files={'file':('x.csv',df.to_csv(index=False,sep=';'),'text/csv')},data={'capacity_percent':'30'})
    assert r.json()['rows']==other.json()['rows']
    assert client.post('/api/rank-csv',files={'file':('x.csv','age,job\n30,admin.','text/csv')}).status_code==422
    assert client.post('/api/rank-csv',files={'file':('x.csv','age,age\n30,30','text/csv')}).status_code==422


def test_capacity_duplicate_ids_and_empty(client,row):
    assert client.post('/api/rank',json={'clients':[row,row]}).status_code==422
    assert client.post('/api/rank',json={'clients':[]}).status_code==422
    assert client.post('/api/rank',json={'clients':[row],'capacity_percent':0}).status_code==422
    assert client.post('/api/rank',json={'clients':[row],'capacity_percent':101}).status_code==422


def test_monitor_and_no_raw_logging(client,row):
    r=client.post('/api/monitor',json={'clients':[row]});assert r.status_code==200
    assert not r.json()['reliable_sample']
    assert 'concept drift' in r.json()['interpretation']


def test_monitor_detects_shift_in_zero_inflated_history(client,row):
    shifted={**row,'previous':6,'poutcome':'failure'}
    response=client.post('/api/monitor',json={'clients':[shifted]*120})
    assert response.status_code==200
    signal=next(v for v in response.json()['signals'] if v['feature']=='previous')
    assert signal['psi']>1


def test_temporal_protocol_and_artifact_contract():
    r=json.loads((ROOT/'reports/results.json').read_text())
    for f in r['folds']:assert f['train_end']<f['validation_start']
    assert r['splits']['train'][1]<=r['splits']['calibration'][0]<r['splits']['policy_validation'][0]<r['splits']['test'][0]
    assert not set(r['features'])&set(r['excluded'])
    assert r['persistence']['max_absolute_difference']<1e-12
