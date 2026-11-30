"""Experimento temporal reproducible. Ejecutar: python -m scripts.train --trials 18."""
import os
os.environ.setdefault('MPLCONFIGDIR', '/private/tmp/bankflow-matplotlib')
import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import sklearn
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.inspection import permutation_importance
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import silhouette_score, adjusted_rand_score, confusion_matrix, precision_recall_curve, roc_curve
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from threadpoolctl import threadpool_limits

from bankflow.modeling import ROOT, FEATURES, MACRO, SEED, build_pipeline, metrics, capture, calibrated_scores, explain_local

REPORTS = ROOT / 'reports'
FIGURES = REPORTS / 'figures'
MODELS = ROOT / 'models'


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=lambda v: v.item() if hasattr(v, 'item') else str(v)))


def load_data():
    path = ROOT / 'data/raw/bank-additional-full.csv'
    raw = pd.read_csv(path, sep=';')
    df = raw.drop_duplicates().reset_index(drop=True)
    return raw, df, df.y.eq('yes').astype(int), hashlib.sha256(path.read_bytes()).hexdigest()


def save_figure(name):
    plt.tight_layout()
    plt.savefig(FIGURES / f'{name}.png', dpi=150, bbox_inches='tight')
    plt.close()


def train(trials=18):
    for folder in [REPORTS, FIGURES, MODELS, ROOT/'data/examples']:
        folder.mkdir(parents=True, exist_ok=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    raw, df, y, digest = load_data()
    a, b = int(len(df)*.7), int(len(df)*.85)
    c = (a+b)//2
    X = df[FEATURES]
    folds = list(TimeSeriesSplit(n_splits=3, test_size=3500).split(X.iloc[:a]))
    run_records = []
    results = []
    splits = []
    for i, (tr, va) in enumerate(folds):
        splits.append({'fold': i+1, 'train_start': int(tr[0]), 'train_end': int(tr[-1]),
                       'validation_start': int(va[0]), 'validation_end': int(va[-1]),
                       'train_prevalence': float(y.iloc[tr].mean()), 'validation_prevalence': float(y.iloc[va].mean())})

    def evaluate(family, params, context=False, pca=False, label=None):
        start = time.perf_counter()
        records = []
        for i, (tr, va) in enumerate(folds):
            columns = FEATURES + MACRO if context else FEATURES
            model = build_pipeline(family, params, context=context, pca=pca)
            model.fit(df.iloc[tr][columns], y.iloc[tr])
            score = model.predict_proba(df.iloc[va][columns])[:, 1]
            m = metrics(y.iloc[va], score)
            records.append({'fold': i+1, **m})
        result = {'name': label or family, 'family': family, 'params': params,
                  'context': context, 'pca': pca, 'folds': records,
                  'ap_mean': float(np.mean([r['ap'] for r in records])),
                  'ap_std': float(np.std([r['ap'] for r in records])),
                  'ap_lift_mean': float(np.mean([r['ap_lift'] for r in records])),
                  'roc_auc_mean': float(np.mean([r['roc_auc'] for r in records])),
                  'capture_top20_mean': float(np.mean([r['capture_top20'] for r in records])),
                  'seconds': time.perf_counter()-start}
        run_records.append(result)
        print(f"{result['name']}: AP={result['ap_mean']:.4f}, lift={result['ap_lift_mean']:.2f}, top20={result['capture_top20_mean']:.3f}", flush=True)
        return result

    for family, params, label in [
        ('logistic', {}, 'Logística lineal'),
        ('logistic', {'spline': True}, 'Logística con spline de edad'),
        ('forest', {'min_samples_leaf': 20, 'max_depth': 10}, 'Random Forest'),
        ('boosting', {'learning_rate': .05, 'max_leaf_nodes': 15, 'l2_regularization': 5.}, 'HistGradientBoosting')]:
        results.append(evaluate(family, params, label=label))
    # Ablación predeclarada. Estos modelos son diagnósticos y no son elegibles para la app.
    ablation = [evaluate('boosting', {'max_leaf_nodes': 15, 'learning_rate': .05}, context=True, label='HGB con macro'),
                evaluate('boosting', {'max_leaf_nodes': 15, 'learning_rate': .05}, context=True, pca=True, label='HGB con PCA macro')]

    def objective(trial):
        family = trial.suggest_categorical('family', ['logistic', 'forest', 'boosting'])
        if family == 'logistic':
            params = {'C': trial.suggest_float('C', .03, 20., log=True), 'spline': trial.suggest_categorical('spline', [True, False])}
        elif family == 'forest':
            params = {'min_samples_leaf': trial.suggest_int('min_samples_leaf', 10, 70), 'max_depth': trial.suggest_int('max_depth', 4, 14), 'max_features': trial.suggest_categorical('max_features', ['sqrt', .7])}
        else:
            params = {'learning_rate': trial.suggest_float('learning_rate', .025, .12, log=True),
                'max_leaf_nodes': trial.suggest_int('max_leaf_nodes', 7, 23),
                'l2_regularization': trial.suggest_float('l2_regularization', .3, 20., log=True),
                'min_samples_leaf': trial.suggest_int('hgb_min_samples_leaf', 20, 100)}
        result = evaluate(family, params, label=f'Optuna {trial.number:02d} {family}')
        trial.set_user_attr('result', result)
        # La prevalencia varía entre ventanas. Se promedia AP/prevalencia dentro de cada una.
        return result['ap_lift_mean']

    db = REPORTS/'experiments.sqlite3'
    # El estudio de una ejecución nueva no reutiliza resultados de otro protocolo.
    study = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=SEED),
        storage=f'sqlite:///{db}', study_name=f'bankflow-{time.time_ns()}')
    study.optimize(objective, n_trials=trials)
    results += [t.user_attrs['result'] for t in study.trials]
    selected = max(results, key=lambda r: r['ap_lift_mean'])
    # Se congela antes de consultar calibración, política o test.
    dump(REPORTS/'selection_before_test.json', {'selected': selected, 'criterion': 'media de AP/prevalencia en tres ventanas temporales del primer 70%', 'seed': SEED, 'data_sha256': digest})
    print('SELECCIÓN CONGELADA:', selected['name'], flush=True)
    model = build_pipeline(selected['family'], selected['params']).fit(X.iloc[:a], y.iloc[:a])
    prob_cal = np.clip(model.predict_proba(X.iloc[a:c])[:, 1], 1e-6, 1-1e-6)
    calibrator = LogisticRegression(C=1., max_iter=1000).fit(np.log(prob_cal/(1-prob_cal)).reshape(-1, 1), y.iloc[a:c])
    if calibrator.coef_[0, 0] <= 0:
        raise RuntimeError('La calibración invierte el ranking: revisar el protocolo antes de abrir test.')
    reference = {col: (float(X.iloc[:a][col].median()) if col in ['age', 'pdays', 'previous'] else str(X.iloc[:a][col].mode()[0])) for col in FEATURES}
    artifact = {'pipeline': model, 'calibrator': calibrator, 'reference': reference, 'version': '2.0.0', 'features': FEATURES}
    val_scores = calibrated_scores(artifact, X.iloc[c:b])
    pp, rr, tt = precision_recall_curve(y.iloc[c:b], val_scores)
    f1 = 2*pp[:-1]*rr[:-1]/np.maximum(pp[:-1]+rr[:-1], 1e-12)
    threshold = float(tt[np.argmax(f1)])
    artifact['threshold'] = threshold
    # Segmentación sin usar y. Representación demográfica, entrenada únicamente con train.
    seg_columns = ['age', 'job', 'marital', 'education']
    seg_pre = ColumnTransformer([('age', Pipeline([('impute', SimpleImputer(strategy='median')), ('scale', StandardScaler())]), ['age']), ('profile', OneHotEncoder(handle_unknown='ignore', min_frequency=20, sparse_output=False), seg_columns[1:])])
    z = seg_pre.fit_transform(X.iloc[:a])
    segment_candidates = []
    for k in range(2, 7):
        km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(z)
        other = KMeans(n_clusters=k, n_init=10, random_state=99).fit(z)
        sizes = np.bincount(km.labels_)/len(z)
        segment_candidates.append({'k': k, 'silhouette': float(silhouette_score(z, km.labels_, sample_size=1800, random_state=SEED)), 'min_share': float(sizes.min()), 'stability_ari': float(adjusted_rand_score(km.labels_, other.labels_)), 'inertia': float(km.inertia_)})
    eligible = [v for v in segment_candidates if v['min_share']>=.05 and v['stability_ari']>=.75]
    chosen_seg = max(eligible or segment_candidates, key=lambda v: v['silhouette'])
    seg_model = KMeans(n_clusters=chosen_seg['k'], n_init=10, random_state=SEED).fit(z)
    artifact['segmenter'] = Pipeline([('pre', seg_pre), ('cluster', seg_model)])
    profiles = []
    for k in range(chosen_seg['k']):
        block = X.iloc[:a].loc[seg_model.labels_ == k]
        profiles.append({'id': k, 'name': f'Segmento {k+1}', 'n_train': len(block), 'age_mean': float(block.age.mean()), 'job_mode': str(block.job.mode()[0]), 'marital_mode': str(block.marital.mode()[0]), 'education_mode': str(block.education.mode()[0])})
    artifact['segment_profiles'] = profiles
    # Toda explicación global se calcula sobre validación, antes de abrir el bloque final.
    perm = permutation_importance(model, X.iloc[c:b], y.iloc[c:b], scoring='average_precision', n_repeats=4, random_state=SEED, n_jobs=1)
    importance = sorted([{'feature': col, 'importance': float(m), 'std': float(s)} for col, m, s in zip(FEATURES, perm.importances_mean, perm.importances_std)], key=lambda v:v['importance'], reverse=True)
    local_examples = []
    for pos in [int(np.argmin(val_scores)), int(np.argmax(val_scores))]:
        row = X.iloc[[c+pos]]
        local_examples.append({'row_index': c+pos, 'input': row.iloc[0].to_dict(), 'probability': float(val_scores[pos]), 'actual': int(y.iloc[c+pos]), 'explanation': explain_local(artifact, row)})
    raw_val = model.predict_proba(X.iloc[c:b])[:,1]
    calibration = {'validation_raw': metrics(y.iloc[c:b], raw_val, threshold), 'validation_calibrated': metrics(y.iloc[c:b], val_scores, threshold),
                   'slope': float(calibrator.coef_[0,0]), 'intercept': float(calibrator.intercept_[0])}
    dump(REPORTS/'protocol_frozen.json', {'model': selected['name'], 'threshold': threshold, 'calibration_end': c, 'policy_end': b, 'test_start': b, 'selected_k': chosen_seg['k']})
    # Única etapa final de este script. El histórico ya se estudió en TP1: evaluación retrospectiva.
    test_scores = calibrated_scores(artifact, X.iloc[b:])
    test = metrics(y.iloc[b:], test_scores, threshold)
    baselines = {'dummy_train_prior': metrics(y.iloc[b:], np.full(len(df)-b, y.iloc[:a].mean()), threshold),
        'previous_success': metrics(y.iloc[b:], X.iloc[b:].poutcome.eq('success').astype(float), .5)}
    cm = confusion_matrix(y.iloc[b:], test_scores>=threshold, labels=[0,1]).tolist()
    segments_test = artifact['segmenter'].predict(X.iloc[b:])
    segment_metrics = []
    for profile in profiles:
        mask = segments_test==profile['id']
        ys = y.iloc[b:].to_numpy()[mask]
        segment_metrics.append({**profile, 'n_test': int(mask.sum()), 'test_prevalence': float(ys.mean()),
            'metrics': metrics(ys, test_scores[mask], threshold) if len(np.unique(ys))==2 else None})
    errors = X.iloc[b:].copy()
    errors['source_row'] = np.arange(b, len(df))
    errors['actual'] = y.iloc[b:].values
    errors['probability'] = test_scores
    errors['predicted'] = (test_scores>=threshold).astype(int)
    errors['segment'] = segments_test
    errors['error'] = np.select([(errors.actual==0)&(errors.predicted==1), (errors.actual==1)&(errors.predicted==0)], ['FP','FN'], default='correcto')
    errors.to_csv(REPORTS/'test_predictions.csv', index=False)
    errors[errors.error!='correcto'].sort_values('probability', ascending=False).to_csv(REPORTS/'error_cases.csv', index=False)
    error_groups = []
    for col in ['segment','job']:
        for key, group in errors.groupby(col):
            error_groups.append({'group_by': col, 'group': str(key), 'n': len(group), 'fp': int(group.error.eq('FP').sum()), 'fn': int(group.error.eq('FN').sum()), 'positives': int(group.actual.sum())})
    examples = df.iloc[b:].sample(160, random_state=SEED)[FEATURES].copy().reset_index(drop=True)
    examples.insert(0, 'client_id', [f'DEMO-{i+1:03d}' for i in range(len(examples))])
    examples.to_csv(ROOT/'data/examples/clientes_demo.csv', index=False)
    examples.iloc[:0].to_csv(ROOT/'data/examples/plantilla_clientes.csv', index=False)
    drift_reference = {}
    for col in ['age','previous']:
        # El conteo previous tiene muchos ceros: cuantiles puros colapsarían a un solo bin.
        edges = (np.array([-1e10,.5,1.5,2.5,4.5,1e10]) if col=='previous'
                 else np.unique(np.quantile(X.iloc[:a][col], [0,.2,.4,.6,.8,1])).astype(float))
        edges[0], edges[-1] = -1e10, 1e10
        counts, _ = np.histogram(X.iloc[:a][col], bins=edges)
        drift_reference[col] = {'edges': edges.tolist(), 'shares': (counts/counts.sum()).tolist()}
    artifact['drift_reference'] = drift_reference
    artifact['known_categories'] = {col: sorted(X.iloc[:a][col].unique().tolist()) for col in ['job','marital','education','default','housing','loan','poutcome']}
    joblib.dump(artifact, MODELS/'bankflow.joblib', compress=3)
    loaded = joblib.load(MODELS/'bankflow.joblib')
    persistence_delta = float(np.max(np.abs(calibrated_scores(loaded, X.iloc[b:b+20])-test_scores[:20])))
    summary = {'version':'2.0.0', 'seed':SEED, 'source_sha256':digest, 'n_raw':len(raw), 'n_clean':len(df), 'duplicates':len(raw)-len(df),
        'prevalence':float(y.mean()), 'features':FEATURES, 'excluded':['duration','campaign','contact','month','day_of_week']+MACRO,
        'splits': {'train':[0,a], 'calibration':[a,c], 'policy_validation':[c,b], 'test':[b,len(df)]},
        'prevalences': {name:float(y.iloc[s:e].mean()) for name,(s,e) in {'train':(0,a),'calibration':(a,c),'policy_validation':(c,b),'test':(b,len(df))}.items()},
        'folds':splits, 'candidates':results[:4], 'ablation':ablation, 'selected':selected, 'trials':trials,
        'threshold':threshold, 'calibration':calibration, 'validation':metrics(y.iloc[c:b], val_scores, threshold),
        'test':test, 'baselines_test':baselines, 'confusion_matrix':cm, 'importance':importance,
        'segment_candidates':segment_candidates, 'segment_selected':chosen_seg, 'segments':segment_metrics,
        'error_groups':error_groups, 'local_examples':local_examples,
        'gains':[{'fraction':float(k),'capture':capture(y.iloc[b:],test_scores,k)} for k in np.linspace(.05,1,20)],
        'persistence':{'n':20,'max_absolute_difference':persistence_delta},
        'tp1_reference':{'ap_random':.498,'roc_random':.825,'capture_top20_random':.674,'roc_temporal_macro':.492},
        'environment':{'python':platform.python_version(),'sklearn':sklearn.__version__,'pandas':pd.__version__,'numpy':np.__version__},
        'limitations':['Evaluación retrospectiva: el histórico ya fue examinado en TP1; falta una campaña externa intacta.',
            'Un banco portugués, datos de 2008–2010; no valida uso comercial actual.',
            'No hay identificador de cliente: no se puede garantizar independencia por persona.',
            'La etiqueta resume la campaña; no identifica el efecto causal de una llamada ni beneficio económico.',
            'Las probabilidades calibradas en un período pueden descalibrarse al cambiar la prevalencia.',
            'Las ventanas respetan orden de registros, no intervalos de calendario iguales: no existe fecha completa.']}
    dump(REPORTS/'results.json', summary)
    dump(REPORTS/'experiments.json', run_records)
    study.trials_dataframe().to_csv(REPORTS/'optuna_trials.csv', index=False)
    dump(MODELS/'metadata.json', {'version':'2.0.0','selected':selected['name'],'features':FEATURES,'threshold':threshold,'source_sha256':digest,'environment':summary['environment'],'test':test,'limitations':summary['limitations']})
    # Figuras para notebook, informe y presentación.
    plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'font.size':11,'figure.figsize':(9,4.6)})
    names=list(summary['prevalences']);plt.bar(names,list(summary['prevalences'].values()), color=['#153e52','#238c8a','#65b7ae','#ed9a49']);plt.ylabel('Proporción de suscriptores');plt.title('Cambio temporal de la prevalencia');save_figure('prevalence')
    plt.plot([r['fraction']*100 for r in summary['gains']], [r['capture']*100 for r in summary['gains']],color='#087f77',lw=2.5,label='Modelo TF1');plt.plot([0,100],[0,100],'--',color='#94a3b8',label='Azar esperado');plt.axvline(20,color='#ed9a49',ls=':');plt.xlabel('Clientes contactados (%)');plt.ylabel('Suscriptores captados (%)');plt.legend();plt.title('Ganancia acumulada en test temporal');save_figure('gain')
    p,r,_=precision_recall_curve(y.iloc[b:],test_scores);plt.plot(r,p,color='#087f77');plt.axhline(test['prevalence'],ls='--',color='#ed9a49',label='Prevalencia del bloque');plt.xlabel('Recall');plt.ylabel('Precision');plt.legend();plt.title(f"Test temporal · AP = {test['ap']:.3f}");save_figure('precision_recall')
    plt.imshow(cm,cmap='Blues');plt.xticks([0,1],['No','Sí']);plt.yticks([0,1],['No','Sí']);plt.xlabel('Predicción');plt.ylabel('Real');
    for i in range(2):
        for j in range(2):plt.text(j,i,str(cm[i][j]),ha='center',color='white' if cm[i][j]>max(map(max,cm))/2 else '#153e52',fontsize=18)
    plt.title('Matriz de confusión · umbral congelado');save_figure('confusion')
    imp=importance[::-1];plt.barh([r['feature'] for r in imp],[r['importance'] for r in imp],color='#087f77');plt.xlabel('Caída de AP al permutar (validación)');plt.title('Importancia global · no causal');save_figure('importance')
    plt.plot([v['k'] for v in segment_candidates],[v['silhouette'] for v in segment_candidates],marker='o',color='#087f77');plt.xlabel('K');plt.ylabel('Silhouette (muestra de entrenamiento)');plt.title('Selección de segmentos con control de estabilidad');save_figure('segments')
    print('LISTO', json.dumps({'selected':selected['name'],'test':test,'persistence_delta':persistence_delta}),flush=True)
    return summary


if __name__ == '__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--trials',type=int,default=18)
    with threadpool_limits(limits=2):
        train(parser.parse_args().trials)
