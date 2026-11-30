from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, SplineTransformer
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score, roc_auc_score, precision_score, recall_score, f1_score, brier_score_loss

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ['age', 'job', 'marital', 'education', 'default', 'housing', 'loan', 'pdays', 'previous', 'poutcome']
NUM = ['age', 'previous', 'contacto_reciente']
CAT = ['job', 'marital', 'education', 'default', 'housing', 'loan', 'poutcome']
MACRO = ['emp.var.rate', 'cons.price.idx', 'cons.conf.idx', 'euribor3m', 'nr.employed']
SEED = 42


class HistoryFeatures(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        out = X.copy()
        # Se conserva el significado del centinela. No se presupone que 999 sean días.
        out['contacto_reciente'] = np.where(out['pdays'].isna(), np.nan, (out['pdays'] != 999).astype(float))
        return out.drop(columns='pdays')


def build_pipeline(family='logistic', params=None, context=False, pca=False):
    params = dict(params or {})
    spline = params.pop('spline', False)
    age_pipeline = Pipeline([('impute', SimpleImputer(strategy='median')),
        ('spline', SplineTransformer(n_knots=4, degree=3, include_bias=False)), ('scale', StandardScaler())])
    numeric = Pipeline([('impute', SimpleImputer(strategy='median')), ('scale', StandardScaler())])
    categorical = Pipeline([('impute', SimpleImputer(strategy='constant', fill_value='unknown')),
        ('encode', OneHotEncoder(handle_unknown='ignore', min_frequency=10, sparse_output=False))])
    branches = [('numeric', numeric, [c for c in NUM if not (spline and c == 'age')]), ('categorical', categorical, CAT)]
    if spline:
        branches.append(('age_spline', age_pipeline, ['age']))
    if context:
        macro_pipeline = Pipeline([('impute', SimpleImputer(strategy='median')), ('scale', StandardScaler())] +
                                 ([('pca', PCA(n_components=0.9, svd_solver='full'))] if pca else []))
        branches.append(('macro', macro_pipeline, MACRO))
    if family == 'logistic':
        model = LogisticRegression(max_iter=2000, C=params.pop('C', 1.0), random_state=SEED, **params)
    elif family == 'forest':
        model = RandomForestClassifier(n_estimators=140, n_jobs=2, random_state=SEED, **params)
    elif family == 'boosting':
        model = HistGradientBoostingClassifier(max_iter=120, early_stopping=False, random_state=SEED, **params)
    else:
        raise ValueError(f'Familia desconocida: {family}')
    return Pipeline([('history', HistoryFeatures()), ('prepare', ColumnTransformer(branches, sparse_threshold=0)), ('model', model)])


def capture(y, score, fraction=.2):
    y = np.asarray(y)
    # Desempate reproducible aleatorio, independiente de etiquetas y del orden temporal.
    tie = np.random.default_rng(SEED).random(len(y))
    order = np.lexsort((tie, -np.asarray(score)))
    n = max(1, int(np.ceil(len(y) * fraction)))
    return float(y[order[:n]].sum() / max(1, y.sum()))


def metrics(y, score, threshold=.5):
    pred = np.asarray(score) >= threshold
    prevalence = float(np.mean(y))
    ap = float(average_precision_score(y, score))
    return {'n': len(y), 'prevalence': prevalence, 'ap': ap,
        'ap_lift': ap / prevalence if prevalence else 0,
        'roc_auc': float(roc_auc_score(y, score)),
        'precision': float(precision_score(y, pred, zero_division=0)),
        'recall': float(recall_score(y, pred, zero_division=0)),
        'f1': float(f1_score(y, pred, zero_division=0)),
        'capture_top20': capture(y, score), 'brier': float(brier_score_loss(y, score)),
        'contact_fraction': float(np.mean(pred))}


def calibrated_scores(artifact, X):
    score = artifact['pipeline'].predict_proba(X)[:, 1]
    logit = np.log(np.clip(score, 1e-6, 1-1e-6) / np.clip(1-score, 1e-6, 1))
    return artifact['calibrator'].predict_proba(logit.reshape(-1, 1))[:, 1]


def explain_local(artifact, row):
    original = float(calibrated_scores(artifact, row)[0])
    altered = pd.concat([row] * len(FEATURES), ignore_index=True)
    for i, name in enumerate(FEATURES):
        altered.loc[i, name] = artifact['reference'][name]
    scores = calibrated_scores(artifact, altered)
    return sorted([{'feature': name, 'reference': artifact['reference'][name],
                    'delta': float(original-scores[i])} for i, name in enumerate(FEATURES)],
                  key=lambda r: abs(r['delta']), reverse=True)
