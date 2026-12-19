"""Независимые окна качества, проверка распределений и экспорт метрик."""
import argparse
import json
from pathlib import Path

import pandas as pd
from catboost import CatBoostClassifier
from evidently import ColumnMapping
from evidently.metrics import ColumnDriftMetric
from evidently.report import Report
from flask import Flask, Response, send_from_directory
from prometheus_client import CollectorRegistry, Gauge, generate_latest, CONTENT_TYPE_LATEST
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'reports'
SEED = 42
COLUMNS = """balance duration history purpose amount savings employment installment
status guarantor residence property age other_plans housing credits job dependents
telephone foreign label""".split()
FEATURES = [s for s in COLUMNS if s not in ('status', 'label')]


def split_data():
    df = pd.read_csv(ROOT / 'data/german.data', sep=r'\s+', names=COLUMNS)
    df['sex'] = df.status.map(dict(A91='M', A92='F', A93='M', A94='M', A95='F'))
    assert df.sex.notna().all() and set(df.label) == {1, 2}
    df['good'] = (df.label == 1).astype(int)
    train, rest = train_test_split(df, train_size=500, stratify=df.good, random_state=SEED)
    ref, pool = train_test_split(rest, train_size=200, stratify=rest.good, random_state=SEED)
    # Отбор без замены сохраняет исходные метки. Обе группы остаются в выборке.
    cohort = pd.concat([pool[pool.good == 0], pool[pool.good == 1].sample(45, random_state=SEED)])
    current = cohort.assign(age=cohort.age + 5)
    return train, ref, pool, cohort, current


def quality(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(n=len(y), positives=int(y.sum()), share=float(y.mean()), selection=float(pred.mean()),
                f1=float(f1_score(y, pred, zero_division=0)),
                precision=float(precision_score(y, pred, zero_division=0)),
                tpr=float(recall_score(y, pred, zero_division=0)),
                fpr=float(fp / (fp + tn)) if fp + tn else None,
                tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))


def evaluate(model, frame):
    preds = pd.Series(model.predict(frame[FEATURES]).ravel(), index=frame.index)
    groups = {g: quality(s.good, preds.loc[s.index]) for g, s in frame.groupby('sex')}
    gaps = {k: abs(groups['F'][k] - groups['M'][k]) for k in ('selection', 'tpr', 'fpr')}
    gaps['equalized_odds'] = max(gaps['tpr'], gaps['fpr'])
    return {**quality(frame.good, preds), 'age': float(frame.age.mean()), 'by_sex': groups, 'gaps': gaps}


def drift(ref, current):
    report = Report(metrics=[ColumnDriftMetric(column_name='age', stattest='ks', stattest_threshold=.05),
                             ColumnDriftMetric(column_name='good', stattest='z', stattest_threshold=.05)])
    cols = ['age', 'good']
    report.run(reference_data=ref[cols], current_data=current[cols],
               column_mapping=ColumnMapping(target=None, numerical_features=['age'],
                                            categorical_features=['good']))
    report.save_html(str(OUT / 'evidently.html'))
    return {m['result']['column_name']: {k: m['result'][k] for k in
            ['stattest_name', 'stattest_threshold', 'drift_score', 'drift_detected']}
            for m in report.as_dict()['metrics']}


def run():
    OUT.mkdir(exist_ok=True)
    train, ref, pool, cohort, current = split_data()
    model = CatBoostClassifier(iterations=160, depth=5, learning_rate=.055, random_seed=SEED,
                               thread_count=1, verbose=False, allow_writing_files=False)
    model.fit(train[FEATURES], train.good, cat_features=train[FEATURES].select_dtypes('object').columns.tolist())
    result = {'train_size': len(train), 'drift': drift(ref, current)}
    for name, frame in [('reference', ref), ('unshifted', pool), ('resampled', cohort), ('current', current)]:
        result[name] = evaluate(model, frame)
    (OUT / 'results.json').write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf8')
    return result


def metrics(data):
    reg = CollectorRegistry()
    f1 = Gauge('credit_f1', 'F1 of the good class', ['window'], registry=reg)
    gap = Gauge('credit_group_gap', 'Absolute difference between sex groups', ['window', 'measure'], registry=reg)
    detected = Gauge('credit_drift', 'Evidently drift flag', ['column'], registry=reg)
    for window in ('reference', 'current'):
        f1.labels(window).set(data[window]['f1'])
        for measure, value in data[window]['gaps'].items():
            gap.labels(window, measure).set(value)
    for key, value in data['drift'].items():
        detected.labels(key).set(int(value['drift_detected']))
    return generate_latest(reg)


def create_app(data):
    app = Flask(__name__)

    @app.get('/metrics')
    def export():
        return Response(metrics(data), content_type=CONTENT_TYPE_LATEST)

    @app.get('/')
    def index():
        return send_from_directory(OUT, 'index.html')

    @app.get('/evidently')
    def view_report():
        return send_from_directory(OUT, 'evidently.html')

    @app.get('/results')
    def results():
        return data

    return app


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--serve', action='store_true')
    from report import render
    result = run()
    (OUT / 'prometheus.json').unlink(missing_ok=True)
    (OUT / 'metrics.txt').write_bytes(metrics(result))
    render()
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if parser.parse_args().serve:
        create_app(result).run(host='0.0.0.0', port=8000)

