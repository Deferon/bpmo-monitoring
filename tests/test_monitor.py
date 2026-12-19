from monitor import FEATURES, split_data, run, metrics, quality
import pandas as pd


def test_split():
    train, ref, pool, cohort, cur = split_data()
    assert len(set(train.index) | set(ref.index) | set(pool.index)) == 1000
    assert (cur.age - cohort.age == 5).all()
    assert cur.good.equals(cohort.good)
    assert not {'sex', 'status', 'good', 'label'}.intersection(FEATURES)


def test_rates():
    q = quality(pd.Series([1, 0, 0, 1]), pd.Series([1, 1, 0, 1]))
    assert (q['fpr'], q['tpr'], q['selection']) == (.5, 1., .75)


def test_signals(tmp_path, monkeypatch):
    monkeypatch.setattr('monitor.OUT', tmp_path)
    data = run()
    assert all(v['drift_detected'] for v in data['drift'].values())
    assert data['current']['f1'] < .70 < data['reference']['f1']
    assert b'credit_f1{window="current"}' in metrics(data)
    assert (tmp_path / 'evidently.html').is_file()
