"""Статический отчёт по замерам. Работает и без запущенного Prometheus."""
import json
from pathlib import Path
from view import export, n, pct, page, scale, table

OUT = Path(__file__).parent / 'reports'


def render():
    data = json.loads((OUT / 'results.json').read_text(encoding='utf8'))
    ref, cur = data['reference'], data['current']
    labels = [('reference', 'Эталон'), ('unshifted', 'Исходный поток'),
              ('resampled', 'После смены долей'), ('current', 'После сдвига возраста')]
    overview = table(['Выборка', 'Заявки', 'Доля good', 'Возраст, лет', 'F1 класса good'],
                     [[name, data[k]['n'], pct(data[k]['share']), n(data[k]['age'], 1), scale(data[k]['f1'])]
                      for k, name in labels], 3)
    first = page('Как меняется качество CatBoost',
                 'Модель обучена на 500 заявках. Класс good обозначает низкий кредитный риск по разметке UCI.',
                 overview,
                 f'При изменении доли классов F1 снижается на {n(data["unshifted"]["f1"] - data["resampled"]["f1"])}. '
                 f'Прибавка пяти лет тем же людям даёт ещё {n(data["resampled"]["f1"] - cur["f1"])} снижения.')
    rows = []
    for key, name, test, metric in [('age', 'Возраст', 'Колмогоров–Смирнов', 'age'),
                                     ('good', 'Доля good', 'Z-тест двух долей', 'share')]:
        drift = data['drift'][key]
        fmt = pct if metric == 'share' else lambda v: n(v, 2)
        rows.append([name, fmt(ref[metric]), fmt(cur[metric]), test, f'{drift["drift_score"]:.2e}',
                     'Есть' if drift['drift_detected'] else 'Нет'])
    second = page('Evidently обнаружил два сдвига',
                  'Проверка сравнивает независимые выборки. Уровень значимости каждого теста равен 0,05.',
                  table(['Показатель', 'Эталон', 'Сейчас', 'Тест', 'p-value', 'Сдвиг'], rows),
                  f'Полнота остаётся высокой ({pct(cur["tpr"])}), но точность положительных прогнозов падает '
                  f'с {pct(ref["precision"])} до {pct(cur["precision"])}. '
                  f'Из {cur["tp"] + cur["fp"]} прогнозов good ошибочны {cur["fp"]}.')
    rows = []
    for sex, name in [('F', 'Женщины'), ('M', 'Мужчины')]:
        g = cur['by_sex'][sex]
        rows.append([name, g['n'], f'{g["tp"]} из {g["positives"]}', pct(g['selection']),
                     pct(g['tpr']), pct(g['fpr']), n(g['f1'])])
    gaps = cur['gaps']
    rows.append(['Разрыв', '—', '—'] + [n(gaps[k]*100, 2) + ' п. п.' for k in ['selection', 'tpr', 'fpr']] + ['—'])
    third = page('Полнота различается между группами',
                 'Пол и исходный код семейного положения исключены из признаков. Сравнение относится к текущему окну.',
                 table(['Группа', 'Всего', 'Найдено good', 'Прогноз good', 'TPR', 'FPR', 'F1'], rows, 2),
                 'Доля прогнозов good почти одинакова. В одной группе модель нашла 15 из 15 положительных случаев, '
                 'в другой пропустила три из 30. Для вывода о систематическом различии нужна более крупная выборка.')
    alertfile = OUT / 'prometheus.json'
    alerts = json.loads(alertfile.read_text(encoding='utf8'))['data']['alerts'] if alertfile.is_file() else []
    alert = next((r for r in alerts if r['labels']['alertname'] == 'CreditF1Low'), None)
    status = alert['state'].upper() if alert else 'Нет снимка'
    details = 'Prometheus зафиксировал нарушение ' + alert['activeAt'][:19].replace('T', ' ') + ' UTC.' if alert else 'Снимок появится после запуска capture.py.'
    fourth = page('Контроль F1 в Prometheus', details,
                  table(['Правило', 'Условие', 'Выдержка', 'Значение', 'Статус'],
                        [['CreditF1Low', 'F1 < 0,70', '15 с', n(cur['f1']), status]], 0)
                  + '<pre>credit_f1{window="reference"}   ' + str(ref['f1']) +
                  '\ncredit_f1{window="current"}     ' + str(cur['f1']) + '</pre>',
                  'Сначала стоит проверить разметку и состав потока. Если сдвиг устойчив, нужно заново оценить порог '
                  'классификации на свежих данных и повторить сравнение по группам.')
    export(OUT / 'index.html', 'Домашнее задание № 4', 'Мониторинг кредитной модели',
           [('quality', 'Качество', first), ('drift', 'Дрифт', second),
            ('fairness', 'Сравнение групп', third), ('alert', 'Оповещения', fourth)],
           'H. Hofmann, <a href="https://doi.org/10.24432/C5NC77">Statlog (German Credit Data)</a>, UCI, 1994. Учебная симуляция.')


if __name__ == '__main__':
    render()

