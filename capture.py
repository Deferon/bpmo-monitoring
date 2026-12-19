"""Сохраняет подтверждение от Prometheus, когда правило действительно сработало."""
import json
import time
from urllib.request import urlopen
from report import OUT, render


def capture():
    for _ in range(30):
        try:
            with urlopen('http://prometheus:9090/api/v1/alerts', timeout=3) as res:
                data = json.load(res)
            current = json.loads((OUT / 'results.json').read_text(encoding='utf8'))['current']['f1']
            if any(row['labels']['alertname'] == 'CreditF1Low' and row['state'] == 'firing'
                   and abs(float(row['value']) - current) < 1e-8 for row in data['data']['alerts']):
                (OUT / 'prometheus.json').write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf8')
                render()
                print('CreditF1Low: firing')
                return
        except (OSError, ValueError):
            pass
        time.sleep(2)
    raise RuntimeError('За минуту Prometheus не подтвердил CreditF1Low')


if __name__ == '__main__':
    capture()
