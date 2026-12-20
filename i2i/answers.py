"""Запись CSV и независимая проверка ответа без модели."""
import csv
import hashlib
import re

import pyarrow.parquet as pq

from .runtime import WORK, compile_one, run

PATTERN = re.compile(r'(?:0|-?[1-9][0-9]*)(?: (?:0|-?[1-9][0-9]*)){0,9}')
HEADER = b'request_id,item_ids\n'


def ids(path):
    for batch in pq.ParquetFile(path).iter_batches(columns=['request_id']):
        yield from batch.column(0).to_pylist()


def collect(data, parts, dest):
    requests = list(ids(data / 'requests.parquet'))
    results = [None] * len(requests)
    for idx in (WORK / 'unknown.txt').read_text().splitlines():
        results[int(idx)] = ''
    for path in parts:
        for line in path.read_text().splitlines():
            idx, _, value = line.partition(' ')
            i = int(idx)
            if not 0 <= i < len(requests) or results[i] is not None:
                raise ValueError(f'Некорректный индекс {idx}')
            results[i] = value
    if None in results:
        raise ValueError('Пропущен запрос')
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / 'answer.csv').open('w', encoding='utf-8', newline='') as out:
        writer = csv.writer(out, lineterminator='\n')
        writer.writerow(['request_id', 'item_ids'])
        writer.writerows(zip(requests, results, strict=True))


def validate(data, cutoff, output):
    source = data / 'requests.parquet'
    dest = output / 'answer.csv'
    unknown = set(map(int, (WORK / 'unknown.txt').read_text().splitlines()))
    with dest.open('rb') as raw:
        if raw.readline() != HEADER or dest.stat().st_size > 5_000_000:
            raise ValueError('Неверный заголовок или превышен лимит 5 МБ')
        raw.seek(0)
        digest = hashlib.file_digest(raw, 'sha256').hexdigest()
    short = count = 0
    with dest.open(encoding='utf8', newline='') as f, (WORK / 'check.txt').open('w') as check:
        reader = csv.reader(f, strict=True)
        next(reader)
        for j, (rid, row) in enumerate(zip(ids(source), reader, strict=True)):
            if len(row) != 2 or row[0] != rid or (row[1] and not PATTERN.fullmatch(row[1])):
                raise ValueError(f'Нарушен формат или порядок запросов в строке {j + 2}')
            items = list(map(int, row[1].split()))
            if len(items) != len(set(items)) or any(not -2**31 <= x < 2**31 for x in items):
                raise ValueError(f'Повтор или ID вне диапазона в строке {j + 2}')
            if j in unknown and items:
                raise ValueError('Нельзя рекомендовать без известной группы')
            short += len(items) < 10
            count += 1
            print(len(items), row[1], file=check)
    compile_one('validate')
    run(['./validate.exe', str(cutoff)])
    checked, shorter = map(int, (WORK / 'validation_main.meta').read_text().split())
    if checked + len(unknown) != count or shorter + len(unknown) != short:
        raise ValueError('Не все запросы прошли проверку допуска')
    print(dest, count, 'short', short, 'unknown', len(unknown), 'SHA-256', digest)
