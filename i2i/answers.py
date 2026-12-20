"""Запись CSV и независимая проверка ответа без модели."""
import csv
import hashlib
import re
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from .monitor import run
from .prepare import request_source
from .runtime import WORK

PATTERN = re.compile(r'(?:0|-?[1-9][0-9]*)(?: (?:0|-?[1-9][0-9]*)){0,9}')
HEADER = b'request_id,item_ids\n'


def ids(path):
    for batch in pq.ParquetFile(path).iter_batches(columns=['request_id']):
        yield from batch.column(0).to_pylist()


def select_requests(data):
    requests = list(ids(data / 'requests.parquet'))
    wanted = {rid: i for i, rid in enumerate(requests)}
    if len(wanted) != len(requests):
        raise ValueError('Повтор запроса в requests.parquet')
    mapping = np.fromiter((wanted.get(rid, -1) for rid in ids(request_source(data))), dtype='<i4')
    np.testing.assert_array_equal(np.sort(mapping[mapping >= 0]), np.arange(len(requests)))
    mapping.tofile(WORK / 'main_indices.bin')
    return requests, mapping


def collect(requests, mapping, parts, dest):
    results = [None] * len(requests)
    for line in (WORK / 'unknown.txt').read_text().splitlines():
        idx = mapping[int(line)]
        if idx >= 0:
            results[idx] = ''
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
    mapping = np.fromfile(WORK / 'main_indices.bin', dtype='<i4')
    unknown = {int(mapping[int(idx)]) for idx in (WORK / 'unknown.txt').read_text().splitlines()}
    unknown.discard(-1)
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
    run(['./serve.exe', 'check_main', 'validation_main', str(cutoff), '128', '1', 'none'])
    checked = int((WORK / 'validation_main.meta').read_text().split()[0])
    if checked + len(unknown) != count:
        raise ValueError('Не все запросы прошли проверку допуска')
    print(dest, count, 'short', short, 'unknown', len(unknown), 'SHA-256', digest)
