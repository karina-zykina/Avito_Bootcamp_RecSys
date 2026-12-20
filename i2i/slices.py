"""Одинаковые запросы для двух вариантов поиска кандидатов."""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .runtime import DAY, WORK, compile_one, inputs, run

DTYPE = np.dtype([('id', '<i4'), ('rank', '<i4'), ('label', '<i4'), ('x', '<f4', 61)])
# Номера дней отсчитываются назад от общего момента сбора данных.
WINDOWS = {18: (17, 16), 11: (10, 9), 4: (3, 2)}
DEV = {d: 1 if d in WINDOWS else 16 if d in (3, 2) else 4
       for train, tests in WINDOWS.items() for d in (train, *tests)}
RESERVE = {4: 1, 3: -4, 2: -4}


def load(path, extend=False):
    total, n, _, _ = map(int, path.with_suffix('.meta').read_text().split())
    q = np.loadtxt(path.with_suffix('.txt'), ndmin=2, dtype=np.int64)
    if q.shape != (n, 7) or not n:
        raise ValueError(f'Некорректная разметка {path}')
    rows = np.memmap(str(path) + ('_cf.bin' if extend else '.bin'), dtype=DTYPE, mode='r')
    sizes = np.minimum(q[:, 6], 100)
    ends = np.cumsum(sizes)
    if (sizes < 1).any() or ends[-1] != len(rows):
        raise ValueError('Нарушена длина пула')
    np.testing.assert_array_equal(np.flatnonzero(rows['rank'] == 1), ends-sizes)
    np.testing.assert_array_equal(rows['rank'][ends-1], sizes)
    return rows, sizes, q, total


def training_rows(path, extend):
    # Ранжировщик учится на группах с попаданием. Для оценки оставляем все группы.
    rows, sizes, q, _ = load(path, extend)
    keep = np.add.reduceat(rows['label'], np.cumsum(sizes) - sizes) > 0
    return rows[np.repeat(keep, sizes)], sizes[keep], q[keep, 0]


def prepare(data, samples, cutoff, *, listwise=False):
    WORK.mkdir(exist_ok=True)
    inputs(data, cutoff)
    compile_one('recs')
    engine = hashlib.sha256(Path('recs.exe').read_bytes()).hexdigest()

    def build(day):
        sample = samples[day]
        at = cutoff-day*DAY
        prefix = 'listmle' if listwise else 'recs'
        path = WORK / f'{prefix}_d{day}_s{sample}'
        key = dict(at=at, sample=sample, engine=engine,
                   inputs=json.loads((WORK/'indexed.json').read_text()))
        marker = path.with_suffix('.json')
        if marker.exists() and json.loads(marker.read_text())['key'] == key:
            files = ['_cf.bin', '.meta', '.txt', '.unseen']
            if not listwise:
                files.append('.bin')
            if all(Path(str(path) + suffix).is_file() for suffix in files):
                return path
        marker.unlink(missing_ok=True)
        record = run(['./recs.exe', path.name, str(at), str(sample)] + (['listmle'] if listwise else []))
        for extended in ((True,) if listwise else (False, True)):
            _, _, q, _ = load(path, extended)
            if sample < 0 and np.any(q[:, 0].astype('uint32') * np.uint32(2654435761) % (-sample) == 0):
                raise ValueError('Пересечение покупателей с выборкой подбора')
        marker.write_text(json.dumps(dict(key=key, build=record), indent=2))
        return path

    with ThreadPoolExecutor(2) as pool:
        return dict(zip(samples, pool.map(build, samples), strict=True))
