"""Обучение на дне −4 и расчет основного файла для requests.parquet."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .answers import collect, validate
from .model import fit
from .runtime import WORK, run
from .slices import prepare

CANDIDATE = np.dtype([('id', '<i4'), ('x', '<f4', 61)])


def rank_part(prefix, predict):
    # C++ выгружает группы переменной длины. Строки оцениваем пакетами,
    # затем сортируем только внутри каждого исходного запроса.
    out = prefix.with_suffix('.ranked')
    if not prefix.with_suffix('.txt').stat().st_size:
        out.write_text('')
        return out
    meta = np.loadtxt(prefix.with_suffix('.txt'), dtype=np.int64, ndmin=2)
    n = int(meta[:, 1].sum())
    raw = prefix.with_suffix('.bin')
    if (meta.shape[1] != 2 or np.any((meta[:, 1] < 0) | (meta[:, 1] > 100))
            or raw.stat().st_size != n * CANDIDATE.itemsize):
        raise ValueError('Неполная выгрузка кандидатов')
    rows = np.memmap(raw, dtype=CANDIDATE, mode='r') if n else np.empty(0, CANDIDATE)
    scores = np.empty(n, dtype=np.float64)
    for start in range(0, n, 65536):
        batch = slice(start, start + 65536)
        scores[batch] = predict(rows['x'][batch].copy())
    if not np.isfinite(scores).all():
        raise ValueError('Некорректная оценка кандидата')
    start = 0
    with out.open('w') as stream:
        for idx, size in meta:
            group = slice(start, start + size)
            ids = rows['id'][group]
            order = np.lexsort((ids, -scores[group]))[:10]
            print(idx, *ids[order], file=stream)
            start += size
    return out


def submit(data, mode, dest, cutoff):
    listwise = mode == 'listmle'
    path = prepare(data, {4: 1}, cutoff, listwise=listwise)[4]
    if listwise:
        from .listwise import fit_ensemble
        predict = fit_ensemble(path)
        source = 'listmle'
    else:
        predict, stats = fit(path, mode)
        print(mode, stats, flush=True)
        source = 'cf' if mode == 'expand' else 'base'

    # После записи ответа промежуточные матрицы прогноза больше не нужны.
    workers = 3
    with TemporaryDirectory(dir=WORK.resolve()) as tmp:
        def export_part(i):
            prefix = Path(tmp) / f'part{i}'
            run(['./recs.exe', str(prefix.relative_to(WORK.resolve())), str(cutoff),
                 source, str(i), str(workers)])
            return prefix

        with ThreadPoolExecutor(workers) as pool:
            parts = list(pool.map(export_part, range(workers)))
        collect(data, (rank_part(part, predict) for part in parts), dest)
    validate(data, cutoff, dest)
