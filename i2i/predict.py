"""Обучение на дне −4 и расчет основного файла для requests.parquet."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .answers import collect, select_requests, validate
from .model import columns, export, fit, matrix
from .monitor import run
from .runtime import WORK, compile_one
from .slices import prepare, load


def submit(data, mode, dest, cutoff):
    path = prepare(data, {4: 1}, cutoff)[4]
    compile_one('engine')
    requests, mapping = select_requests(data)
    tag = 'submit_recs_' + mode
    model, stats = fit(path, mode)
    print(mode, stats, flush=True)
    model.save_model(str(WORK / f'{tag}.lgb'))
    # В движке все каналы занимают постоянные позиции, даже если итоговая
    # модель использует только один из них. Проверяем соответствие на 100 парах.
    export(model, WORK / tag, columns(mode))
    rows = load(path, mode == 'expand')[0][:100]
    expected = model.predict(matrix(rows, mode), num_threads=4)
    np.savetxt(WORK / 'model_recs.probe', np.c_[expected, rows['x']])
    (WORK / 'model_recs').write_bytes((WORK / tag).read_bytes())
    compile_one('tests')
    run(['./tests.exe'])
    workers = 3

    def part(i):
        prefix = f'{tag}_{i}'
        run(['./recs.exe', prefix, str(cutoff), '1', str(WORK / tag),
             'cf' if mode == 'expand' else 'base', str(i), str(workers)])
        return WORK / (prefix + '.txt')

    with ThreadPoolExecutor(workers) as pool:
        collect(requests, mapping, pool.map(part, range(workers)), dest)
    validate(data, cutoff, dest)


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
        raise ValueError('Некорректная оценка ListMLE')
    start = 0
    with out.open('w') as stream:
        for idx, size in meta:
            group = slice(start, start + size)
            ids = rows['id'][group]
            order = np.lexsort((ids, -scores[group]))[:10]
            print(idx, *ids[order], file=stream)
            start += size
    return out


def submit_listmle(data, dest, cutoff):
    from .listwise import fit_ensemble
    path = prepare(data, {4: 1}, cutoff, listwise=True)[4]
    compile_one('engine')
    requests, mapping = select_requests(data)
    predict = fit_ensemble(path)
    workers = 3

    def export_part(i):
        prefix = f'listmle_submit_{i}'
        run(['./recs.exe', prefix, str(cutoff), '1', 'export', 'listmle', str(i), str(workers)])
        return WORK / prefix

    with ThreadPoolExecutor(workers) as pool:
        parts = list(pool.map(export_part, range(workers)))
    collect(requests, mapping, (rank_part(part, predict) for part in parts), dest)
    validate(data, cutoff, dest)
