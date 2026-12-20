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
