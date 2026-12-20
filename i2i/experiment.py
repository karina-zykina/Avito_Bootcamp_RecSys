"""Парное сравнение на одних и тех же покупателях и срезах."""
import time

import numpy as np

from .metrics import evaluate_split, report_run
from .model import FIELDS, NAMES, PARAMS, columns, fit, matrix
from .runtime import WORK
from .slices import DEV, RESERVE, WINDOWS, load, prepare


def compare(data, mode, cutoff, *, reserve=False):
    if reserve:
        if mode != 'expand':
            raise ValueError('На резерве сравниваем только итоговый поиск с контролем')
        samples, windows, baseline = RESERVE, {4: (3, 2)}, 'control'
    else:
        samples, windows = DEV, WINDOWS
        # Сначала измеряем вклад деревьев, затем признаков и состава сотни.
        baseline = {'control': 'raw', 'fusion': 'item', 'expand': 'fusion'}.get(mode, 'control')
    paths = prepare(data, samples, cutoff)
    reference = {}
    for variant in (baseline, mode):
        begin = time.perf_counter()
        tag = ('reserve_' if reserve else 'recs_') + variant
        splits = {}
        features = ['score'] if variant == 'raw' else [(NAMES + FIELDS)[i] for i in columns(variant)]
        cfg = dict(windows=windows, samples=samples, budget=100, features=features, train={},
                   baseline=baseline if reference else None)
        for day, test_days in windows.items():
            if max(test_days) >= day:
                raise ValueError('Окно обучения еще не закрыто')
            if variant != 'raw':
                start = time.perf_counter()
                model, stats = fit(paths[day], variant)
                stats['seconds'] = time.perf_counter() - start
                cfg['train'][day] = stats
                model.save_model(str(WORK / f'{tag}_d{day}.lgb'))
            for d in test_days:
                rows, sizes, q, total = load(paths[d], variant == 'expand')
                start = time.perf_counter()
                if variant == 'raw':
                    pred = rows['x'][:, 0]
                else:
                    pred = model.predict(matrix(rows, variant), num_threads=4)
                elapsed = time.perf_counter() - start
                part = evaluate_split(rows, sizes, q, total, pred)
                part[2]['predict_seconds'] = elapsed
                if reference and variant != 'expand':
                    np.testing.assert_array_equal(part[1][:, 1:], reference[d][1][:, 1:])
                splits[d] = part
                del rows
        report_run(tag, cfg, splits, begin, reference, PARAMS if variant != 'raw' else {})
        reference = splits
