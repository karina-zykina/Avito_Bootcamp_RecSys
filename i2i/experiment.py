"""Парное сравнение на одних и тех же покупателях и срезах."""
import time

import numpy as np

from .metrics import evaluate_split, report_run
from .model import FIELDS, NAMES, columns, fit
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
    begin = time.perf_counter()
    tag = ('reserve_' if reserve else 'recs_') + mode
    features = [(NAMES + FIELDS)[i] for i in columns(mode)]
    cfg = dict(windows=windows, samples=samples, budget=100, features=features,
               train={}, baseline=baseline)
    reference = {}
    for variant in (baseline, mode):
        splits = {}
        for day, test_days in windows.items():
            if max(test_days) >= day:
                raise ValueError('Окно обучения еще не закрыто')
            if variant != 'raw':
                start = time.perf_counter()
                predict, stats = fit(paths[day], variant)
                stats['seconds'] = time.perf_counter() - start
                if variant == mode:
                    cfg['train'][day] = stats
            for d in test_days:
                rows, sizes, q, total = load(paths[d], variant == 'expand')
                start = time.perf_counter()
                pred = rows['x'][:, 0] if variant == 'raw' else predict(rows['x'])
                elapsed = time.perf_counter() - start
                part = evaluate_split(rows, sizes, q, total, pred)
                part[2]['predict_seconds'] = elapsed
                if reference and variant != 'expand':
                    np.testing.assert_array_equal(part[1][:, 1:], reference[d][1][:, 1:])
                splits[d] = part
                del rows
        if variant == baseline:
            reference = splits
    # Сохраняем контроль внутри отчета опыта, чтобы не затирать его собственное сравнение.
    report_run(tag, cfg, splits, begin, reference)
