"""Сравнение 08 и 09 на одних запросах с двумя правилами учета новых объявлений."""
import json
import time

import numpy as np
import psutil

from .listwise import EPOCHS, SEEDS, fit_ensemble
from .metrics import IDEAL, evaluate, paired
from .model import fit
from .runtime import WORK
from .slices import load, prepare


def include_unseen(q, metrics, path):
    """Пересчитываем знаменатели и учитываем запросы только с новыми товарами."""
    lookup = {}
    for line in path.with_suffix('.unseen').read_text().splitlines():
        user, anchor, count = map(int, line.split())
        if (user, anchor) in lookup:
            raise ValueError('Повтор запроса в разметке')
        lookup[user, anchor] = count
    additional = np.array([lookup.pop(tuple(r[:2]), 0) for r in q], dtype=np.int64)
    n = q[:, 2]
    denominator = n+additional
    values = np.zeros((len(q)+len(lookup), 2))
    values[:len(q), 0] = metrics[:, 0]*IDEAL[n.clip(max=10)]/IDEAL[denominator.clip(max=10)]
    values[:len(q), 1] = metrics[:, 1]*n/denominator
    users = np.r_[q[:, 0], np.array([u for u, i in lookup], dtype=np.int64)]
    return users, values


def summarize(parts, total):
    users = np.concatenate([u for u, _ in parts])
    scores = np.vstack([v for _, v in parts])
    return dict(positive=len(users), users=len(np.unique(users)), queries=total,
                ndcg=float(scores[:, 0].mean()), recall=float(scores[:, 1].mean()),
                ndcg_all=float(scores[:, 0].sum() / total),
                recall_all=float(scores[:, 1].sum() / total))


def compare_final(data, cutoff, *, reserve=False):
    start = time.perf_counter()
    # На двух датах выбора оставляем три четверти покупателей.
    # На последнем дне проверяем всех с теми же параметрами модели.
    days = {1: 1} if reserve else {3: -4, 2: -4}
    control = prepare(data, {4: 1, **days}, cutoff)
    paths = prepare(data, {4: 1, **days}, cutoff, listwise=True)
    baseline, _ = fit(control[4], 'expand')
    predict = fit_ensemble(paths[4])
    name = 'listmle_reserve' if reserve else 'listmle_evaluate'
    report = dict(train_day=4, seeds=SEEDS, epochs=EPOCHS, samples=days,
                  inputs=json.loads((WORK / 'indexed.json').read_text()), dates={})
    observed, extended, reference = [], [], []
    count = 0
    for day in days:
        rows, sizes, q, total = load(paths[day], True)
        values, _, _ = evaluate(rows, sizes, q, predict(rows['x'].copy()))
        del rows
        rows, sizes, q08, total08 = load(control[day], True)
        np.testing.assert_array_equal(q, q08)
        if total08 != total:
            raise ValueError('Число запросов в контроле изменилось')
        scores08, _, _ = evaluate(rows, sizes, q, baseline(rows['x']))
        del rows
        # Для двух вариантов используем одни и те же цели и одинаковый порядок запросов.
        reference.append(include_unseen(q, scores08, paths[day]))
        all_targets = include_unseen(q, values, paths[day])
        observed.append((q[:, 0], values))
        extended.append(all_targets)
        count += total
        report['dates'][day] = dict(history=summarize(observed[-1:], total),
                                    extended=summarize(extended[-1:], total))
    users = np.concatenate([u for u, _ in extended])
    delta = np.vstack([v for _, v in extended]) - np.vstack([v for _, v in reference])
    report.update(history=summarize(observed, count), extended=summarize(extended, count),
                  control_08=summarize(reference, count), ndcg_diff=paired(users, delta[:, 0]),
                  recall_diff=paired(users, delta[:, 1]))
    report['seconds'] = round(time.perf_counter() - start, 2)
    mem = psutil.Process().memory_info()
    report['peak_mib'] = round(getattr(mem, 'peak_wset', mem.rss) / 2**20, 1)
    (WORK / f'{name}.json').write_text(json.dumps(report, indent=2), encoding='utf8')
    print(name, '08', report['control_08'], '09', report['extended'], 'NDCG@10', report['ndcg_diff'])
